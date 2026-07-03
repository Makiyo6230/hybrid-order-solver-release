from typing import Tuple, Optional, Callable
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from chipmunk.util import GLOBAL_CONFIG, get_kernel_config_attn
from chipmunk.ops.voxel import get_local_indices_with_text
import chipmunk.ops
from chipmunk.util import AttnStorage, LayerCounter
from chipmunk.ops import bitpack, bitunpack
import triton
import pickle

# Token Merging support (optional import)
try:
    from flux.token_merging import get_token_merge_context
    TOKEN_MERGE_AVAILABLE = True
except ImportError:
    TOKEN_MERGE_AVAILABLE = False
    def get_token_merge_context():
        return None

# Initialized based on sequence shape
singleton_static_mask = None
singleton_video_query_groups = None

class SparseDiffAttn(nn.Module):
    def __init__(self, layer_num: int, layer_counter: LayerCounter):
        super().__init__()
        self.layer_num = layer_num
        self.layer_counter = layer_counter
        self.storage = AttnStorage(layer_num, init_names=['indices', 'out_cache'])
        self.mask_shape = [None] * GLOBAL_CONFIG['num_model_invocations_per_inference_step']
        
        # Index caching for sparse steps (5-8% speedup)
        self.cached_indices = None
        self.cached_counts = None
        self.indices_cache_valid = False
        
        # Track if indices were computed in this solver step (for Order-2)
        # This is per-layer, not global, because each layer has its own storage
        self.indices_computed_this_step = False
        self.last_true_step_for_indices = -1  # Track which step the indices were computed for

    def initialize_1d_static_mask(self, q: Tensor):
        attn_config = GLOBAL_CONFIG['attn']
        kernel_config = get_kernel_config_attn()
        bm = kernel_config['bm']
        topk = attn_config['top_keys']
        lw1d = attn_config['local_1d_window']

        b, h, n, d = q.shape
        qg = n // bm

        # make mask a bit bigger to account for unbatched CFG
        mask = torch.zeros((qg + 3, n + 512), device=q.device, dtype=torch.bool)

        # Apply local 1D window
        if lw1d > 0:
            window_size = int(lw1d * n)
            # Each query group (dim=0, a chunk of 192 queries) in [qg, n] attends to a local 1D window
            query_groups = n // bm
            
            for qg in range(query_groups):
                # Calculate the center position for this query group
                center_pos = qg * bm + bm // 2
                
                # Define the window boundaries (ensuring we don't go out of bounds)
                window_start = max(0, center_pos - window_size // 2)
                window_end = min(n, center_pos + window_size // 2)
                
                # For the current query group, allow attention to tokens within the window
                mask[qg, window_start:window_end] = True

        mask = mask[None, None, :, :].expand(1, h, -1, -1).contiguous()
        sparse_attn_query_groups = ((mask.sum(dim=-1, keepdim=True) + topk) < (n))

        # Update singletons
        global singleton_static_mask
        global singleton_video_query_groups
        singleton_static_mask = mask
        singleton_video_query_groups = sparse_attn_query_groups

    def initialize_static_mask(self, seq_shape: Tuple, txt_len: int, local_heads_num: int, device: torch.device):
        if len(seq_shape) == 2:
            raise NotImplementedError("Not yet implemented for 2D sequences")

        tt, th, tw = seq_shape

        attn_config = GLOBAL_CONFIG['attn']
        kernel_config = get_kernel_config_attn()
        bm = kernel_config['bm']
        multiple_of = kernel_config['counts_multiple_of']
        rk = attn_config['random_keys']
        topk = attn_config['top_keys']
        lv = attn_config['local_voxels']
        lw1d = attn_config['local_1d_window']
        topk = int(topk * (tt * th * tw))
        assert bm == 192 or bm == 64, f'bm must be 192 or 64, got {bm}'
        # Apply local 3D window
        mask, _, _ = get_local_indices_with_text(
            vid_shape=(tt, th, tw),
            txt_len=txt_len,
            voxel_shape=(4, 6, 8) if bm == 192 else (4, 4, 4),
            local_shape=(lv, lv, lv),
            rk=rk,
            device=device,
            kv_tile_size=multiple_of
        )

        # Apply local 1D window
        if lw1d > 0:
            window_size = int(lw1d * (tt * th * tw))
            # Each query group (dim=0, a chunk of 192 queries) in [qg, n] attends to a local 1D window
            total_seq_len = tt * th * tw + txt_len
            query_groups = (tt * th * tw) // bm
            
            for qg in range(query_groups):
                # Calculate the center position for this query group
                center_pos = qg * bm + bm // 2
                
                # Define the window boundaries (ensuring we don't go out of bounds)
                window_start = max(0, center_pos - window_size // 2)
                window_end = min(tt * th * tw, center_pos + window_size // 2)
                
                # For the current query group, allow attention to tokens within the window
                mask[qg, window_start:window_end] = True
                # mask[0, 0, qg, tt * th * tw:total_seq_len] = True  # Always attend to text tokens

        mask = mask[None, None, :, :].expand(1, local_heads_num, -1, -1).contiguous()
        sparse_attn_query_groups = ((mask.sum(dim=-1, keepdim=True) + topk) < (tt * th * tw + txt_len))

        # Update singletons
        global singleton_static_mask
        global singleton_video_query_groups
        singleton_static_mask = mask
        singleton_video_query_groups = sparse_attn_query_groups

    @torch.compile(dynamic=False)
    def random_and_topk(self, cs, topk):
        mask = torch.randint(0, 100, cs.shape, device=cs.device, dtype=torch.uint8) == 0
        mask.scatter_(-1, cs.topk(k=topk, dim=-1).indices, True)

        qg = cs.shape[-2]
        n = cs.shape[-1]
        if singleton_video_query_groups is not None:
            mask = mask * singleton_video_query_groups[..., :qg, :n]
        if singleton_static_mask is not None:
            mask = mask | singleton_static_mask[..., :qg, :n]

        return mask

    @torch.compiler.disable
    def _fast_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        inference_step: int,
        do_full_step: bool,
    ) -> Tensor:
        attn_config = GLOBAL_CONFIG['attn']
        attn_kernel_config = get_kernel_config_attn()   
        bm = attn_kernel_config['bm']
        layer = self.layer_num

        multiple_of = attn_kernel_config['counts_multiple_of']
        indices_pad_to = attn_kernel_config['indices_pad_to']
        provider = attn_config['provider']

        if layer < attn_config['first_n_dense_layers']:
            o, _ = chipmunk.ops.dense_attn(q, k, v)
            return o

        # ─────────── FULL STEP ───────────
        # NEW STRATEGY: Full Step uses Dense Attention (no sparse)
        # This avoids index overwriting issues with Order-2 solvers
        # We still compute and store indices for subsequent sparse steps
        if do_full_step:
            # Invalidate index cache when doing full step
            self.indices_cache_valid = False
            
            # Check if we need to compute indices (for subsequent sparse steps)
            # Only compute on FIRST model call within this solver step (for Order-2 compatibility)
            current_true_step = self.layer_counter.cur_true_step if self.layer_counter.use_true_step_counter else inference_step
            should_compute_indices = not (self.indices_computed_this_step and self.last_true_step_for_indices == current_true_step)
            
            if should_compute_indices:
                # Step 0: Initialize LSE first, then compute indices
                if inference_step == 0:
                    # First step: use dense_attn to get initial LSE
                    o, lse = chipmunk.ops.dense_attn(q, k, v)
                    self.storage.set_lse_constants(lse)
                    prev_lse = lse
                else:
                    prev_lse = self.storage.get_lse_constants()
                
                # Use dense_colsum_attn to get block scores for index computation
                o, bs, lse = chipmunk.ops.dense_colsum_attn(q, k, v, prev_lse)
                
                # Compute and store indices for sparse steps
                indices_count = int(multiple_of * round((attn_config['top_keys'] * k.shape[-2]) / multiple_of))
                
                if attn_config['should_compress_indices']:
                    mask = self.random_and_topk(bs, indices_count) if indices_count > 0 else singleton_static_mask[..., :bs.shape[-2], :bs.shape[-1]]
                    packed, mask_shape = bitpack(mask)
                    self.mask_shape[self.layer_counter.cur_model_invocation_per_step] = mask_shape
                    self.storage.set_indices(packed)
                    # Also compute counts for csp_attn prep
                    inds, counts = chipmunk.ops.mask_to_indices(mask, multiple_of, indices_pad_to)
                    inds = inds[:,:,:,:k.shape[-2]]
                    self.storage.set_counts(counts)
                else:
                    inds = torch.topk(bs, k=indices_count, dim=-1).indices
                    counts = torch.full((q.shape[0], q.shape[1], triton.cdiv(q.shape[-2], bm)), indices_count, device=q.device, dtype=torch.int32)
                    padding_amount = (q.shape[-2] - indices_count + indices_pad_to - 1) // indices_pad_to * indices_pad_to
                    inds = torch.cat([inds, torch.empty((*counts.shape, padding_amount), device=q.device, dtype=torch.int32)], dim=-1).to(torch.int32)
                    inds = inds[:,:,:,:k.shape[-2]]
                    self.storage.set_indices(inds)
                    self.storage.set_counts(counts)
                
                # Mark indices as computed for this step
                self.indices_computed_this_step = True
                self.last_true_step_for_indices = current_true_step
            else:
                # Second call in Order-2: just do dense attention, don't recompute indices
                o, _ = chipmunk.ops.dense_attn(q, k, v)
            
            # Store output cache for sparse steps (using dense output)
            self.storage.set_out_cache(o.clone() if provider == 'cuda' else o)
            
            # Return DENSE attention output (not sparse!)
            # This ensures Full Steps have maximum quality
            return o

        # ─────────── SPARSE STEP ───────────
        # Use cached indices if available, otherwise compute and cache them
        if not self.indices_cache_valid:
            # First sparse step after full step: compute and cache indices
            if attn_config['should_compress_indices']:
                packed         = self.storage.get_indices()
                mask           = bitunpack(packed, self.mask_shape[self.layer_counter.cur_model_invocation_per_step])
                inds, counts   = chipmunk.ops.mask_to_indices(mask, multiple_of, indices_pad_to)
                inds = inds[:,:,:,:k.shape[-2]]
            else:
                inds   = self.storage.get_indices()
                counts = self.storage.get_counts()
            
            # Cache the computed indices
            self.cached_indices = inds
            self.cached_counts = counts
            self.indices_cache_valid = True
        else:
            # Subsequent sparse steps: reuse cached indices
            inds = self.cached_indices
            counts = self.cached_counts
        
        o = self.storage.get_out_cache()
        if provider == 'cuda': o = o.clone()
        o = chipmunk.ops.csp_attn(q, k, v, inds, counts, o, 1)
        
        return o
    
    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if not GLOBAL_CONFIG['attn']['is_enabled']:
            out = F.scaled_dot_product_attention(q, k, v)
            self.layer_counter.increment()
            return out

        if singleton_static_mask is None:
            self.initialize_1d_static_mask(q)

        # Token Merging (if enabled)
        unmerge_fn = None
        tome_ctx = get_token_merge_context() if TOKEN_MERGE_AVAILABLE else None
        if tome_ctx is not None and tome_ctx.enabled:
            q, k, v, unmerge_fn = self._apply_token_merging(q, k, v, tome_ctx)

        do_full_step = self.layer_counter.should_do_full_attn_step()
        # Use true_step if enabled (for Hybrid solver), otherwise use inference_step
        if self.layer_counter.use_true_step_counter:
            step_for_init = self.layer_counter.cur_true_step
        else:
            step_for_init = self.layer_counter.cur_inference_step
        out = self._fast_attention(q, k, v, step_for_init, do_full_step)
        
        # Unmerge if Token Merging was applied
        if unmerge_fn is not None:
            out = unmerge_fn(out)
        
        self.layer_counter.increment()
        self.storage.complete_cur_layer()
        return out
    
    def _apply_token_merging(self, q: Tensor, k: Tensor, v: Tensor, ctx) -> Tuple[Tensor, Tensor, Tensor, Optional[Callable]]:
        """Apply Token Merging to Q, K, V tensors"""
        from flux.token_merging import apply_token_merging_to_attention
        return apply_token_merging_to_attention(q, k, v, ctx)


    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
