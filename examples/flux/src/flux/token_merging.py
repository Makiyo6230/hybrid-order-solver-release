"""
Token Merging for FLUX Diffusion Transformer
Based on ToMe (Token Merging) paper and Cached Adaptive Token Merging

Combines with Chipmunk sparse attention for double acceleration:
1. Token Merging: Reduce number of tokens (e.g., 4096 -> 2048)
2. Chipmunk Sparse: Reduce attention keys (e.g., 2048 -> 307)

Total acceleration: ~27x reduction in attention computation
"""
import torch
from torch import Tensor
from typing import Tuple, Optional, Callable
import math


def compute_merge_indices(
    x: Tensor,
    r: int = None,
    threshold: float = 0.5,
    stride: Tuple[int, int] = (2, 2),
    adaptive: bool = True,
    num_image_tokens: int = None,  # If provided, only merge image tokens
) -> Tuple[Tensor, Tensor, int]:
    """
    Compute which tokens to merge based on similarity.
    
    Args:
        x: Input tensor [B, N, D]
        r: Number of tokens to merge (if not adaptive)
        threshold: Similarity threshold for adaptive merging
        stride: Stride for bipartite graph construction
        adaptive: If True, use threshold-based merging
        num_image_tokens: Number of image tokens (if N includes text tokens)
        
    Returns:
        src_indices: Source token indices to merge [B, num_merge]
        dst_indices: Destination token indices [B, num_merge]
        num_merged: Number of tokens merged
    """
    B, N, D = x.shape
    
    # Handle mixed image+text tokens
    # FLUX token sequence: [image_tokens, text_tokens]
    # We only merge image tokens
    
    if num_image_tokens is None:
        # Try common image token counts for FLUX
        # 1024x1024 -> 64x64 = 4096 tokens
        # 512x512 -> 32x32 = 1024 tokens
        H = int(math.sqrt(N))
        if H * H == N:
            num_image_tokens = N
        else:
            # Find largest perfect square <= N
            # This handles FLUX's image+text token sequences
            H = int(math.sqrt(N))
            num_image_tokens = H * H
            # If remaining tokens are likely text (< 1024), use this
            if N - num_image_tokens > 1024:
                # Too many non-image tokens, skip merging
                return None, None, 0
    
    # Skip if too few image tokens
    if num_image_tokens < 64:
        return None, None, 0
    
    H = W = int(math.sqrt(num_image_tokens))
    if H * W != num_image_tokens:
        # Not a perfect square, skip merging
        return None, None, 0
    
    # Ensure we don't exceed actual token count
    if num_image_tokens > N:
        return None, None, 0
    
    # Create destination and source masks
    # Destination: top-left of each stride
    dst_mask = torch.zeros(H, W, dtype=torch.bool, device=x.device)
    dst_mask[::stride[0], ::stride[1]] = True
    dst_mask = dst_mask.flatten()  # [N]
    
    # Source: all other tokens
    src_mask = ~dst_mask
    
    # Get indices
    dst_idx = dst_mask.nonzero(as_tuple=True)[0]  # [num_dst]
    src_idx = src_mask.nonzero(as_tuple=True)[0]  # [num_src]
    
    num_dst = dst_idx.shape[0]
    num_src = src_idx.shape[0]
    
    # Extract features (only from image tokens)
    x_img = x[:, :num_image_tokens]  # Only image tokens
    x_norm = x_img / (x_img.norm(dim=-1, keepdim=True) + 1e-8)  # Normalize for cosine similarity
    
    dst_features = x_norm[:, dst_idx]  # [B, num_dst, D]
    src_features = x_norm[:, src_idx]  # [B, num_src, D]
    
    # Compute similarity matrix [B, num_src, num_dst]
    similarity = torch.bmm(src_features, dst_features.transpose(-1, -2))
    
    # Find best destination for each source
    max_sim, best_dst_local = similarity.max(dim=-1)  # [B, num_src]
    best_dst = dst_idx[best_dst_local]  # Map to global indices
    
    if adaptive:
        # Adaptive: merge tokens with similarity above threshold
        merge_mask = max_sim > threshold  # [B, num_src]
        
        # Handle batch dimension - use mask from first batch for simplicity
        # (In practice, you might want per-batch merging)
        merge_mask_flat = merge_mask[0]  # [num_src]
        merge_indices = merge_mask_flat.nonzero(as_tuple=True)[0]
        num_merged = merge_indices.shape[0]
        
        if num_merged == 0:
            # No tokens to merge
            return None, None, 0
            
        src_to_merge = src_idx[merge_indices]  # [num_merged]
        dst_to_merge = best_dst[0, merge_indices]  # [num_merged]
    else:
        # Fixed number: merge top-r most similar pairs
        if r is None:
            r = num_src // 2  # Default: merge half
        r = min(r, num_src)
        
        # Get top-r similar pairs
        _, top_indices = max_sim[0].topk(r)  # [r]
        num_merged = r
        
        src_to_merge = src_idx[top_indices]  # [r]
        dst_to_merge = best_dst[0, top_indices]  # [r]
    
    return src_to_merge, dst_to_merge, num_merged


def merge_tokens(
    x: Tensor,
    src_indices: Tensor,
    dst_indices: Tensor,
) -> Tuple[Tensor, Callable]:
    """
    Merge source tokens into destination tokens.
    
    Args:
        x: Input tensor [B, N, D]
        src_indices: Source indices to merge [num_merge]
        dst_indices: Destination indices [num_merge]
        
    Returns:
        x_merged: Merged tensor [B, N - num_merge, D]
        unmerge_fn: Function to restore original size
    """
    if src_indices is None:
        return x, lambda x: x
        
    B, N, D = x.shape
    num_merge = src_indices.shape[0]
    
    # Safety check: ensure indices are within bounds
    if src_indices.max() >= N or dst_indices.max() >= N:
        return x, lambda x: x
    
    # Create mask for tokens to keep
    keep_mask = torch.ones(N, dtype=torch.bool, device=x.device)
    keep_mask[src_indices] = False
    keep_indices = keep_mask.nonzero(as_tuple=True)[0]  # [N - num_merge]
    
    # Average merged tokens into destinations (vectorized for speed)
    x_out = x.clone()
    
    # Use scatter_add for efficient merging
    src_values = x[:, src_indices]  # [B, num_merge, D]
    x_out.scatter_add_(1, dst_indices.unsqueeze(0).unsqueeze(-1).expand(B, -1, D), src_values)
    
    # Normalize destinations that received merges
    unique_dst, counts = dst_indices.unique(return_counts=True)
    for dst, cnt in zip(unique_dst, counts):
        x_out[:, dst] = x_out[:, dst] / (cnt.item() + 1)
    
    # Keep only unmerged tokens
    x_merged = x_out[:, keep_indices]  # [B, N - num_merge, D]
    
    # Create unmerge function with captured variables
    _keep_indices = keep_indices
    _src_indices = src_indices
    _dst_indices = dst_indices
    _B, _N = B, N
    
    def unmerge(merged: Tensor) -> Tensor:
        """Restore to original size by duplicating merged tokens"""
        D_out = merged.shape[-1]
        unmerged = torch.zeros(_B, _N, D_out, device=merged.device, dtype=merged.dtype)
        
        # Place kept tokens
        unmerged[:, _keep_indices] = merged
        
        # Create mapping from original indices to merged positions
        idx_map = torch.zeros(_N, dtype=torch.long, device=merged.device)
        idx_map[_keep_indices] = torch.arange(len(_keep_indices), device=merged.device)
        
        # Copy from destinations to sources
        for src, dst in zip(_src_indices, _dst_indices):
            unmerged[:, src] = unmerged[:, dst]
        
        return unmerged
    
    return x_merged, unmerge


class TokenMergingContext:
    """
    Context manager for token merging in diffusion models.
    Caches merge indices across steps for efficiency.
    """
    def __init__(
        self,
        merge_ratio: float = 0.5,  # Fraction of tokens to merge
        threshold: float = 0.5,    # Similarity threshold for adaptive
        adaptive: bool = True,     # Use adaptive vs fixed merging
        cache_steps: int = 5,      # Reuse indices for this many steps
        enabled: bool = True,
    ):
        self.merge_ratio = merge_ratio
        self.threshold = threshold
        self.adaptive = adaptive
        self.cache_steps = cache_steps
        self.enabled = enabled
        
        # Cached state
        self.cached_src_indices = None
        self.cached_dst_indices = None
        self.cache_counter = 0
        self.current_step = 0
        
    def reset(self):
        """Reset state for new generation"""
        self.cached_src_indices = None
        self.cached_dst_indices = None
        self.cache_counter = 0
        self.current_step = 0
        
    def step(self):
        """Called after each diffusion step"""
        self.current_step += 1
        self.cache_counter += 1
        
        # Invalidate cache if counter exceeds cache_steps
        if self.cache_counter >= self.cache_steps:
            self.cached_src_indices = None
            self.cached_dst_indices = None
            self.cache_counter = 0
    
    def merge(self, x: Tensor) -> Tuple[Tensor, Callable]:
        """
        Merge tokens in x.
        
        Args:
            x: Input tensor [B, N, D]
            
        Returns:
            x_merged: Merged tensor
            unmerge_fn: Function to restore size
        """
        if not self.enabled:
            return x, lambda x: x
            
        B, N, D = x.shape
        
        # Check cache
        if self.cached_src_indices is not None:
            # Reuse cached indices
            src_indices = self.cached_src_indices
            dst_indices = self.cached_dst_indices
        else:
            # Compute new indices
            r = int(N * self.merge_ratio) if not self.adaptive else None
            src_indices, dst_indices, num_merged = compute_merge_indices(
                x,
                r=r,
                threshold=self.threshold,
                adaptive=self.adaptive,
            )
            
            # Cache for future steps
            self.cached_src_indices = src_indices
            self.cached_dst_indices = dst_indices
            
            if src_indices is not None:
                print(f"[TokenMerge] Step {self.current_step}: Merged {num_merged}/{N} tokens ({100*num_merged/N:.1f}%)")
        
        # Perform merge
        return merge_tokens(x, src_indices, dst_indices)


# Global context for easy access
_token_merge_context: Optional[TokenMergingContext] = None


def get_token_merge_context() -> Optional[TokenMergingContext]:
    """Get global token merging context"""
    return _token_merge_context


def set_token_merge_context(ctx: Optional[TokenMergingContext]):
    """Set global token merging context"""
    global _token_merge_context
    _token_merge_context = ctx


def apply_token_merging_to_attention(
    q: Tensor, k: Tensor, v: Tensor,
    ctx: Optional[TokenMergingContext] = None,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Callable]]:
    """
    Apply token merging before attention computation.
    
    Args:
        q, k, v: Query, Key, Value tensors [B, H, N, D]
        ctx: Token merging context
        
    Returns:
        q_merged, k_merged, v_merged: Merged tensors
        unmerge_fn: Function to restore Q to original size
    """
    if ctx is None:
        ctx = get_token_merge_context()
        
    if ctx is None or not ctx.enabled:
        return q, k, v, None
    
    B, H, N, D = q.shape
    
    # Reshape to [B, N, H*D] for merging
    q_flat = q.transpose(1, 2).reshape(B, N, H * D)
    k_flat = k.transpose(1, 2).reshape(B, N, H * D)
    v_flat = v.transpose(1, 2).reshape(B, N, H * D)
    
    # Merge using Q for similarity (Q determines what to attend to)
    q_merged, unmerge_fn = ctx.merge(q_flat)
    
    # Apply same merge to K and V
    if ctx.cached_src_indices is not None:
        k_merged, _ = merge_tokens(k_flat, ctx.cached_src_indices, ctx.cached_dst_indices)
        v_merged, _ = merge_tokens(v_flat, ctx.cached_src_indices, ctx.cached_dst_indices)
    else:
        k_merged, v_merged = k_flat, v_flat
    
    # Reshape back to [B, H, N', D]
    N_merged = q_merged.shape[1]
    q_out = q_merged.reshape(B, N_merged, H, D).transpose(1, 2)
    k_out = k_merged.reshape(B, N_merged, H, D).transpose(1, 2)
    v_out = v_merged.reshape(B, N_merged, H, D).transpose(1, 2)
    
    # Create unmerge function for output
    def unmerge_output(out: Tensor) -> Tensor:
        """Unmerge attention output"""
        B, H, N_m, D = out.shape
        out_flat = out.transpose(1, 2).reshape(B, N_m, H * D)
        out_unmerged = unmerge_fn(out_flat)
        return out_unmerged.reshape(B, N, H, D).transpose(1, 2)
    
    return q_out, k_out, v_out, unmerge_output
