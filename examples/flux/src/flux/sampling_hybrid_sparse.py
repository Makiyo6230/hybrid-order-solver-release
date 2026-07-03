"""
Hybrid Sparse Sampling for FLUX with Chipmunk.

Combines:
1. Order-2 (Heun) solver at specified steps
2. Order-1 (Euler) solver at other steps
3. Full Attention at Order-2 steps (synchronized)
4. Sparse Attention at Order-1 steps (synchronized)

This achieves "Solver-Attention Co-Scheduling":
- High precision (Order-2 + Full Attention) at critical steps
- High speed (Order-1 + Sparse Attention) at other steps

Author: ICME 2026 Project
"""

from typing import List, Optional
import torch
from torch import Tensor
from einops import rearrange

from flux.model import Flux
from chipmunk.ops import patchify, unpatchify, patchify_rope
from chipmunk.util import GLOBAL_CONFIG


def denoise_hybrid_sparse(
    model: Flux,
    # model input
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    # sampling parameters
    timesteps: list[float],
    guidance: float = 4.0,
    # Hybrid solver parameters
    order2_schedule: Optional[List[int]] = None,  # Steps using Order-2 (Heun)
    # extra img tokens (channel-wise)
    img_cond: Tensor | None = None,
    # extra img tokens (sequence-wise)
    img_cond_seq: Tensor | None = None,
    img_cond_seq_ids: Tensor | None = None,
    height: int | None = None,
    width: int | None = None,
    # Debug
    verbose: bool = False,
):
    """
    Hybrid Euler + Heun sampling with Chipmunk sparse attention.
    
    Key insight: Synchronize Order-2 steps with Full Attention steps.
    - Order-2 (Heun) steps → use Full Attention (high precision)
    - Order-1 (Euler) steps → use Sparse Attention (high speed)
    
    This achieves "Solver-Attention Co-Scheduling" for optimal quality-speed tradeoff.
    
    Args:
        order2_schedule: List of step indices to use Order-2 (Heun).
                        These steps will also use Full Attention.
                        Default: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    """
    # Default schedule: every 5 steps
    if order2_schedule is None:
        num_steps = len(timesteps) - 1
        order2_schedule = list(range(0, num_steps, 5))
    
    order2_set = set(order2_schedule)
    num_steps = len(timesteps) - 1
    
    # **CRITICAL**: Synchronize Full Step Schedule with Order-2 Schedule
    # This ensures Full Attention is used when Order-2 (Heun) is used
    GLOBAL_CONFIG['attn']['full_step_schedule'] = order2_schedule
    
    if verbose:
        print(f"🚀 Hybrid Sparse Solver: {num_steps} steps")
        print(f"   Order-2 (Heun) + Full Attention at: {order2_schedule}")
        print(f"   Order-1 (Euler) + Sparse Attention at: {[i for i in range(num_steps) if i not in order2_set]}")
    
    # Patchify (same as original denoise)
    latent_width, latent_height = height // 2, width // 2
    if GLOBAL_CONFIG['patchify']['is_enabled']:
        img = rearrange(img, "b (h w) c -> (b c) h w", h=latent_height, w=latent_width)
        img = patchify(img)
        img = rearrange(img, "(b c) x -> b x c", b=1)

        if img_cond is not None:
            img_cond = rearrange(img_cond, "b (h w) c -> (b c) h w", h=latent_height, w=latent_width)
            img_cond = patchify(img_cond)
            img_cond = rearrange(img_cond, "(b c) x -> b x c", b=1)

        if img_cond_seq is not None:
            img_cond_seq = rearrange(img_cond_seq, "b (h w) c -> (b c) h w", h=latent_height, w=latent_width)
            img_cond_seq = patchify(img_cond_seq)
            img_cond_seq = rearrange(img_cond_seq, "(b c) x -> b x c", b=1)
        
        if not hasattr(model, 'pe_patchified'):
            if img_cond_seq is not None:
                ids = torch.cat((txt_ids, img_ids, img_cond_seq_ids), dim=1)
            else:
                ids = torch.cat((txt_ids, img_ids), dim=1)
            pe = model.pe_embedder(ids)
            shape = img.shape
            if img_cond_seq is not None:
                assert img.shape[1] == img_cond_seq.shape[1]
                latent_height *= 2
                shape = (shape[0], shape[1] * 2, shape[2])
            model.pe_patchified = patchify_rope(shape, pe, latent_width, latent_height)

    # Guidance vector
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)
    
    # Statistics
    euler_steps = 0
    heun_steps = 0
    
    # Get layer counter for Order-2 support
    from chipmunk.util.layer_counter import singleton as layer_counter
    layer_counter.use_true_step_counter = True  # Enable true step tracking
    
    # Main sampling loop
    for step_idx, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        dt = t_prev - t_curr
        
        # Prepare input
        img_input = img
        img_input_ids = img_ids
        if img_cond is not None:
            img_input = torch.cat((img, img_cond), dim=-1)
        if img_cond_seq is not None:
            img_input = torch.cat((img_input, img_cond_seq), dim=1)
            img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)
        
        use_order2 = step_idx in order2_set
        
        if use_order2:
            # ═══════════════════════════════════════════════════════════
            # ORDER-2 (HEUN) + FULL ATTENTION
            # ═══════════════════════════════════════════════════════════
            heun_steps += 1
            
            # First evaluation at t_curr (Full Attention via full_step_schedule)
            pred1 = model(
                img=img_input.contiguous(),
                img_ids=img_input_ids.contiguous(),
                txt=txt,
                txt_ids=txt_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec,
            )
            if img_input_ids is not None:
                pred1 = pred1[:, :img.shape[1]]
            
            # Euler predictor step
            img_pred = img + dt * pred1
            
            # Second evaluation at t_prev (reuse Full Attention indices)
            t_vec_next = torch.full((img.shape[0],), t_prev, dtype=img.dtype, device=img.device)
            img_pred_input = img_pred
            if img_cond is not None:
                img_pred_input = torch.cat((img_pred, img_cond), dim=-1)
            if img_cond_seq is not None:
                img_pred_input = torch.cat((img_pred_input, img_cond_seq), dim=1)
            
            pred2 = model(
                img=img_pred_input.contiguous(),
                img_ids=img_input_ids.contiguous(),
                txt=txt,
                txt_ids=txt_ids,
                y=vec,
                timesteps=t_vec_next,
                guidance=guidance_vec,
            )
            if img_input_ids is not None:
                pred2 = pred2[:, :img.shape[1]]
            
            # Heun corrector: average of two predictions
            img = img + dt * 0.5 * (pred1 + pred2)
            
            # Increment true step counter (resets indices_computed_this_step flag)
            layer_counter.increment_true_step()
            
            if verbose:
                print(f"  Step {step_idx:2d}: Heun+Full    t={t_curr:.4f}→{t_prev:.4f}")
        
        else:
            # ═══════════════════════════════════════════════════════════
            # ORDER-1 (EULER) + SPARSE ATTENTION
            # ═══════════════════════════════════════════════════════════
            euler_steps += 1
            
            pred = model(
                img=img_input.contiguous(),
                img_ids=img_input_ids.contiguous(),
                txt=txt,
                txt_ids=txt_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec,
            )
            if img_input_ids is not None:
                pred = pred[:, :img.shape[1]]
            
            # Euler step
            img = img + dt * pred
            
            # Increment true step counter
            layer_counter.increment_true_step()
            
            if verbose and step_idx < 5:
                print(f"  Step {step_idx:2d}: Euler+Sparse t={t_curr:.4f}→{t_prev:.4f}")
    
    # Unpatchify (same as original denoise)
    if GLOBAL_CONFIG['patchify']['is_enabled']:
        delattr(model, 'pe_patchified')
        if img_cond_seq is not None:
            latent_height //= 2
        img = rearrange(img, "b np c -> (b c) np")
        img = unpatchify(img, (1, latent_height, latent_width))
        img = rearrange(img, "(b c) h w -> b (h w) c", b=1)
    
    # Calculate NFE
    nfe = euler_steps + 2 * heun_steps
    
    # Reset layer counter state
    layer_counter.use_true_step_counter = False
    
    if verbose:
        print(f"✅ Done: Euler={euler_steps}, Heun={heun_steps}, NFE={nfe}")
    
    return img


def denoise_every5_sparse(
    model: Flux,
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    timesteps: list[float],
    guidance: float = 4.0,
    img_cond: Tensor | None = None,
    img_cond_seq: Tensor | None = None,
    img_cond_seq_ids: Tensor | None = None,
    height: int | None = None,
    width: int | None = None,
    verbose: bool = False,
):
    """
    Convenience function: Order-2 + Full Attention at steps 0, 5, 10, 15, 20, 25, 30, 35, 40, 45.
    
    For 50 steps:
    - 10 Heun+Full steps → 20 NFE with Full Attention
    - 40 Euler+Sparse steps → 40 NFE with Sparse Attention
    - Total: 60 NFE
    """
    num_steps = len(timesteps) - 1
    order2_schedule = list(range(0, num_steps, 5))
    
    return denoise_hybrid_sparse(
        model=model,
        img=img,
        img_ids=img_ids,
        txt=txt,
        txt_ids=txt_ids,
        vec=vec,
        timesteps=timesteps,
        guidance=guidance,
        order2_schedule=order2_schedule,
        img_cond=img_cond,
        img_cond_seq=img_cond_seq,
        img_cond_seq_ids=img_cond_seq_ids,
        height=height,
        width=width,
        verbose=verbose,
    )
