import math
from typing import Callable

import numpy as np
import torch
from einops import rearrange, repeat
from PIL import Image
from torch import Tensor

from .model import Flux
from .modules.autoencoder import AutoEncoder
from .modules.conditioner import HFEmbedder
from .modules.image_embedders import CannyImageEncoder, DepthImageEncoder, ReduxImageEncoder
from .util import PREFERED_KONTEXT_RESOLUTIONS

from chipmunk.util.config import GLOBAL_CONFIG
from chipmunk.ops import patchify, unpatchify, patchify_rope

def get_noise(
    num_samples: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
):
    new_height = math.ceil(height / 16)
    new_width = math.ceil(width / 16)
    print(f'height: {height / 16}, width: {width / 16}')
    print(f'new_height: {new_height}, new_width: {new_width}')
    return torch.randn(
        num_samples,
        16,
        # allow for packing
        2 * math.ceil(height / 16),
        2 * math.ceil(width / 16),
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(seed),
    )


def prepare(t5: HFEmbedder, clip: HFEmbedder, img: Tensor, prompt: str | list[str]) -> dict[str, Tensor]:
    bs, c, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
        "height": h,
        "width": w,
    }


def prepare_control(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    ae: AutoEncoder,
    encoder: DepthImageEncoder | CannyImageEncoder,
    img_cond_path: str,
) -> dict[str, Tensor]:
    # load and encode the conditioning image
    bs, _, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")

    width = w * 8
    height = h * 8
    img_cond = img_cond.resize((width, height), Image.Resampling.LANCZOS)
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")

    with torch.no_grad():
        img_cond = encoder(img_cond)
        img_cond = ae.encode(img_cond)

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    return_dict = prepare(t5, clip, img, prompt)
    return_dict["img_cond"] = img_cond
    return return_dict


def prepare_fill(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    ae: AutoEncoder,
    img_cond_path: str,
    mask_path: str,
) -> dict[str, Tensor]:
    # load and encode the conditioning image and the mask
    bs, _, _, _ = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")

    mask = Image.open(mask_path).convert("L")
    mask = np.array(mask)
    mask = torch.from_numpy(mask).float() / 255.0
    mask = rearrange(mask, "h w -> 1 1 h w")

    with torch.no_grad():
        img_cond = img_cond.to(img.device)
        mask = mask.to(img.device)
        img_cond = img_cond * (1 - mask)
        img_cond = ae.encode(img_cond)
        mask = mask[:, 0, :, :]
        mask = mask.to(torch.bfloat16)
        mask = rearrange(
            mask,
            "b (h ph) (w pw) -> b (ph pw) h w",
            ph=8,
            pw=8,
        )
        mask = rearrange(mask, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        if mask.shape[0] == 1 and bs > 1:
            mask = repeat(mask, "1 ... -> bs ...", bs=bs)

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    img_cond = torch.cat((img_cond, mask), dim=-1)

    return_dict = prepare(t5, clip, img, prompt)
    return_dict["img_cond"] = img_cond.to(img.device)
    return return_dict


def prepare_redux(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    encoder: ReduxImageEncoder,
    img_cond_path: str,
) -> dict[str, Tensor]:
    bs, _, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    with torch.no_grad():
        img_cond = encoder(img_cond)

    img_cond = img_cond.to(torch.bfloat16)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    txt = torch.cat((txt, img_cond.to(txt)), dim=-2)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
    }


def prepare_kontext(
    t5: HFEmbedder,
    clip: HFEmbedder,
    prompt: str | list[str],
    ae: AutoEncoder,
    img_cond_path: str,
    seed: int,
    device: torch.device,
    target_width: int | None = None,
    target_height: int | None = None,
    bs: int = 1,
) -> tuple[dict[str, Tensor], int, int]:
    # load and encode the conditioning image
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    orig_width, orig_height = img_cond.size
    
    aspect_ratio = orig_width / orig_height
    
    # Kontext is trained on specific resolutions, using one of them is recommended
    _, width, height = min((abs(aspect_ratio - w / h), w, h) for w, h in PREFERED_KONTEXT_RESOLUTIONS)
    
    width = 2 * int(width / 16)
    height = 2 * int(height / 16)

    # Chipmunk padding
    width_before_pad = width
    height_before_pad = height
    width = round(width / 16) * 16
    height = round(height / 16) * 16
    
    img_cond = img_cond.resize((8 * width, 8 * height), Image.Resampling.LANCZOS)
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")
    img_cond_orig = img_cond.clone()

    with torch.no_grad():
        img_cond = ae.encode(img_cond.to(device))

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    # image ids are the same as base image with the first dimension set to 1
    # instead of 0
    img_cond_ids = torch.zeros(height // 2, width // 2, 3)
    img_cond_ids[..., 0] = 1
    img_cond_ids[..., 1] = img_cond_ids[..., 1] + torch.arange(height // 2)[:, None]
    img_cond_ids[..., 2] = img_cond_ids[..., 2] + torch.arange(width // 2)[None, :]
    img_cond_ids = repeat(img_cond_ids, "h w c -> b (h w) c", b=bs)

    target_width = 8 * width
    target_height = 8 * height
    
    # Verify the math
    expected_img_seq = math.ceil(target_height/16) * math.ceil(target_width/16)
    expected_cond_seq = (height // 2) * (width // 2)
    assert expected_img_seq == expected_cond_seq, f"Sequence length mismatch: img={expected_img_seq}, cond={expected_cond_seq}"

    img = get_noise(
        1,
        target_height,
        target_width,
        device=device,
        dtype=torch.bfloat16,
        seed=seed,
    )

    return_dict = prepare(t5, clip, img, prompt)
    del return_dict['height']
    del return_dict['width']
    return_dict["img_cond_seq"] = img_cond
    return_dict["img_cond_seq_ids"] = img_cond_ids.to(device)
    return_dict["img_cond_orig"] = img_cond_orig
    
    # Final verification
    assert return_dict['img'].shape[1] == img_cond.shape[1], f"FINAL MISMATCH: img={return_dict['img'].shape[1]}, cond={img_cond.shape[1]}"
    
    return return_dict, target_height, target_width


def time_shift(mu: float, sigma: float, t: Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(
    num_steps: int,
    image_seq_len: int,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    shift: bool = True,
) -> list[float]:
    # extra step for zero
    timesteps = torch.linspace(1, 0, num_steps + 1)

    # shifting the schedule to favor high timesteps for higher signal images
    if shift:
        # estimate mu based on linear estimation between two points
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()

def denoise(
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
    # extra img tokens (channel-wise)
    img_cond: Tensor | None = None,
    # extra img tokens (sequence-wise)
    img_cond_seq: Tensor | None = None,
    img_cond_seq_ids: Tensor | None = None,
    height: int | None = None,
    width: int | None = None,
):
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
                assert img.shape[1] == img_cond_seq.shape[1], f'img.shape[1]: {img.shape[1]}, img_cond_seq.shape[1]: {img_cond_seq.shape[1]}'
                latent_height *= 2
                shape = (shape[0], shape[1] * 2, shape[2])
            model.pe_patchified = patchify_rope(shape, pe, latent_width, latent_height)

    # this is ignored for schnell
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)
    for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        img_input = img
        img_input_ids = img_ids
        if img_cond is not None:
            img_input = torch.cat((img, img_cond), dim=-1)
        if img_cond_seq is not None:
            assert (
                img_cond_seq_ids is not None
            ), "You need to provide either both or neither of the sequence conditioning"
            img_input = torch.cat((img_input, img_cond_seq), dim=1)
            img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)
        assert img_input.shape[1] % 128 == 0, f'img_input.shape[1]: {img_input.shape[1]}'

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
            pred = pred[:, : img.shape[1]]

        img = img + (t_prev - t_curr) * pred

    if GLOBAL_CONFIG['patchify']['is_enabled']:
        delattr(model, 'pe_patchified')
        if img_cond_seq is not None:
            latent_height //= 2
        img = rearrange(img, "b np c -> (b c) np")
        img = unpatchify(img, (1, latent_height, latent_width))
        img = rearrange(img, "(b c) h w -> b (h w) c", b=1)

    return img

def denoise_adaptive(
    model: Flux,
    # model input
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    # sampling parameters
    guidance: float = 4.0,
    rtol: float = 0.05,
    atol: float = 0.0078,
    order: int = 2,
    use_grad_norm: bool = False,
    grad_norm_threshold_high: float = 2.0,
    grad_norm_threshold_low: float = 0.5,
    use_mixed_order: bool = False,
    mixed_order_schedule: list = None,
    solver_type: str = "heun",
    use_fixed_steps: bool = False,
    num_fixed_steps: int = 20,
    # extra img tokens (channel-wise)
    img_cond: Tensor | None = None,
    # extra img tokens (sequence-wise)
    img_cond_seq: Tensor | None = None,
    img_cond_seq_ids: Tensor | None = None,
    height: int | None = None,
    width: int | None = None,
):
    """
    Adaptive ODE solver for FLUX denoising.

    Uses adaptive step size control to reduce NFE while maintaining quality.

    Args:
        model: FLUX model
        img: Initial latent image
        img_ids: Image position IDs
        txt: Text embeddings
        txt_ids: Text position IDs
        vec: CLIP embeddings
        guidance: Guidance scale
        rtol: Relative tolerance for adaptive solver
        atol: Absolute tolerance for adaptive solver
        order: Order of the solver (1, 2, or 3)
        img_cond: Channel-wise conditioning (for control/fill)
        img_cond_seq: Sequence-wise conditioning (for kontext)
        img_cond_seq_ids: Sequence-wise conditioning IDs
        height: Image height
        width: Image width

    Returns:
        img: Denoised latent image
    """
    from .adaptive_solver import AdaptiveFluxSolver

    # Ensure height and width are provided
    # prepare() returns height and width from img.shape (h, w)
    # For FLUX: img.shape = (batch, 16, h, w) where h = 2*ceil(pixel_height/16)
    # So: h = 128 for pixel_height = 1024
    # latent_height for patchify = h // 2 = 64
    if height is None or width is None:
        raise ValueError("height and width must be provided for adaptive solver")

    latent_height, latent_width = height // 2, width // 2

    # Handle patchify if enabled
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
                assert img.shape[1] == img_cond_seq.shape[1], f'img.shape[1]: {img.shape[1]}, img_cond_seq.shape[1]: {img_cond_seq.shape[1]}'
                latent_height *= 2
                shape = (shape[0], shape[1] * 2, shape[2])
            model.pe_patchified = patchify_rope(shape, pe, latent_width, latent_height)

    # Create model function wrapper
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)

    def model_fn(img_current: Tensor, t: float) -> Tensor:
        """
        Wrapper function for the model that takes (img, t) and returns velocity.
        """
        t_vec = torch.full((img_current.shape[0],), t, dtype=img_current.dtype, device=img_current.device)

        # Prepare input
        img_input = img_current
        img_input_ids = img_ids

        if img_cond is not None:
            img_input = torch.cat((img_current, img_cond), dim=-1)
        if img_cond_seq is not None:
            assert (
                img_cond_seq_ids is not None
            ), "You need to provide either both or neither of the sequence conditioning"
            img_input = torch.cat((img_input, img_cond_seq), dim=1)
            img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)

        assert img_input.shape[1] % 128 == 0, f'img_input.shape[1]: {img_input.shape[1]}'

        # Call model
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
            pred = pred[:, : img_current.shape[1]]

        return pred

    # Determine if we should use true step counter for Chipmunk
    # This is enabled when:
    # 1. Using full_step_schedule (manual schedule)
    # 2. Using use_mixed_order (Hybrid solver) - CRITICAL: Order-2 steps call model twice,
    #    so we must use true step counter to keep Chipmunk in sync
    use_true_step_counter = False
    if GLOBAL_CONFIG['attn']['is_enabled']:
        if GLOBAL_CONFIG['attn']['full_step_schedule'] is not None:
            use_true_step_counter = True
            print("Detected full_step_schedule; enabling true step counter")
        elif use_mixed_order:
            use_true_step_counter = True
            print("Detected hybrid-order solver; enabling true step counter")

    # Estimate steps for GLOBAL_CONFIG (used by Chipmunk for reset logic)
    # This is a rough estimate based on initial step size
    estimated_steps = int(1.0 / 0.05) + 10  # ~30 steps
    original_steps = GLOBAL_CONFIG['steps']
    GLOBAL_CONFIG['steps'] = estimated_steps

    # Create solver and solve
    solver = AdaptiveFluxSolver(
        rtol=rtol,
        atol=atol,
        order=order,
        use_grad_norm=use_grad_norm,
        grad_norm_threshold_high=grad_norm_threshold_high,
        grad_norm_threshold_low=grad_norm_threshold_low,
        use_mixed_order=use_mixed_order,
        mixed_order_schedule=mixed_order_schedule,
        solver_type=solver_type,
        use_fixed_steps=use_fixed_steps,
        num_fixed_steps=num_fixed_steps
    )
    img, info = solver.solve(img, model_fn, t_start=1.0, t_end=0.0, use_true_step_counter=use_true_step_counter)

    # Restore original steps
    GLOBAL_CONFIG['steps'] = original_steps

    # Print statistics
    print("Adaptive solver finished")
    print(f"   NFE: {info['nfe']}")
    print(f"   accepted steps: {info['n_accept']}")
    print(f"   rejected steps: {info['n_reject']}")
    print(f"   total steps: {info['steps']}")
    if use_true_step_counter:
        from chipmunk.util.layer_counter import singleton as layer_counter
        print(f"   true steps: {layer_counter.cur_true_step}")

    # Handle unpatchify if enabled
    if GLOBAL_CONFIG['patchify']['is_enabled']:
        delattr(model, 'pe_patchified')
        if img_cond_seq is not None:
            latent_height //= 2
        img = rearrange(img, "b np c -> (b c) np")
        img = unpatchify(img, (1, latent_height, latent_width))
        img = rearrange(img, "(b c) h w -> b (h w) c", b=1)

    return img


def unpack(x: Tensor, height: int, width: int) -> Tensor:
    return rearrange(
        x,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=math.ceil(height / 16),
        w=math.ceil(width / 16),
        ph=2,
        pw=2,
    )
