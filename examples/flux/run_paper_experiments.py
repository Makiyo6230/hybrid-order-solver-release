"""
Paper Experiments: 5 Diverse Scenes Comparison

This script runs the experiments for our ICME 2026 paper:
"Hybrid-Precision Solving for Sparse Diffusion Acceleration"

Compares:
1. Dense-FLUX (Ground Truth) - 50-step Euler, no sparsity
2. Chipmunk + Euler (Baseline) - 50-step Euler, every 5 steps dense
3. Chipmunk + Hybrid (Ours) - 50-step Hybrid, every 5 steps Order-2

5 Diverse Scenes:
1. Natural: Mountain landscape
2. Portrait: Person close-up
3. Urban: City street
4. Interior: Room design
5. Food: Dish photography

Author: ICME 2026 Project
"""

import os
import sys
import json
import time
import argparse
import shutil
from pathlib import Path
from glob import glob

import torch
import numpy as np
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


# ============================================================
# 5 Diverse Scene Prompts (matching paper Table 3)
# ============================================================

SCENE_PROMPTS = {
    "natural": {
        "prompt": "A beautiful mountain landscape with a crystal clear lake at sunset, "
                  "dramatic clouds, snow-capped peaks, photorealistic, 8k resolution",
        "seed": 42,
    },
    "portrait": {
        "prompt": "A close-up portrait of an elegant woman with natural lighting, "
                  "soft bokeh background, professional photography, detailed skin texture",
        "seed": 123,
    },
    "urban": {
        "prompt": "A bustling city street at night with neon signs, wet pavement reflections, "
                  "modern architecture, cinematic lighting, Tokyo style",
        "seed": 456,
    },
    "interior": {
        "prompt": "A cozy modern living room with warm lighting, minimalist furniture, "
                  "large windows with city view, interior design photography",
        "seed": 789,
    },
    "food": {
        "prompt": "A gourmet dish beautifully plated, professional food photography, "
                  "shallow depth of field, appetizing colors, restaurant quality",
        "seed": 101,
    },
}


# ============================================================
# Configuration Files
# ============================================================

CONFIGS = {
    "dense_flux": "configs/config_original_flux.yml",
    "chipmunk_euler": "configs/config_chipmunk_every5_euler.yml",
    "hybrid_ours": "configs/config_hybrid_baseline_aligned.yml",
}


def get_latest_image(output_dir: str) -> str:
    """Get the most recently created image in directory."""
    for ext in ['jpg', 'jpeg', 'png']:
        pattern = os.path.join(output_dir, f"*.{ext}")
        files = glob(pattern)
        if files:
            files.sort(key=os.path.getmtime, reverse=True)
            return files[0]
    return None


def compute_mse(img1_path: str, img2_path: str) -> float:
    """Compute MSE between two images."""
    img1 = np.array(Image.open(img1_path).convert('RGB')).astype(np.float32) / 255.0
    img2 = np.array(Image.open(img2_path).convert('RGB')).astype(np.float32) / 255.0
    return float(np.mean((img1 - img2) ** 2))


def compute_psnr(mse: float) -> float:
    """Compute PSNR from MSE."""
    if mse == 0:
        return float('inf')
    return float(10 * np.log10(1.0 / mse))


def run_generation(config_path: str, prompt: str, seed: int, output_dir: str, 
                   use_adaptive: bool = False) -> tuple:
    """
    Run image generation with specified config.
    
    Returns:
        (image_path, generation_time)
    """
    from flux.cli import main as flux_main
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    os.makedirs(output_dir, exist_ok=True)
    
    start_time = time.time()
    
    try:
        flux_main(
            name="flux-dev",
            width=1024,
            height=1024,
            seed=seed,
            prompt=prompt,
            num_steps=50,
            guidance=3.5,
            output_dir=output_dir,
            loop=False,
            chipmunk_config=config_path,
            use_adaptive_solver=use_adaptive,
        )
        elapsed = time.time() - start_time
        img_path = get_latest_image(output_dir)
        return img_path, elapsed
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return None, time.time() - start_time


def run_single_scene(scene_name: str, output_base: str, skip_dense: bool = False):
    """Run all three methods for a single scene."""
    
    scene = SCENE_PROMPTS[scene_name]
    prompt = scene["prompt"]
    seed = scene["seed"]
    
    print(f"\n{'='*70}")
    print(f"🎬 Scene: {scene_name.upper()}")
    print(f"{'='*70}")
    print(f"Prompt: {prompt[:80]}...")
    print(f"Seed: {seed}")
    
    results = {}
    images = {}
    
    # Method configurations
    methods = [
        ("dense_flux", "Dense-FLUX (Ground Truth)", False),
        ("chipmunk_euler", "Chipmunk + Euler (Baseline)", False),
        ("hybrid_ours", "Hybrid (Ours)", True),
    ]
    
    for method_key, method_name, use_adaptive in methods:
        print(f"\n--- {method_name} ---")
        
        # Skip dense if requested
        if skip_dense and method_key == "dense_flux":
            existing_path = os.path.join(output_base, scene_name, f"{method_key}.jpg")
            if os.path.exists(existing_path):
                print(f"  ⏭️ Skipping (using existing)")
                images[method_key] = existing_path
                results[method_key] = {"time": 0}
                continue
        
        config_path = CONFIGS[method_key]
        output_dir = os.path.join(output_base, scene_name, f"temp_{method_key}")
        
        print(f"  Config: {config_path}")
        
        img_path, elapsed = run_generation(
            config_path=config_path,
            prompt=prompt,
            seed=seed,
            output_dir=output_dir,
            use_adaptive=use_adaptive,
        )
        
        if img_path:
            # Copy to final location
            final_path = os.path.join(output_base, scene_name, f"{method_key}.jpg")
            os.makedirs(os.path.dirname(final_path), exist_ok=True)
            shutil.copy(img_path, final_path)
            images[method_key] = final_path
            results[method_key] = {"time": elapsed}
            print(f"  ✅ Success! Time: {elapsed:.1f}s")
        else:
            print(f"  ❌ Failed!")
            images[method_key] = None
            results[method_key] = {"time": elapsed, "error": True}
        
        # Clean up temp directory
        shutil.rmtree(output_dir, ignore_errors=True)
    
    # Compute metrics
    print(f"\n--- Computing Metrics ---")
    
    dense_path = images.get("dense_flux")
    if dense_path and os.path.exists(dense_path):
        for method_key in ["chipmunk_euler", "hybrid_ours"]:
            img_path = images.get(method_key)
            if img_path and os.path.exists(img_path):
                mse = compute_mse(dense_path, img_path)
                psnr = compute_psnr(mse)
                results[method_key]["mse"] = mse
                results[method_key]["psnr"] = psnr
                print(f"  {method_key}: MSE={mse:.6f}, PSNR={psnr:.2f}dB")
    
    return results, images


def main():
    parser = argparse.ArgumentParser(description='Run paper experiments')
    parser.add_argument('--output-dir', type=str, default='paper_experiments',
                        help='Output directory')
    parser.add_argument('--scenes', type=str, nargs='+', 
                        default=['natural', 'portrait', 'urban', 'interior', 'food'],
                        help='Scenes to run')
    parser.add_argument('--skip-dense', action='store_true',
                        help='Skip Dense-FLUX if already generated')
    
    args = parser.parse_args()
    
    output_base = Path(args.output_dir)
    output_base.mkdir(exist_ok=True)
    
    print("=" * 70)
    print("🔬 ICME 2026 Paper Experiments")
    print("   Hybrid-Precision Solving for Sparse Diffusion Acceleration")
    print("=" * 70)
    print(f"\nScenes: {args.scenes}")
    print(f"Output: {output_base}")
    
    all_results = {}
    
    for scene_name in args.scenes:
        if scene_name not in SCENE_PROMPTS:
            print(f"\n⚠️ Unknown scene: {scene_name}, skipping...")
            continue
        
        results, images = run_single_scene(
            scene_name=scene_name,
            output_base=str(output_base),
            skip_dense=args.skip_dense,
        )
        all_results[scene_name] = results
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Scene':<12} {'Euler MSE':<12} {'Hybrid MSE':<12} {'Improvement':<12}")
    print("-" * 50)
    
    total_euler_mse = 0
    total_hybrid_mse = 0
    count = 0
    
    for scene_name, results in all_results.items():
        euler_mse = results.get("chipmunk_euler", {}).get("mse", 0)
        hybrid_mse = results.get("hybrid_ours", {}).get("mse", 0)
        
        if euler_mse > 0 and hybrid_mse > 0:
            improvement = (euler_mse - hybrid_mse) / euler_mse * 100
            print(f"{scene_name:<12} {euler_mse:<12.6f} {hybrid_mse:<12.6f} {improvement:>10.1f}%")
            total_euler_mse += euler_mse
            total_hybrid_mse += hybrid_mse
            count += 1
    
    if count > 0:
        avg_euler = total_euler_mse / count
        avg_hybrid = total_hybrid_mse / count
        avg_improvement = (avg_euler - avg_hybrid) / avg_euler * 100
        print("-" * 50)
        print(f"{'AVERAGE':<12} {avg_euler:<12.6f} {avg_hybrid:<12.6f} {avg_improvement:>10.1f}%")
    
    # Save results
    results_file = output_base / "results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\n✅ Results saved to: {results_file}")
    
    print("\n" + "=" * 70)
    print("✅ Experiments Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
