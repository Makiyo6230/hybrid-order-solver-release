"""
Evaluate Paper Experiments: 5 Diverse Scenes

This script evaluates the generated images from paper experiments.
Computes CLIP Score, MSE, PSNR, LPIPS, and SSIM metrics.

Usage:
    python evaluate_paper_experiments.py --input-dir paper_experiments

Author: ICME 2026 Project
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from collections import defaultdict

# Add src to path for CLIP imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Try to import evaluation libraries
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    print("⚠️ LPIPS not installed: pip install lpips")
    LPIPS_AVAILABLE = False

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr_skimage
    SKIMAGE_AVAILABLE = True
except ImportError:
    print("⚠️ scikit-image not installed: pip install scikit-image")
    SKIMAGE_AVAILABLE = False

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    print("⚠️ CLIP not installed: pip install git+https://github.com/openai/CLIP.git")
    CLIP_AVAILABLE = False

try:
    import ImageReward as RM
    IMAGE_REWARD_AVAILABLE = True
except ImportError:
    print("⚠️ ImageReward not installed: pip install image-reward")
    IMAGE_REWARD_AVAILABLE = False
except Exception as e:
    print(f"⚠️ ImageReward error: {e}")
    IMAGE_REWARD_AVAILABLE = False


# ============================================================
# 5 Diverse Scene Prompts (matching paper Table 3)
# ============================================================

SCENE_PROMPTS = {
    "natural": "A beautiful mountain landscape with a crystal clear lake at sunset, "
               "dramatic clouds, snow-capped peaks, photorealistic, 8k resolution",
    "portrait": "A close-up portrait of an elegant woman with natural lighting, "
                "soft bokeh background, professional photography, detailed skin texture",
    "urban": "A bustling city street at night with neon signs, wet pavement reflections, "
             "modern architecture, cinematic lighting, Tokyo style",
    "interior": "A cozy modern living room with warm lighting, minimalist furniture, "
                "large windows with city view, interior design photography",
    "food": "A gourmet dish beautifully plated, professional food photography, "
            "shallow depth of field, appetizing colors, restaurant quality",
}


# Method names for display
METHOD_NAMES = {
    "dense_flux": "Dense-FLUX (Ground Truth)",
    "chipmunk_euler": "Chipmunk + Euler (Baseline)",
    "hybrid_ours": "Hybrid (Ours)",
}


class MetricsEvaluator:
    """Unified metrics evaluator"""
    
    def __init__(self, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Initialize CLIP
        if CLIP_AVAILABLE:
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # Initialize LPIPS
        if LPIPS_AVAILABLE:
            self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
        
        # Initialize ImageReward
        if IMAGE_REWARD_AVAILABLE:
            print("Loading ImageReward model...")
            self.ir_model = RM.load("ImageReward-v1.0", device=self.device)
        else:
            self.ir_model = None
    
    def compute_image_reward(self, image_path: str, prompt: str) -> float:
        """Compute ImageReward score."""
        if self.ir_model is None:
            return None
        try:
            score = self.ir_model.score(prompt, image_path)
            return float(score)
        except Exception as e:
            print(f"  ImageReward error: {e}")
            return None
    
    def compute_clip_score(self, image_path: str, prompt: str) -> float:
        """Compute CLIP Score between image and text prompt."""
        if not CLIP_AVAILABLE:
            return None
        
        img = Image.open(image_path).convert('RGB')
        image_input = self.clip_preprocess(img).unsqueeze(0).to(self.device)
        text_input = clip.tokenize([prompt]).to(self.device)
        
        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_input)
            text_features = self.clip_model.encode_text(text_input)
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            similarity = (image_features @ text_features.T).item()
        
        return similarity * 100
    
    def compute_mse(self, img1_path: str, img2_path: str) -> float:
        """Compute MSE between two images."""
        img1 = np.array(Image.open(img1_path).convert('RGB')).astype(np.float32) / 255.0
        img2 = np.array(Image.open(img2_path).convert('RGB')).astype(np.float32) / 255.0
        return float(np.mean((img1 - img2) ** 2))
    
    def compute_psnr(self, mse: float) -> float:
        """Compute PSNR from MSE."""
        if mse == 0:
            return float('inf')
        return float(10 * np.log10(1.0 / mse))
    
    def compute_lpips(self, img1_path: str, img2_path: str) -> float:
        """Compute LPIPS perceptual distance."""
        if not LPIPS_AVAILABLE:
            return None
        
        import torchvision.transforms as transforms
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        img1 = transform(Image.open(img1_path).convert('RGB')).unsqueeze(0).to(self.device)
        img2 = transform(Image.open(img2_path).convert('RGB')).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            distance = self.lpips_model(img1, img2)
        
        return distance.item()
    
    def compute_ssim_psnr(self, img1_path: str, img2_path: str) -> tuple:
        """Compute SSIM and PSNR using scikit-image."""
        if not SKIMAGE_AVAILABLE:
            return None, None
        
        img1 = np.array(Image.open(img1_path).convert('RGB'))
        img2 = np.array(Image.open(img2_path).convert('RGB'))
        
        ssim_value = ssim(img1, img2, channel_axis=2, data_range=255)
        psnr_value = psnr_skimage(img1, img2, data_range=255)
        
        return ssim_value, psnr_value


def main():
    parser = argparse.ArgumentParser(description='Evaluate paper experiments')
    parser.add_argument('--input-dir', type=str, default='paper_experiments',
                        help='Directory containing experiment results')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file (default: input_dir/evaluation_results.json)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Computation device')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}")
        return
    
    output_file = args.output or str(input_dir / "evaluation_results.json")
    
    print("=" * 70)
    print("📊 Paper Experiments Evaluation")
    print("   ICME 2026: Hybrid-Precision Solving")
    print("=" * 70)
    print(f"\nInput: {input_dir}")
    print(f"Output: {output_file}")
    
    # Initialize evaluator
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    evaluator = MetricsEvaluator(device)
    
    # Collect results
    all_results = {}
    summary_by_method = defaultdict(lambda: defaultdict(list))
    
    scenes = ['natural', 'portrait', 'urban', 'interior', 'food']
    methods = ['dense_flux', 'chipmunk_euler', 'hybrid_ours']
    
    print("\n" + "=" * 70)
    print("📊 Computing Metrics...")
    print("=" * 70)
    
    for scene_name in scenes:
        scene_dir = input_dir / scene_name
        if not scene_dir.exists():
            print(f"\n⚠️ Scene not found: {scene_name}")
            continue
        
        print(f"\n--- {scene_name.upper()} ---")
        
        # Get prompt for this scene
        prompt = SCENE_PROMPTS.get(scene_name, "")
        
        # Get reference image
        dense_path = scene_dir / "dense_flux.jpg"
        if not dense_path.exists():
            print(f"  ⚠️ Dense reference not found")
            continue
        
        all_results[scene_name] = {}
        
        for method_key in methods:
            method_path = scene_dir / f"{method_key}.jpg"
            if not method_path.exists():
                print(f"  ⚠️ {method_key}: Image not found")
                continue
            
            result = {}
            
            # CLIP Score
            clip_score = evaluator.compute_clip_score(str(method_path), prompt)
            if clip_score is not None:
                result['clip'] = clip_score
                summary_by_method[method_key]['clip'].append(clip_score)
            
            # ImageReward
            ir_score = evaluator.compute_image_reward(str(method_path), prompt)
            if ir_score is not None:
                result['image_reward'] = ir_score
                summary_by_method[method_key]['image_reward'].append(ir_score)
            
            # MSE/PSNR (vs Dense)
            if method_key != "dense_flux":
                mse = evaluator.compute_mse(str(dense_path), str(method_path))
                psnr = evaluator.compute_psnr(mse)
                result['mse'] = mse
                result['psnr'] = psnr
                summary_by_method[method_key]['mse'].append(mse)
                summary_by_method[method_key]['psnr'].append(psnr)
                
                # LPIPS
                lpips_val = evaluator.compute_lpips(str(dense_path), str(method_path))
                if lpips_val is not None:
                    result['lpips'] = lpips_val
                    summary_by_method[method_key]['lpips'].append(lpips_val)
                
                # SSIM
                ssim_val, psnr_sk = evaluator.compute_ssim_psnr(str(dense_path), str(method_path))
                if ssim_val is not None:
                    result['ssim'] = ssim_val
                    summary_by_method[method_key]['ssim'].append(ssim_val)
            
            all_results[scene_name][method_key] = result
            
            # Print progress
            clip_str = f"CLIP={result.get('clip', 0):.2f}" if 'clip' in result else ""
            ir_str = f"IR={result.get('image_reward', 0):.3f}" if 'image_reward' in result else ""
            mse_str = f"MSE={result.get('mse', 0):.6f}" if 'mse' in result else ""
            psnr_str = f"PSNR={result.get('psnr', 0):.2f}dB" if 'psnr' in result else ""
            print(f"  ✅ {method_key}: {clip_str} {ir_str} {mse_str} {psnr_str}")
    
    # Summary Statistics
    print("\n" + "=" * 70)
    print("📊 SUMMARY STATISTICS")
    print("=" * 70)
    
    summary_stats = {}
    
    for method_key in methods:
        method_data = summary_by_method[method_key]
        summary_stats[method_key] = {}
        
        for metric in ['clip', 'image_reward', 'mse', 'psnr', 'lpips', 'ssim']:
            if metric in method_data and len(method_data[metric]) > 0:
                values = np.array(method_data[metric])
                summary_stats[method_key][metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'count': len(values),
                }
    
    # Print main comparison table
    print(f"\n{'Method':<30} {'CLIP↑':<12} {'ImgReward↑':<14} {'MSE↓':<12} {'PSNR↑':<12}")
    print("-" * 82)
    
    for method_key in methods:
        name = METHOD_NAMES.get(method_key, method_key)
        
        clip_mean = summary_stats.get(method_key, {}).get('clip', {}).get('mean', 0)
        ir_mean = summary_stats.get(method_key, {}).get('image_reward', {}).get('mean', None)
        mse_mean = summary_stats.get(method_key, {}).get('mse', {}).get('mean', 0)
        psnr_mean = summary_stats.get(method_key, {}).get('psnr', {}).get('mean', 0)
        
        clip_str = f"{clip_mean:.2f}" if clip_mean > 0 else "-"
        ir_str = f"{ir_mean:.3f}" if ir_mean is not None else "-"
        mse_str = f"{mse_mean:.6f}" if mse_mean > 0 else "-"
        psnr_str = f"{psnr_mean:.2f}dB" if psnr_mean > 0 else "∞"
        
        print(f"{name:<30} {clip_str:<12} {ir_str:<14} {mse_str:<12} {psnr_str:<12}")
    
    # Print improvement
    euler_stats = summary_stats.get('chipmunk_euler', {})
    hybrid_stats = summary_stats.get('hybrid_ours', {})
    
    if euler_stats and hybrid_stats:
        print("\n" + "-" * 75)
        
        euler_mse = euler_stats.get('mse', {}).get('mean', 0)
        hybrid_mse = hybrid_stats.get('mse', {}).get('mean', 0)
        
        if euler_mse > 0 and hybrid_mse > 0:
            mse_improvement = (euler_mse - hybrid_mse) / euler_mse * 100
            print(f"MSE Improvement (Hybrid vs Euler): {mse_improvement:.1f}%")
        
        euler_psnr = euler_stats.get('psnr', {}).get('mean', 0)
        hybrid_psnr = hybrid_stats.get('psnr', {}).get('mean', 0)
        
        if euler_psnr > 0 and hybrid_psnr > 0:
            psnr_improvement = hybrid_psnr - euler_psnr
            print(f"PSNR Improvement (Hybrid vs Euler): +{psnr_improvement:.2f}dB")
        
        euler_clip = euler_stats.get('clip', {}).get('mean', 0)
        hybrid_clip = hybrid_stats.get('clip', {}).get('mean', 0)
        
        if euler_clip > 0 and hybrid_clip > 0:
            clip_improvement = (hybrid_clip - euler_clip) / euler_clip * 100
            print(f"CLIP Improvement (Hybrid vs Euler): {clip_improvement:+.2f}%")
        
        euler_ir = euler_stats.get('image_reward', {}).get('mean', None)
        hybrid_ir = hybrid_stats.get('image_reward', {}).get('mean', None)
        
        if euler_ir is not None and hybrid_ir is not None:
            ir_improvement = hybrid_ir - euler_ir
            print(f"ImageReward Improvement (Hybrid vs Euler): {ir_improvement:+.4f}")
    
    # Per-scene breakdown (like Table 3 in paper)
    print("\n" + "=" * 70)
    print("📊 PER-SCENE BREAKDOWN (Table 3 format)")
    print("=" * 70)
    
    print(f"\n{'Scene':<12} {'Euler MSE':<12} {'Hybrid MSE':<12} {'Improvement':<12}")
    print("-" * 50)
    
    for scene_name in scenes:
        if scene_name not in all_results:
            continue
        
        euler_mse = all_results[scene_name].get('chipmunk_euler', {}).get('mse', 0)
        hybrid_mse = all_results[scene_name].get('hybrid_ours', {}).get('mse', 0)
        
        if euler_mse > 0 and hybrid_mse > 0:
            improvement = (euler_mse - hybrid_mse) / euler_mse * 100
            print(f"{scene_name:<12} {euler_mse:<12.4f} {hybrid_mse:<12.4f} {improvement:>10.1f}%")
    
    # Save results
    output_data = {
        "per_scene": all_results,
        "summary_statistics": summary_stats,
        "scene_prompts": SCENE_PROMPTS,
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2, default=float)
    
    print(f"\n✅ Results saved to: {output_file}")
    
    print("\n" + "=" * 70)
    print("✅ Evaluation Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
