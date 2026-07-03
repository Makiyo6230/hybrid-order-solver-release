"""
Complete Evaluation Suite for ICME 2026 Paper
==============================================

Evaluates generated images using multiple metrics:
1. CLIP Score - Text-image semantic alignment
2. ImageReward - Human preference alignment  
3. GenEval - Compositional generation quality
4. MSE/PSNR - Fidelity to dense reference (if available)

Usage:
    python evaluate_all_metrics.py --image-dir outputs/hybrid --prompt-file prompts.json

Dependencies:
    pip install torch torchvision clip image-reward transformers pillow numpy tqdm

Author: ICME 2026 Project
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm


class MetricsEvaluator:
    """Unified metrics evaluator for text-to-image generation."""
    
    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.models = {}
        self._load_models()
    
    def _load_models(self):
        """Load all evaluation models."""
        # CLIP
        print("Loading CLIP model...")
        try:
            import clip
            self.models['clip'], self.models['clip_preprocess'] = clip.load(
                "ViT-L/14", device=self.device
            )
        except Exception as e:
            print(f"Warning: CLIP loading failed: {e}")
        
        # ImageReward
        print("Loading ImageReward model...")
        try:
            import ImageReward as RM
            self.models['image_reward'] = RM.load("ImageReward-v1.0", device=self.device)
        except Exception as e:
            print(f"Warning: ImageReward loading failed: {e}")
            print("Install with: pip install image-reward")
    
    def clip_score(self, image_path: str, prompt: str) -> Optional[float]:
        """Calculate CLIP score (text-image similarity)."""
        if 'clip' not in self.models:
            return None
        
        try:
            import clip
            image = Image.open(image_path).convert('RGB')
            image_input = self.models['clip_preprocess'](image).unsqueeze(0).to(self.device)
            text_input = clip.tokenize([prompt], truncate=True).to(self.device)
            
            with torch.no_grad():
                image_features = self.models['clip'].encode_image(image_input)
                text_features = self.models['clip'].encode_text(text_input)
                
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                similarity = (image_features @ text_features.T).item()
            
            return similarity * 100  # Scale to 0-100
        except Exception as e:
            print(f"CLIP error for {image_path}: {e}")
            return None
    
    def image_reward_score(self, image_path: str, prompt: str) -> Optional[float]:
        """Calculate ImageReward score (human preference)."""
        if 'image_reward' not in self.models:
            return None
        
        try:
            score = self.models['image_reward'].score(prompt, image_path)
            return float(score)
        except Exception as e:
            print(f"ImageReward error for {image_path}: {e}")
            return None
    
    def mse_psnr(self, image_path: str, reference_path: str) -> Tuple[Optional[float], Optional[float]]:
        """Calculate MSE and PSNR against reference image."""
        try:
            img = np.array(Image.open(image_path).convert('RGB')).astype(np.float32) / 255.0
            ref = np.array(Image.open(reference_path).convert('RGB')).astype(np.float32) / 255.0
            
            if img.shape != ref.shape:
                # Resize if needed
                from PIL import Image as PILImage
                ref_img = PILImage.open(reference_path).convert('RGB')
                ref_img = ref_img.resize((img.shape[1], img.shape[0]))
                ref = np.array(ref_img).astype(np.float32) / 255.0
            
            mse = np.mean((img - ref) ** 2)
            if mse == 0:
                psnr = float('inf')
            else:
                psnr = 10 * np.log10(1.0 / mse)
            
            return float(mse), float(psnr)
        except Exception as e:
            print(f"MSE/PSNR error: {e}")
            return None, None
    
    def evaluate_single(self, image_path: str, prompt: str, 
                       reference_path: Optional[str] = None) -> Dict:
        """Evaluate a single image with all metrics."""
        results = {'image': image_path, 'prompt': prompt}
        
        # CLIP Score
        clip = self.clip_score(image_path, prompt)
        if clip is not None:
            results['clip_score'] = clip
        
        # ImageReward
        ir = self.image_reward_score(image_path, prompt)
        if ir is not None:
            results['image_reward'] = ir
        
        # MSE/PSNR (if reference provided)
        if reference_path and os.path.exists(reference_path):
            mse, psnr = self.mse_psnr(image_path, reference_path)
            if mse is not None:
                results['mse'] = mse
                results['psnr'] = psnr
        
        return results
    
    def evaluate_batch(self, items: List[Dict], 
                      reference_dir: Optional[str] = None) -> Dict:
        """
        Evaluate a batch of images.
        
        Args:
            items: List of dicts with 'image' and 'prompt' keys
            reference_dir: Optional directory with reference images (same names)
        
        Returns:
            Aggregated metrics
        """
        all_results = []
        
        for item in tqdm(items, desc="Evaluating"):
            image_path = item.get('image')
            prompt = item.get('prompt')
            
            if not image_path or not os.path.exists(image_path):
                continue
            
            # Find reference if available
            ref_path = None
            if reference_dir:
                ref_name = Path(image_path).name
                ref_path = Path(reference_dir) / ref_name
                if not ref_path.exists():
                    ref_path = None
            
            result = self.evaluate_single(image_path, prompt, 
                                         str(ref_path) if ref_path else None)
            all_results.append(result)
        
        if not all_results:
            return {}
        
        # Aggregate
        metrics = {
            'count': len(all_results),
            'results': all_results
        }
        
        # Calculate means and stds
        for key in ['clip_score', 'image_reward', 'mse', 'psnr']:
            values = [r[key] for r in all_results if key in r]
            if values:
                metrics[f'{key}_mean'] = float(np.mean(values))
                metrics[f'{key}_std'] = float(np.std(values))
        
        return metrics


def load_results(result_dir: Path) -> List[Dict]:
    """Load results from worker files or merged results."""
    # Try worker files first
    worker_files = sorted(result_dir.glob("worker_*.json"))
    if worker_files:
        all_results = []
        for wf in worker_files:
            with open(wf) as f:
                all_results.extend(json.load(f))
        all_results.sort(key=lambda x: x.get('idx', 0))
        return all_results
    
    # Try merged results
    merged_file = result_dir / "merged_results.json"
    if merged_file.exists():
        with open(merged_file) as f:
            return json.load(f)
    
    # Try any JSON file
    json_files = list(result_dir.glob("*.json"))
    if json_files:
        with open(json_files[0]) as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    
    return []


def main():
    parser = argparse.ArgumentParser(description='Complete metrics evaluation')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Directory containing generation results')
    parser.add_argument('--methods', nargs='+', default=['chipmunk', 'hybrid'],
                       help='Methods to evaluate')
    parser.add_argument('--reference-dir', type=str, default=None,
                       help='Directory with reference images for MSE/PSNR')
    parser.add_argument('--save-json', type=str, default='evaluation_results.json',
                       help='Output JSON file')
    
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    
    print("=" * 80)
    print("📊 ICME 2026 Complete Metrics Evaluation")
    print("=" * 80)
    print(f"Output directory: {output_path}")
    print(f"Methods: {args.methods}")
    print("=" * 80)
    
    # Initialize evaluator
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    evaluator = MetricsEvaluator(device=device)
    
    # Evaluate each method
    all_metrics = {}
    
    for method in args.methods:
        method_dir = output_path / method
        
        if not method_dir.exists():
            print(f"\n⚠️ Skipping {method}: directory not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Evaluating: {method}")
        print(f"{'='*60}")
        
        # Load results
        items = load_results(method_dir)
        if not items:
            print(f"No results found for {method}")
            continue
        
        print(f"Found {len(items)} items")
        
        # Filter valid items
        valid_items = [
            item for item in items 
            if item.get('image') and os.path.exists(item['image'])
        ]
        print(f"Valid items: {len(valid_items)}")
        
        if not valid_items:
            continue
        
        # Evaluate
        ref_dir = None
        if args.reference_dir:
            ref_dir = Path(args.reference_dir)
            if method != 'dense':  # Don't compare dense to itself
                ref_method_dir = ref_dir / 'dense'
                if ref_method_dir.exists():
                    ref_dir = str(ref_method_dir)
        
        metrics = evaluator.evaluate_batch(valid_items, ref_dir)
        
        # Remove individual results for summary
        summary_metrics = {k: v for k, v in metrics.items() if k != 'results'}
        all_metrics[method] = summary_metrics
        
        # Save detailed results
        detail_file = method_dir / "evaluation_details.json"
        with open(detail_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Detailed results saved to: {detail_file}")
    
    # Print comparison table
    print("\n" + "=" * 90)
    print("📊 RESULTS COMPARISON")
    print("=" * 90)
    
    header = f"{'Method':<15} {'CLIP Score':<15} {'ImageReward':<15} {'MSE':<12} {'PSNR':<12} {'N':<8}"
    print(header)
    print("-" * 90)
    
    for method in args.methods:
        if method not in all_metrics:
            continue
        m = all_metrics[method]
        
        clip_str = f"{m.get('clip_score_mean', 0):.2f}±{m.get('clip_score_std', 0):.2f}" if 'clip_score_mean' in m else "N/A"
        ir_str = f"{m.get('image_reward_mean', 0):.3f}±{m.get('image_reward_std', 0):.2f}" if 'image_reward_mean' in m else "N/A"
        mse_str = f"{m.get('mse_mean', 0):.4f}" if 'mse_mean' in m else "N/A"
        psnr_str = f"{m.get('psnr_mean', 0):.2f}" if 'psnr_mean' in m else "N/A"
        
        print(f"{method:<15} {clip_str:<15} {ir_str:<15} {mse_str:<12} {psnr_str:<12} {m.get('count', 0):<8}")
    
    # Calculate improvements
    if 'chipmunk' in all_metrics and 'hybrid' in all_metrics:
        print("\n" + "-" * 90)
        print("📈 IMPROVEMENTS (Hybrid vs Chipmunk)")
        
        c = all_metrics['chipmunk']
        h = all_metrics['hybrid']
        
        if 'clip_score_mean' in c and 'clip_score_mean' in h:
            clip_imp = (h['clip_score_mean'] - c['clip_score_mean']) / c['clip_score_mean'] * 100
            print(f"  CLIP Score: {clip_imp:+.2f}%")
        
        if 'image_reward_mean' in c and 'image_reward_mean' in h:
            ir_imp = h['image_reward_mean'] - c['image_reward_mean']
            print(f"  ImageReward: {ir_imp:+.4f}")
        
        if 'mse_mean' in c and 'mse_mean' in h:
            mse_imp = (c['mse_mean'] - h['mse_mean']) / c['mse_mean'] * 100
            print(f"  MSE Reduction: {mse_imp:.1f}%")
        
        if 'psnr_mean' in c and 'psnr_mean' in h:
            psnr_imp = h['psnr_mean'] - c['psnr_mean']
            print(f"  PSNR Improvement: {psnr_imp:+.2f} dB")
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'output_dir': str(output_path),
        'methods': args.methods,
        'metrics': all_metrics
    }
    
    save_path = output_path / args.save_json
    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Summary saved to: {save_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
