"""
评估MSCOCO 10K大规模测试结果
对齐Chipmunk论文的评估方法
"""

import os
import json
import numpy as np
from pathlib import Path
import torch
from PIL import Image
import clip
from tqdm import tqdm
import argparse


def load_clip_model(device='cuda'):
    """加载CLIP模型"""
    print("Loading CLIP model...")
    model, preprocess = clip.load("ViT-L/14", device=device)
    return model, preprocess


def calculate_clip_score(image_path, prompt, model, preprocess, device):
    """计算单个图片的CLIP score"""
    try:
        image = Image.open(image_path).convert('RGB')
        image_input = preprocess(image).unsqueeze(0).to(device)
        text_input = clip.tokenize([prompt]).to(device)
        
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_input)
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            similarity = (image_features @ text_features.T).item()
        
        return similarity * 100
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def evaluate_strategy(strategy_name, prompts_dir, output_base_dir, model, preprocess, device):
    """评估单个策略"""
    print(f"\n{'='*80}")
    print(f"Evaluating: {strategy_name}")
    print(f"{'='*80}")
    
    strategy_dir = Path(output_base_dir) / strategy_name
    
    if not strategy_dir.exists():
        print(f"⚠️ Directory not found: {strategy_dir}")
        return None
    
    # 加载prompts
    prompt_batches = sorted(Path(prompts_dir).glob('batch_*.json'))
    all_prompts = []
    for batch_file in prompt_batches:
        with open(batch_file) as f:
            batch_data = json.load(f)
            all_prompts.extend(batch_data['prompts'])
    
    print(f"Total prompts: {len(all_prompts)}")
    
    # 评估每个batch
    clip_scores = []
    times = []
    failed_count = 0
    
    batch_dirs = sorted(strategy_dir.glob('batch_*'))
    
    for batch_dir in tqdm(batch_dirs, desc="Processing batches"):
        # 只处理真正的batch目录，跳过batch_0000.log这类文件
        if not batch_dir.is_dir():
            continue
        batch_idx = int(batch_dir.name.split('_')[1])
        
        # 读取log获取时间
        log_file = Path(str(batch_dir) + '.log')
        if log_file.exists():
            # 解析时间（简化版，实际需要更复杂的解析）
            pass
        
        # 评估batch中的每个prompt
        prompt_dirs = sorted(batch_dir.glob('prompt_*'))
        
        for prompt_dir in prompt_dirs:
            prompt_idx = int(prompt_dir.name.split('_')[1])
            global_idx = batch_idx * 100 + prompt_idx  # 假设batch_size=100
            
            if global_idx >= len(all_prompts):
                continue
            
            prompt = all_prompts[global_idx]
            
            # 查找生成的图片
            img_files = list(prompt_dir.glob('img_*.png')) + list(prompt_dir.glob('img_*.jpg'))
            
            if img_files:
                img_path = img_files[0]
                clip_score = calculate_clip_score(img_path, prompt, model, preprocess, device)
                
                if clip_score is not None:
                    clip_scores.append(clip_score)
                else:
                    failed_count += 1
            else:
                failed_count += 1
    
    if not clip_scores:
        print(f"❌ No valid results for {strategy_name}")
        return None
    
    # 统计
    results = {
        'strategy': strategy_name,
        'total_prompts': len(all_prompts),
        'successful': len(clip_scores),
        'failed': failed_count,
        'clip_mean': np.mean(clip_scores),
        'clip_std': np.std(clip_scores),
        'clip_median': np.median(clip_scores),
        'clip_min': np.min(clip_scores),
        'clip_max': np.max(clip_scores),
    }
    
    print(f"\n📊 Results:")
    print(f"  Successful: {results['successful']} / {results['total_prompts']}")
    print(f"  CLIP Score: {results['clip_mean']:.2f} ± {results['clip_std']:.2f}")
    print(f"  Median: {results['clip_median']:.2f}")
    print(f"  Range: [{results['clip_min']:.2f}, {results['clip_max']:.2f}]")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts-dir', default='prompts_mscoco')
    parser.add_argument('--output-dir', default='outputs_mscoco_10k')
    parser.add_argument('--strategies', nargs='+', 
                       default=['baseline', 'hybrid_every5', 'full_order2', 'original_flux'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-json', default='mscoco_10k_results.json')
    args = parser.parse_args()
    
    print("="*80)
    print("MSCOCO 10K Evaluation")
    print("="*80)
    
    # 加载CLIP模型
    model, preprocess = load_clip_model(args.device)
    
    # 评估每个策略
    all_results = {}
    
    for strategy in args.strategies:
        results = evaluate_strategy(
            strategy,
            args.prompts_dir,
            args.output_dir,
            model,
            preprocess,
            args.device
        )
        
        if results:
            all_results[strategy] = results
    
    # 保存结果
    with open(args.output_json, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ Results saved to: {args.output_json}")
    
    # 生成对比表格
    print("\n" + "="*80)
    print("📊 Comparison Table")
    print("="*80)
    print(f"{'Strategy':<20} {'CLIP Score':<15} {'Std':<10} {'Samples':<10}")
    print("-"*80)
    
    # 按CLIP score排序
    sorted_strategies = sorted(
        all_results.items(),
        key=lambda x: x[1]['clip_mean'],
        reverse=True
    )
    
    for rank, (strategy, results) in enumerate(sorted_strategies, 1):
        marker = "👑" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        print(f"{marker} {strategy:<18} {results['clip_mean']:<15.2f} "
              f"{results['clip_std']:<10.2f} {results['successful']:<10}")
    
    print("\n" + "="*80)
    print("✅ Evaluation complete!")
    print("="*80)


if __name__ == '__main__':
    main()
