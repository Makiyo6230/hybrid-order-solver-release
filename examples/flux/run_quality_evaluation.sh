#!/bin/bash

echo "=========================================="
echo "完整质量评估流程（使用现有评估系统）"
echo "=========================================="
echo ""

PROMPT="A cat sitting on a table"
SEED=42

# Step 1: 生成参考图片（Chipmunk Only, 50 steps）
echo "=== Step 1: 生成参考图片（Chipmunk Only, 50 steps）==="
if [ ! -f "output/reference_chipmunk_only/img_0.jpg" ]; then
    echo "生成参考图片..."
    python -m flux.cli \
        --name flux-dev \
        --prompt "$PROMPT" \
        --output_dir "output/reference_chipmunk_only" \
        --width 1024 \
        --height 1024 \
        --guidance 3.5 \
        --seed $SEED \
        --num_steps 50 \
        --chipmunk-config chipmunk-config.yml
else
    echo "✅ 参考图片已存在，跳过生成"
fi

echo ""
echo "---"
echo ""

# Step 2: 生成测试图片（不同配置）
echo "=== Step 2: 生成测试图片 ==="

# Test 1: 当前配置 (5 full steps - 已修复)
echo "Test 1: 5 full steps (当前配置)..."
python -m flux.cli \
    --name flux-dev \
    --prompt "$PROMPT" \
    --output_dir "output/eval_test1_5steps" \
    --width 1024 \
    --height 1024 \
    --guidance 3.5 \
    --seed $SEED \
    --use_adaptive_solver \
    --rtol 0.1 \
    --atol 0.01 \
    --solver_order 2 \
    --chipmunk-config chipmunk-config-with-patchify.yml

# Test 2: 6 full steps (质量优先)
echo "Test 2: 6 full steps (质量优先)..."
python -m flux.cli \
    --name flux-dev \
    --prompt "$PROMPT" \
    --output_dir "output/eval_test2_6steps" \
    --width 1024 \
    --height 1024 \
    --guidance 3.5 \
    --seed $SEED \
    --use_adaptive_solver \
    --rtol 0.1 \
    --atol 0.01 \
    --solver_order 2 \
    --chipmunk-config chipmunk-config-quality.yml

# Test 3: 更多步数 (rtol=0.07, 预期 10-11 步)
echo "Test 3: 更多步数 (rtol=0.07, 预期 10-11 步)..."
python -m flux.cli \
    --name flux-dev \
    --prompt "$PROMPT" \
    --output_dir "output/eval_test3_more_steps" \
    --width 1024 \
    --height 1024 \
    --guidance 3.5 \
    --seed $SEED \
    --use_adaptive_solver \
    --rtol 0.07 \
    --atol 0.007 \
    --solver_order 2 \
    --chipmunk-config chipmunk-config-quality.yml

echo ""
echo "---"
echo ""

# Step 3: 检查评估依赖
echo "=== Step 3: 检查评估依赖 ==="
python -c "import lpips" 2>/dev/null && echo "✅ LPIPS 已安装" || echo "⚠️ 需要安装 lpips: pip install lpips"
python -c "import clip" 2>/dev/null && echo "✅ CLIP 已安装" || echo "⚠️ 需要安装 CLIP: pip install git+https://github.com/openai/CLIP.git"

echo ""
echo "---"
echo ""

# Step 4: 运行质量评估（使用现有评估系统）
echo "=== Step 4: 运行质量评估 ==="
python evaluate_adaptive_quality.py \
    --reference_dir "output/reference_chipmunk_only" \
    --test_dirs \
        "output/eval_test1_5steps" \
        "output/eval_test2_6steps" \
        "output/eval_test3_more_steps" \
    --prompt "$PROMPT" \
    --output "adaptive_quality_results.txt"

echo ""
echo "=========================================="
echo "✅ 评估完成！"
echo "=========================================="
echo ""
echo "结果文件: adaptive_quality_results.txt"
echo ""
echo "图片位置:"
echo "  参考 (Chipmunk Only, 50 steps): output/reference_chipmunk_only/"
echo "  Test 1 (5 full steps): output/eval_test1_5steps/"
echo "  Test 2 (6 full steps): output/eval_test2_6steps/"
echo "  Test 3 (更多步数): output/eval_test3_more_steps/"
echo ""
echo "下一步："
echo "  1. 查看评估结果: cat adaptive_quality_results.txt"
echo "  2. 下载图片对比: scp -r output/eval_* ./"
echo "  3. 根据 LPIPS 和 CLIP Score 选择最佳配置"


