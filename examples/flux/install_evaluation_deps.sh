#!/bin/bash

echo "=========================================="
echo "安装图片质量评估依赖"
echo "=========================================="
echo ""

# 检查 conda 环境
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "⚠️ 未检测到 conda 环境"
    echo "请先激活环境: conda activate flux"
    exit 1
fi

echo "当前环境: $CONDA_DEFAULT_ENV"
echo ""

# 安装 LPIPS
echo "=== 安装 LPIPS ==="
pip install lpips

echo ""

# 安装 scikit-image
echo "=== 安装 scikit-image ==="
pip install scikit-image

echo ""

# 安装 CLIP
echo "=== 安装 CLIP ==="
pip install ftfy regex tqdm
pip install git+https://github.com/openai/CLIP.git

echo ""
echo "=========================================="
echo "✅ 所有依赖安装完成！"
echo "=========================================="
echo ""
echo "验证安装:"
python -c "import lpips; print('✅ LPIPS 安装成功')"
python -c "import skimage; print('✅ scikit-image 安装成功')"
python -c "import clip; print('✅ CLIP 安装成功')"

