#!/usr/bin/env bash

# 快速测试脚本，生成少量数据进行测试

echo "=== Ubuntu数据集快速测试脚本 ==="
echo ""

# 1. 尝试下载NLTK数据
echo "步骤1: 检查NLTK数据..."
python -c "import nltk; import os; print('NLTK数据目录:', nltk.data.path); print('检查punkt...')" 2>&1 | head -5

# 2. 生成小规模测试数据（1000个样本）
echo ""
echo "步骤2: 生成小规模训练集测试（1000个样本）..."
python create_ubuntu_dataset.py train -e 1000 --output 'train_test.csv' 2>&1 | head -20

# 3. 检查生成的文件
echo ""
echo "步骤3: 检查生成的文件..."
if [ -f "train_test.csv" ]; then
    echo "✓ train_test.csv 已生成"
    echo "文件大小: $(du -h train_test.csv | cut -f1)"
    echo "前3行内容:"
    head -3 train_test.csv
else
    echo "✗ 生成失败"
fi

echo ""
echo "如果测试成功，可以运行完整的数据集生成"

