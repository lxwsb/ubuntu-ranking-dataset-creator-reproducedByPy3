#!/bin/bash

echo "=== Running PyTorch LSTM Dual Encoder ==="
echo ""

# 安装依赖（如果未安装）
python -c "import torch; print(f'PyTorch version: {torch.__version__}')" || {
    echo "Installing PyTorch..."
    pip install torch
}

# 运行模型
python simple_lstm_pytorch.py

echo ""
echo "=== Done ==="

