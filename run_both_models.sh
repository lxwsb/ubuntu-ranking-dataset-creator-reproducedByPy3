#!/bin/bash

echo "=== Running PyTorch Models ==="
echo ""

# 检查 PyTorch
python -c "import torch; print(f'PyTorch version: {torch.__version__}')" || {
    echo "Installing PyTorch..."
    pip install torch tqdm scikit-learn
}

echo ""
echo "========================================="
echo "Running RNN Model..."
echo "========================================="
python simple_lstm_pytorch.py --model rnn --hidden_size 100 --epochs 5 --limit 100000

echo ""
echo "========================================="
echo "Running LSTM Model..."
echo "========================================="
python simple_lstm_pytorch.py --model lstm --hidden_size 200 --epochs 5 --limit 100000

echo ""
echo "=== All models completed ==="

