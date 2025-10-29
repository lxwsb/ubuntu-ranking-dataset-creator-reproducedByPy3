# RNN vs LSTM 模型对比

## 使用说明

### 单独运行 RNN
```bash
cd ubuntu-ranking-dataset-creator-master
python simple_lstm_pytorch.py --model rnn --hidden_size 100 --epochs 10 --limit 100000
```

### 单独运行 LSTM
```bash
python simple_lstm_pytorch.py --model lstm --hidden_size 200 --epochs 10 --limit 100000
```

### 运行两个模型
```bash
bash run_both_models.sh
```

## 参数说明

- `--model`: 模型类型 (rnn 或 lstm)
- `--hidden_size`: 隐藏层大小
  - RNN: 建议 50-100
  - LSTM: 建议 200-300
- `--epochs`: 训练轮数
- `--limit`: 训练样本数限制（默认 100,000）

## 预期结果

根据原始论文：

| 模型 | 1 in 2 | recall@1 | recall@5 |
|------|--------|----------|----------|
| RNN | 77.7% | 37.9% | 83.6% |
| LSTM | 86.9% | 55.2% | 92.4% |

## 模型差异

### RNN
- 简单循环单元
- 训练更快
- 性能中等
- 适合快速实验

### LSTM
- 长短期记忆单元
- 训练较慢
- 性能最好
- 适合最终结果

## 训练时间（估计）

- RNN: ~2-4 小时
- LSTM: ~4-8 小时

*注：取决于硬件和数据量限制*

