# 下一步：运行 LSTM/RNN 模型

## 已完成
✅ 数据集生成 (train.csv, test.csv, valid.csv)
✅ 代码 Python 3 兼容性修复
✅ TF-IDF 基线模型运行

## 下一步操作

### 步骤 1：安装依赖

```bash
# 检查依赖
python -c "import theano, lasagne; print('OK')" || pip install theano lasagne

# 如果 Theano/Lasagne 安装困难，考虑使用 PyTorch 替代
pip install torch torchvision
```

### 步骤 2：转换数据格式

```bash
cd ubuntu-ranking-dataset-creator-master
python convert_csv_to_pkl.py
```

这将创建：
- `ubottu/data/dataset.pkl` - 训练/验证/测试数据
- `ubottu/data/W.pkl` - 词嵌入矩阵

### 步骤 3：运行模型

#### 选项 A：使用原始 Theano 代码

```bash
cd ubottu/src

# 运行 RNN
python main.py --encoder rnn --batch_size=512 --hidden_size=50 --optimizer adam --lr 0.001 --fine_tune_W=True --fine_tune_M=True --input_dir ../data --dataset_fname dataset.pkl --W_fname W.pkl

# 运行 LSTM
python main.py --encoder lstm --batch_size=256 --hidden_size=300 --optimizer adam --lr 0.001 --fine_tune_W=True --fine_tune_M=True --input_dir ../data --dataset_fname dataset.pkl --W_fname W.pkl
```

#### 选项 B：使用现代框架（推荐）

如果 Theano/Lasagne 安装遇到问题，可以考虑：

1. **使用 PyTorch 重写** - 更易维护
2. **使用 Keras** - 更简单的接口
3. **使用 Transformers** - 使用 BERT 等预训练模型

### 步骤 4：查看结果

所有模型会输出：
- Recall@1, Recall@2, Recall@5 指标
- 1 in 2 任务的准确率

### 预期运行时间

- **TF-IDF**: 已完成 ✅
- **RNN**: ~2-4 小时
- **LSTM**: ~4-8 小时

## 常见问题

### Q: Theano/Lasagne 安装失败？
A: 这两个库已经停止维护。推荐：
1. 使用 PyTorch 重写
2. 使用 TensorFlow 2.x
3. 直接使用预训练模型（Transformers）

### Q: 内存不足？
A: 减小 batch_size：
```bash
--batch_size=128  # 或更小
```

### Q: 运行太慢？
A: 使用 GPU（如果可用）：
```bash
THEANO_FLAGS=device=gpu,floatX=float32 python main.py ...
```

## 对比基线

| 模型 | 1 in 2 | recall@1 | recall@2 | recall@5 |
|------|--------|----------|----------|----------|
| TF-IDF | 74.9% | 48.8% | - | 76.3% |
| RNN | 77.7% | 37.9% | 56.1% | 83.6% |
| LSTM | 86.9% | 55.2% | 72.1% | 92.4% |

## 推荐路径

**如果你想要快速验证：**
1. 继续 TF-IDF（已完成）
2. 直接尝试 PyTorch/Transformers

**如果你想重现论文结果：**
1. 安装 Theano/Lasagne
2. 转换数据格式
3. 运行所有模型

**如果你想做研究：**
1. 在 TF-IDF 基础上改进
2. 尝试现代架构（BERT, GPT）
3. 进行实验创新

