"""
Simple LSTM Dual Encoder for Ubuntu Dialogue Corpus
使用 PyTorch 实现的简化版本
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import cosine
from tqdm import tqdm
import os

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class DualEncoderRNN(nn.Module):
    """双编码器 RNN 模型"""
    
    def __init__(self, vocab_size, embedding_dim=300, hidden_size=100, num_layers=1, use_lstm=True):
        super(DualEncoderRNN, self).__init__()
        
        self.use_lstm = use_lstm
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        if use_lstm:
            self.rnn = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)
            self.name = "LSTM"
        else:
            self.rnn = nn.RNN(embedding_dim, hidden_size, num_layers, batch_first=True)
            self.name = "RNN"
        
        # 相似度计算矩阵
        self.M = nn.Parameter(torch.randn(hidden_size, hidden_size))
        
    def encode(self, x):
        """编码输入序列"""
        embedded = self.embedding(x)
        
        if self.use_lstm:
            rnn_out, (hidden, _) = self.rnn(embedded)
        else:
            rnn_out, hidden = self.rnn(embedded)
        
        # 使用最后时刻的隐藏状态
        return rnn_out[:, -1, :]
    
    def forward(self, context, response):
        """计算 context 和 response 的相似度"""
        h_context = self.encode(context)
        h_response = self.encode(response)
        
        # 计算相似度分数
        score = torch.sum(h_context * torch.matmul(h_response, self.M), dim=1)
        
        return score

def load_training_data(csv_file, limit=None):
    """加载训练数据"""
    contexts = []
    responses = []
    labels = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        
        for i, line in enumerate(reader):
            if limit and i >= limit:
                break
            contexts.append(line[0])
            responses.append(line[1])
            labels.append(int(float(line[2])))
    
    print(f"Loaded {len(contexts)} training samples")
    return contexts, responses, labels

def load_ranking_data(csv_file):
    """加载排名格式的测试/验证数据"""
    contexts = []
    candidates = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        
        for line in reader:
            contexts.append(line[0])
            candidates.append(line[1:11])  # Ground truth + 9 distractors
    
    print(f"Loaded {len(contexts)} samples")
    return contexts, candidates

def tokens_to_sequences(text, word_to_idx, max_len=160):
    """将文本转换为索引序列"""
    tokens = text.split()
    seq = [word_to_idx.get(token, 0) for token in tokens[:max_len]]
    
    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    
    return seq

def build_vocab(datasets):
    """构建词表"""
    from collections import Counter
    
    vocab_counter = Counter()
    vocab_counter['__UNK__'] = 1
    vocab_counter['__EOS__'] = 1
    
    for dataset in datasets:
        for text in dataset:
            vocab_counter.update(text.split())
    
    # 创建词到索引的映射
    vocab_list = ['__UNK__', '__EOS__'] + [word for word in vocab_counter if word not in ['__UNK__', '__EOS__']]
    word_to_idx = {word: idx for idx, word in enumerate(vocab_list)}
    
    print(f"Vocabulary size: {len(word_to_idx)}")
    return word_to_idx

def evaluate_ranking(model, contexts, candidates, word_to_idx, batch_size=16, group_sizes=[2, 10]):
    """评估排名任务 - 支持 1in2 和 1in10 - 优化版本"""
    model.eval()
    results = {}
    
    for group_size in group_sizes:
        print(f"  Evaluating 1 in {group_size}...")
        total_recall_1 = 0
        total_recall_2 = 0
        total_recall_5 = 0
        
        with torch.no_grad():
            # 使用进度条
            from tqdm import tqdm
            
            for i in tqdm(range(0, len(contexts), batch_size), desc=f"  Processing {group_size}选1", leave=False):
                batch_contexts = contexts[i:i+batch_size]
                batch_candidates = candidates[i:i+batch_size]
                
                # 转换为索引
                ctx_seqs = [tokens_to_sequences(ctx, word_to_idx) for ctx in batch_contexts]
                
                for ctx_seq, cands in zip(ctx_seqs, batch_candidates):
                    # 只取前 group_size 个候选
                    cands_subset = cands[:group_size]
                    
                    # ⚠️ 重要：打乱候选顺序，避免位置偏差
                    indices = list(range(len(cands_subset)))
                    np.random.shuffle(indices)
                    shuffled_cands = [cands_subset[i] for i in indices]
                    ground_truth_pos = indices.index(0)  # 记录正确答案的真实位置
                    
                    cand_seqs = [tokens_to_sequences(cand, word_to_idx) for cand in shuffled_cands]
                    
                    # 为每个候选单独计算分数
                    ctx_repeated = torch.tensor([ctx_seq] * len(cand_seqs), device=device)
                    cand_tensors = torch.tensor(cand_seqs, device=device)
                    
                    # 计算分数 - 输入应该是 (context, response) 对
                    scores = model(ctx_repeated, cand_tensors).cpu().numpy()
                    
                    # 找到最高分数的位置
                    pred = np.argmax(scores)
                    
                    # 检查预测位置是否是正确答案
                    if pred == ground_truth_pos:
                        total_recall_1 += 1
                    
                    # 对于 recall@2，需要检查正确答案是否在前2位（包括自身）
                    top2_indices = np.argsort(scores)[-2:]  # 获取最高的两个位置
                    if ground_truth_pos in top2_indices:
                        total_recall_2 += 1
                    
                    # 对于 recall@5，检查正确答案是否在前5位
                    if group_size >= 5:
                        top5_indices = np.argsort(scores)[-5:]
                        if ground_truth_pos in top5_indices:
                            total_recall_5 += 1
        
        recall_1 = total_recall_1 / len(contexts)
        recall_2 = total_recall_2 / len(contexts)
        recall_5 = total_recall_5 / len(contexts) if group_size >= 5 else None
        
        results[group_size] = {
            'recall@1': recall_1,
            'recall@2': recall_2,
            'recall@5': recall_5
        }
    
    return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'rnn'], help='Model type: lstm or rnn')
    parser.add_argument('--hidden_size', type=int, default=200, help='Hidden size')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--limit', type=int, default=100000, help='Training samples limit')
    args = parser.parse_args()
    
    model_name = args.model.upper()
    print(f"=== PyTorch {model_name} Dual Encoder ===")
    
    # 加载数据
    print("\n1. Loading data...")
    train_contexts, train_responses, train_labels = load_training_data('src/train.csv', limit=args.limit)
    
    # 构建词表
    print("\n2. Building vocabulary...")
    all_texts = train_contexts + train_responses
    word_to_idx = build_vocab([all_texts])
    vocab_size = len(word_to_idx)
    
    # 创建模型
    print(f"\n3. Creating {model_name} model...")
    use_lstm = (args.model == 'lstm')
    if use_lstm:
        hidden_size = args.hidden_size
    else:
        hidden_size = 100  # RNN 通常用更小的 hidden size
    
    model = DualEncoderRNN(vocab_size, embedding_dim=300, hidden_size=hidden_size, 
                          num_layers=1, use_lstm=use_lstm).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练
    print("\n4. Training...")
    n_epochs = args.epochs
    batch_size = 64
    
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        
        # 使用全部训练数据（或更大的采样）
        # 为了加速，这里使用无放回采样，但每轮都重新采样
        if len(train_contexts) > 50000:
            # 大数据集：每次采样一定数量
            indices = np.random.choice(len(train_contexts), size=50000, replace=False)
        else:
            # 小数据集：使用全部数据
            indices = np.arange(len(train_contexts))
            np.random.shuffle(indices)
        
        for i in tqdm(range(0, len(indices), batch_size), desc=f"Epoch {epoch+1}"):
            batch_indices = indices[i:i+batch_size]
            
            # 获取批次数据
            batch_contexts = [tokens_to_sequences(train_contexts[idx], word_to_idx) 
                            for idx in batch_indices]
            batch_responses = [tokens_to_sequences(train_responses[idx], word_to_idx) 
                            for idx in batch_indices]
            batch_labels = torch.tensor([train_labels[idx] for idx in batch_indices], 
                                      dtype=torch.float, device=device)
            
            # 转换为tensor
            ctx_tensor = torch.tensor(batch_contexts, device=device)
            resp_tensor = torch.tensor(batch_responses, device=device)
            
            # 前向传播
            scores = model(ctx_tensor, resp_tensor)
            
            # 计算损失（二分类）
            loss = nn.BCEWithLogitsLoss()(scores, batch_labels)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Avg Loss: {total_loss/len(range(0, len(indices), batch_size)):.4f}")
    
    # 评估
    print("\n5. Evaluating on test set...")
    test_contexts, test_candidates = load_ranking_data('src/test.csv')
    
    results = evaluate_ranking(model, test_contexts, test_candidates, word_to_idx)
    
    print(f"\n=== Results ===")
    for group_size in [2, 10]:
        print(f"\n1 in {group_size} (10选1 任务):")
        result = results[group_size]
        print(f"  Recall@1: {result['recall@1']:.4f} ({result['recall@1']*100:.2f}%)")
        if group_size >= 2:
            print(f"  Recall@2: {result['recall@2']:.4f} ({result['recall@2']*100:.2f}%)")
        if result['recall@5'] is not None:
            print(f"  Recall@5: {result['recall@5']:.4f} ({result['recall@5']*100:.2f}%)")

if __name__ == '__main__':
    main()

