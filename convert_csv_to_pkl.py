"""
Convert CSV format data to .pkl format for LSTM/RNN models
"""
import pickle as cPickle
import csv
import numpy as np
import sys
import os
from collections import Counter

def load_train_data(csv_file):
    """Load training data in format: Context, Utterance, Label"""
    print(f"Loading {csv_file}...")
    C = []
    R = []
    Y = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        
        for line in reader:
            C.append(line[0])
            R.append(line[1])
            Y.append(int(float(line[2])))
    
    print(f"Loaded {len(C)} samples")
    return {'c': C, 'r': R, 'y': Y}

def load_ranking_data(csv_file):
    """Load test/valid data in ranking format"""
    print(f"Loading {csv_file}...")
    C = []
    R = []
    Y = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        
        for line in reader:
            C.append(line[0])  # Context
            R.append(line[1])  # Ground truth
            Y.append(1)  # All ground truth are correct
    
    print(f"Loaded {len(C)} samples")
    return {'c': C, 'r': R, 'y': Y}

def build_vocab(datasets):
    """Build vocabulary from all datasets"""
    vocab = Counter()
    
    for dataset in datasets:
        for text in dataset['c'] + dataset['r']:
            tokens = text.split()
            vocab.update(tokens)
    
    # Add special tokens
    vocab['__UNK__'] = 1  # Unknown word
    vocab['__EOS__'] = 1  # End of sequence
    
    print(f"Vocabulary size: {len(vocab)}")
    return vocab

def create_word_embeddings(vocab, embedding_dim=300):
    """Create random word embeddings"""
    embeddings = {}
    for word in vocab:
        embeddings[word] = np.random.randn(embedding_dim).astype(np.float32)
    
    # Add special tokens
    embeddings['__UNK__'] = np.random.randn(embedding_dim).astype(np.float32)
    embeddings['__EOS__'] = np.random.randn(embedding_dim).astype(np.float32)
    
    return embeddings

def tokens_to_indices(text, word_to_idx, max_len=160):
    """Convert text to sequence of indices"""
    tokens = text.split()
    unk_idx = word_to_idx.get('__UNK__', 0)
    eos_idx = word_to_idx.get('__EOS__', 1)
    
    indices = [word_to_idx.get(token, unk_idx) for token in tokens[:max_len]]
    
    # Pad to max_len
    if len(indices) < max_len:
        indices += [eos_idx] * (max_len - len(indices))
    
    return indices

def convert_dataset(dataset, word_to_idx, max_len=160):
    """Convert text dataset to index sequences"""
    converted = {'c': [], 'r': [], 'y': []}
    
    for c, r, y in zip(dataset['c'], dataset['r'], dataset['y']):
        converted['c'].append(tokens_to_indices(c, word_to_idx, max_len))
        converted['r'].append(tokens_to_indices(r, word_to_idx, max_len))
        converted['y'].append(y)
    
    # Convert to numpy arrays
    for key in ['c', 'r', 'y']:
        converted[key] = np.array(converted[key], dtype=np.int32)
    
    return converted

def create_embedding_matrix(embeddings, vocab):
    """Create embedding matrix"""
    vocab_size = len(vocab)
    embedding_dim = len(list(embeddings.values())[0])
    
    W = np.zeros((vocab_size, embedding_dim), dtype=np.float32)
    
    for i, word in enumerate(vocab.keys()):
        if word in embeddings:
            W[i] = embeddings[word]
    
    return W, dict(enumerate(vocab.keys()))

def main():
    # File paths
    train_file = 'src/train.csv'
    valid_file = 'src/valid.csv'
    test_file = 'src/test.csv'
    
    output_dir = 'ubottu/data'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    train_data = load_train_data(train_file)
    valid_data = load_ranking_data(valid_file)
    test_data = load_ranking_data(test_file)
    
    # Build vocabulary
    print("Building vocabulary...")
    vocab_counter = build_vocab([train_data, valid_data, test_data])
    
    # Create word index map
    # Ensure special tokens are at the beginning
    vocab_list = ['__UNK__', '__EOS__']
    for word in vocab_counter:
        if word not in ['__UNK__', '__EOS__']:
            vocab_list.append(word)
    
    word_to_idx = {word: idx for idx, word in enumerate(vocab_list)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    # Create embeddings
    print("Creating random embeddings...")
    embeddings = create_word_embeddings(vocab_counter, embedding_dim=300)
    
    # Create embedding matrix
    W, _ = create_embedding_matrix(embeddings, vocab_counter)
    
    # Convert datasets
    print("Converting datasets...")
    train_converted = convert_dataset(train_data, word_to_idx, max_len=160)
    valid_converted = convert_dataset(valid_data, word_to_idx, max_len=160)
    test_converted = convert_dataset(test_data, word_to_idx, max_len=160)
    
    # Save
    print(f"Saving to {output_dir}/...")
    
    # Save datasets
    with open(f'{output_dir}/dataset.pkl', 'wb') as f:
        cPickle.dump((train_converted, valid_converted, test_converted), f)
    
    # Save embedding matrix
    with open(f'{output_dir}/W.pkl', 'wb') as f:
        cPickle.dump((W, word_to_idx), f)
    
    print("Conversion complete!")
    print(f"Datasets saved to: {output_dir}/dataset.pkl")
    print(f"Embeddings saved to: {output_dir}/W.pkl")

if __name__ == '__main__':
    main()

