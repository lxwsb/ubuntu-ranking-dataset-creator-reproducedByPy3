#!/bin/bash

# 运行 Ubuntu 对话回复选择模型

echo "=== Ubuntu 对话回复选择模型训练 ==="
echo ""

# 步骤1：转换数据格式
echo "Step 1: Converting CSV to .pkl format..."
python convert_csv_to_pkl.py

# 步骤2：检查依赖
echo ""
echo "Step 2: Checking dependencies..."
python -c "import theano, lasagne; print('Theano:', theano.__version__); print('Lasagne:', lasagne.__version__)" || {
    echo "Warning: Theano/Lasagne not found. You may need to install them."
    echo "Install command: pip install theano lasagne"
}

# 步骤3：运行 TF-IDF 基线
echo ""
echo "Step 3: Running TF-IDF baseline..."
cd ubottu/src
python tfidf.py
cd ../..

# 步骤4：运行 RNN 模型
echo ""
echo "Step 4: Running RNN model..."
cd ubottu/src
python main.py --encoder rnn --batch_size=512 --hidden_size=50 --optimizer adam --lr 0.001 --fine_tune_W=True --fine_tune_M=True --input_dir ../data --dataset_fname dataset.pkl --W_fname W.pkl &
cd ../..

# 步骤5：运行 LSTM 模型
echo ""
echo "Step 5: Running LSTM model..."
cd ubottu/src
python main.py --encoder lstm --batch_size=256 --hidden_size=300 --optimizer adam --lr 0.001 --fine_tune_W=True --fine_tune_M=True --input_dir ../data --dataset_fname dataset.pkl --W_fname W.pkl &
cd ../..

echo ""
echo "All models started. Check the output for results."

