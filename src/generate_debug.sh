#!/usr/bin/env bash

# Debug version of generate script with more verbose output

echo "Step 1: Downloading NLTK data..."
python download_punkt.py
echo "NLTK data download completed!"

echo "Step 2: Generating triangram dataset..."
echo "This may take a long time..."

python create_ubuntu_dataset.py train -e 1000000 --output 'train.csv' --max_context_length 20
echo "Training set generated!"

python create_ubuntu_dataset.py test -n 9 --output 'test.csv' --max_context_length 20
echo "Test set generated!"

python create_ubuntu_dataset.py valid -n 9 --output 'valid.csv' --max_context_length 20
echo "Validation set generated!"

echo "All datasets generated successfully!"

