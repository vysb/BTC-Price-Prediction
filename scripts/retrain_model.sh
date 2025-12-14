#!/bin/bash
# Quick script to retrain the neural network model

set -e

# Default values
CUTOFF_TIME="${1:-2021-01-30}"
MODEL_PATH="${2:-models/neural_test_model.pkl}"
EPOCHS="${3:-50}"

echo "========================================="
echo "Retraining Neural Network Model"
echo "========================================="
echo "Cutoff time: $CUTOFF_TIME"
echo "Model path: $MODEL_PATH"
echo "Epochs: $EPOCHS"
echo "========================================="
echo ""

# Activate virtual environment
source .venv/bin/activate

# Train model
python scripts/train_neural_model.py \
  --cutoff-time "$CUTOFF_TIME" \
  --epochs "$EPOCHS" \
  --save-path "$MODEL_PATH"

echo ""
echo "========================================="
echo "Training completed!"
echo "Model saved to: $MODEL_PATH"
echo "========================================="

