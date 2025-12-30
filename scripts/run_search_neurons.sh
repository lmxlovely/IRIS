#!/bin/bash
set -euo pipefail

# ===============================================================
# Neuron Activation Search Script
# Searches for neuron activations across BFI traits and topics
# ===============================================================

export CUDA_VISIBLE_DEVICES=0

# Model path (place your LLaMA3 model here)
MODEL_PATH="model_weights/llama3"

# Topic dataset directory (contains BFI subdirectories with topic files)
TOPIC_DIR="data/topic_search"

# Output directories
ANSWER_DIR="outputs/neuron_search/answers"
NEURON_DIR="outputs/neuron_search/activations"

# Personality description file
PERSONALITY_DESC="data/description.json"

# Batch size for processing
BATCH_SIZE=32

# Validate model exists
[ -f "$MODEL_PATH/config.json" ] || { echo "Model config not found at $MODEL_PATH"; exit 1; }

# Run the search script
python src/search_neurons.py \
    --model "$MODEL_PATH" \
    --topic_dir "$TOPIC_DIR" \
    --answer_dir "$ANSWER_DIR" \
    --neuron_dir "$NEURON_DIR" \
    --personality_desc "$PERSONALITY_DESC" \
    --batch_size $BATCH_SIZE

echo "Neuron search completed successfully!"