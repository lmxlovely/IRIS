#!/bin/bash
set -e

# ===============================================================
# BFI Evaluation Script
# Evaluates personality induction on SPBench dataset
# using context-aware neuron editing method
# ===============================================================

export CUDA_VISIBLE_DEVICES=0

# ===============================================================
# Path Configuration
# ===============================================================

# LLM model path
MODEL_PATH="model_weights/llama3"

# SPBench dataset directory 
QUESTION_DIR="data/SPBench"

# Personality description file
PERSONALITY_DESC="data/description.json"

# Neuron dictionary directory (output from process_neurons.py)
NEURON_DICT_DIR="outputs/neuron_dicts"

# Output directory for evaluation results
OUTPUT_DIR="outputs/bfi_evaluation"

# ===============================================================
# Hyperparameters
# ===============================================================

# Gamma values (editing strength) - experiment with different values
GAMMA_VALUES=(1.2 1.4 1.5)

# Suppression threshold for negative neurons
SUPPRESSION_THRESH=0.1

# Temperature for softmax weighting
TEMP=0.002

# ===============================================================
# Run Evaluation
# ===============================================================

for gamma in "${GAMMA_VALUES[@]}"
do
  echo "================================================="
  echo "Running BFI Evaluation (SPBench)"
  echo "Gamma: $gamma | Suppression: $SUPPRESSION_THRESH | Temp: $TEMP"
  echo "Output Dir: $OUTPUT_DIR"
  echo "================================================="
  
  python src/evaluate_bfi.py \
      --model "$MODEL_PATH" \
      --question_dir "$QUESTION_DIR" \
      --output_dir "$OUTPUT_DIR" \
      --personality_desc "$PERSONALITY_DESC" \
      --neuron_dict_dir "$NEURON_DICT_DIR" \
      --gamma "$gamma" \
      --suppression_threshold "$SUPPRESSION_THRESH" \
      --temperature "$TEMP"
      
  echo "-------------------------------------------------"
  echo "Completed for Gamma = $gamma"
  echo "-------------------------------------------------"
done

echo "BFI evaluation completed successfully!"