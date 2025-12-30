#!/bin/bash
set -euo pipefail

# ===============================================================
# Neuron Processing Script
# Processes neuron activation data and generates topic-specific
# neuron dictionaries for personality editing
# ===============================================================

# Neuron data directory (output from search_neurons.py)
NEURON_DIR="outputs/neuron_search/activations"

# Output directory for topic-specific neuron dictionaries
OUTPUT_DIR="outputs/neuron_dicts"

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Run the processing script
python src/process_neurons.py \
    --neuron_dir "$NEURON_DIR" \
    --output_dir "$OUTPUT_DIR"

echo "Neuron processing completed successfully!"
