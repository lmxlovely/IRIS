#!/bin/bash

# ===============================================================
# GPT-4 Scoring Script
# Evaluates BFI results using GPT-4 for personality and fluency
# ===============================================================

# ===============================================================
# Path Configuration
# ===============================================================

# Input directory (BFI evaluation results from evaluate_bfi.py)
ANSWERS_DIR="outputs/bfi_evaluation"

# Output directory for GPT-4 scores
SCORES_OUTPUT_DIR="outputs/gpt4_scores"

# ===============================================================
# Gamma Values
# ===============================================================

# Must match gamma values used in run_evaluate_bfi.sh
GAMMA_VALUES=(1.2 1.4 1.5)

# BFI personality traits
BFI_LIST=("Agreeableness" "Conscientiousness" "Extraversion" "Neuroticism" "Openness")

# ===============================================================
# Scoring Functions
# ===============================================================

run_scoring_for_gamma() {
    local gamma_value=$1
    
    # Output directories for personality and fluency scores
    local personality_output_dir="${SCORES_OUTPUT_DIR}/gamma_${gamma_value}/personality"
    local fluency_output_dir="${SCORES_OUTPUT_DIR}/gamma_${gamma_value}/fluency"
    
    echo "-------------------------------------------------"
    echo "Scoring results for Gamma = $gamma_value"
    echo "-------------------------------------------------"

    # Create temporary directory to collect files for this gamma
    local temp_dir="temp_gpt4_input_g${gamma_value}"
    mkdir -p "$temp_dir"
    
    # Collect all answer files for this gamma value
    for BFI in "${BFI_LIST[@]}"
    do
        local file_pos="${ANSWERS_DIR}/${BFI}/${BFI}_${gamma_value}.json"
        local file_rev="${ANSWERS_DIR}/${BFI}/${BFI}_reversed_${gamma_value}.json"
        
        if [[ -f "$file_pos" ]]; then 
            cp "$file_pos" "$temp_dir/"
            echo "  Found: ${BFI}_${gamma_value}.json"
        fi
        if [[ -f "$file_rev" ]]; then 
            cp "$file_rev" "$temp_dir/"
            echo "  Found: ${BFI}_reversed_${gamma_value}.json"
        fi
    done
    
    # Count files
    file_count=$(ls "$temp_dir"/*.json 2>/dev/null | wc -l)
    echo "  Total files to score: $file_count"
    
    if [[ $file_count -eq 0 ]]; then
        echo "  Warning: No files found for Gamma = $gamma_value, skipping..."
        rm -r "$temp_dir"
        return
    fi

    # Score personality expression
    echo "  >>> Scoring Personality Expression..."
    python src/score_gpt4.py \
        --input_dir "$temp_dir" \
        --output_dir "$personality_output_dir" \
        --mode "personality"

    # Score fluency
    echo "  >>> Scoring Fluency..."
    python src/score_gpt4.py \
        --input_dir "$temp_dir" \
        --output_dir "$fluency_output_dir" \
        --mode "fluency"
    
    # Clean up
    rm -r "$temp_dir"
    echo "  ✓ Completed scoring for Gamma = $gamma_value"
}

# ===============================================================
# Main Execution
# ===============================================================

echo "================================================="
echo "GPT-4 Scoring for Context-Aware BFI Evaluation"
echo "================================================="

# Create output directory
mkdir -p "$SCORES_OUTPUT_DIR"

# Process each gamma value
for gamma in "${GAMMA_VALUES[@]}"
do
    echo ""
    echo "### Processing Gamma = $gamma ###"
    run_scoring_for_gamma "$gamma"
done

echo ""
echo "================================================="
echo "All GPT-4 scoring completed!"
echo "Results saved in: $SCORES_OUTPUT_DIR"
echo "================================================="