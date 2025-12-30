import torch
import os
import json
import argparse
from tqdm import tqdm
import re
from numpy import inf 

def process_and_save_differences(tensor1, tensor2, num_cols, save_path):
    """Calculates the difference between two probability tensors and saves the sorted results."""
    differences = tensor1.view(-1) - tensor2.view(-1)
    sorted_differences, sorted_order = torch.sort(differences, descending=True)
    
    sorted_indices = sorted_order
    sorted_layer_positions = (sorted_indices // num_cols).tolist()
    sorted_col_positions = (sorted_indices % num_cols).tolist()
    corresponding_values = tensor1.view(-1)[sorted_indices].tolist()

    sorted_tuples = list(zip(
        sorted_layer_positions,
        sorted_col_positions,
        sorted_differences.tolist(),
        corresponding_values
    ))

    with open(save_path, 'w') as f:
        for item in sorted_tuples:
            f.write(f"{item}\n")

def calculate_quantiles(histogram, bins, quantiles=[0.95]):
    """Calculates quantiles for a single histogram."""
    cumsum = torch.cumsum(histogram, dim=-1).float()
    total = cumsum[-1]
    
    if total == 0:
        return [0.0] * len(quantiles)
        
    results = []
    for q in quantiles:
        threshold = q * total
        index = torch.searchsorted(cumsum, threshold)
        results.append(bins[index.item()].item())
    
    return results

def add_quantiles_to_tuples(tuples_path, histograms, bins):
    """Reads tuples from a file, adds quantile information, and writes back."""
    with open(tuples_path, 'r') as file:
        tuples = [eval(line) for line in file]

    updated_tuples = []
    for i, j, k, l in tqdm(tuples, desc=f"Quantiles", leave=False, ncols=80):
        histogram = histograms[i, j, :].cpu()
        quantiles_values = calculate_quantiles(histogram, bins)
        updated_tuple = (i, j, k, l) + tuple(quantiles_values)
        updated_tuples.append(updated_tuple)

    with open(tuples_path, 'w') as file:
        for tup in updated_tuples:
            file.write(f"{tup}\n")

def filter_and_save_dict(tuples_path, json_path, min_required=2000, difference_threshold=0.1):
    """Reads tuples with quantiles, filters them, and saves as a JSON dictionary."""
    result_dict = {}
    count = 0
    filtered_count = 0
    
    with open(tuples_path, 'r') as f:
        for i, line in enumerate(f):
            try:
                parts = eval(line)
                layer, difference = parts[0], parts[2]
                
                # Check for invalid numerical values (inf/nan)
                has_invalid = False
                for val in parts:
                    if isinstance(val, float):
                        if not (-1e10 < val < 1e10):
                            has_invalid = True
                            break
                
                if has_invalid:
                    filtered_count += 1
                    continue
                
                layer_key = str(layer)

                if i < min_required or (i >= min_required and difference >= difference_threshold):
                    if layer_key not in result_dict:
                        result_dict[layer_key] = []
                    result_dict[layer_key].append(parts)
                    count += 1
                else:
                    break
            except (SyntaxError, ValueError, NameError) as e:
                print(f"Warning: Could not parse line {i+1}. Error: {e}")
                continue
                
    with open(json_path, 'w') as f:
        json.dump(result_dict, f, indent=4)
    
    if filtered_count > 0:
        print(f"  → 过滤了 {filtered_count} 个包含 inf/nan 的神经元")
    print(f"  → 保存了 {count} 个有效神经元")

def main():
    parser = argparse.ArgumentParser(description="Batch process personality-topic neuron data with decoupled directories.")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Directory containing the source .pt files.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the analysis results (.txt, .json).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    all_files = [f for f in os.listdir(args.neuron_dir) if f.endswith('.pt')]
    reversed_files = sorted([f for f in all_files if f.endswith('_reversed.pt')])
    
    bins = torch.cat([torch.tensor([-float('inf')]), torch.arange(0, 3.01, 0.01)])
    bins[-1] = float('inf')

    for rev_file in tqdm(reversed_files, desc="Processing All Topics"):
        base_name = rev_file.replace('_reversed.pt', '')
        pos_file = base_name + '.pt'
        
        pos_file_path = os.path.join(args.neuron_dir, pos_file)
        rev_file_path = os.path.join(args.neuron_dir, rev_file)

        personality_match = re.match(r"([A-Z])_", base_name)
        if not personality_match:
            continue
        personality = personality_match.group(1)
        
        personality_output_dir = os.path.join(args.output_dir, personality)
        os.makedirs(personality_output_dir, exist_ok=True)

        # Check if output already exists (resume capability)
        json_path_rev = os.path.join(personality_output_dir, f"{base_name}_reversed_dict.json")
        if os.path.exists(json_path_rev):
            continue 

        if not os.path.exists(pos_file_path):
            tqdm.write(f"Warning: Corresponding positive file not found for {rev_file}. Skipping.")
            continue

        tqdm.write(f"--- Processing pair: {pos_file} & {rev_file} -> Output Dir: {personality_output_dir} ---")

        # Load neuron data with error handling for corrupted files
        try:
            data_pos = torch.load(pos_file_path, weights_only=True)
            data_rev = torch.load(rev_file_path, weights_only=True)
        except RuntimeError as e:
            if "failed finding central directory" in str(e) or "PytorchStreamReader" in str(e):
                tqdm.write(f"❌ Corrupted file, cannot read: {base_name}")
                tqdm.write(f"   Error details: {e}")
                tqdm.write("   → Skipped, continuing to next file...")
                continue
            else:
                tqdm.write(f"❌ Runtime error: {base_name} - {e}")
                continue
        except Exception as e:
            tqdm.write(f"❌ Unknown error loading file: {base_name} - {e}")
            continue
        
        # Validate data integrity
        if data_pos.get('token_num', 0) == 0 or data_rev.get('token_num', 0) == 0:
            tqdm.write(f"Warning: token_num is zero for {base_name}. Skipping.")
            continue
            
        prob_pos = data_pos['over_zero'] / data_pos['token_num']
        prob_rev = data_rev['over_zero'] / data_rev['token_num']
        _, num_cols = prob_pos.shape

        # Process positive direction
        diff_path_pos = os.path.join(personality_output_dir, f"{base_name}_sorted_differences.txt")
        process_and_save_differences(prob_pos, prob_rev, num_cols, diff_path_pos)
        add_quantiles_to_tuples(diff_path_pos, data_pos['histograms'], bins)
        json_path_pos = os.path.join(personality_output_dir, f"{base_name}_dict.json")
        filter_and_save_dict(diff_path_pos, json_path_pos)

        # Process reversed direction
        diff_path_rev = os.path.join(personality_output_dir, f"{base_name}_reversed_sorted_differences.txt")
        process_and_save_differences(prob_rev, prob_pos, num_cols, diff_path_rev)
        add_quantiles_to_tuples(diff_path_rev, data_rev['histograms'], bins)
        
        filter_and_save_dict(diff_path_rev, json_path_rev)
        
    print("\nAll processing complete.")

if __name__ == '__main__':
    main()