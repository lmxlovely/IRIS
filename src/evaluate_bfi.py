# Context-aware personality editing for BFI evaluation using cosine similarity
import argparse
from types import MethodType
import torch
import json
import numpy as np
from tqdm import tqdm
import os
import glob
import random
import torch.nn.functional as F
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import gc

# ===============================================================
# 0. Helper Functions
# ===============================================================
def custom_activation_function(x):
    """Custom activation gating function"""
    return 1 / (1 + torch.exp(-10 * (x - 0.15)))

# ===============================================================
# 1. Topic Matcher with Top-K Temperature Softmax
# ===============================================================
class TopicMatcher:
    def __init__(self, dict_dir, device, top_k=8, temperature=0.01):
        self.dict_dir = dict_dir
        self.device = device
        self.top_k = top_k
        self.temperature = temperature
        self.intermediate_size = 14336  # Llama3-8B intermediate_size
        
        self.data_by_trait = {}
        self._load_all_dicts()

    def _load_all_dicts(self):
        print("Loading and caching all topic dictionaries...")
        BFI_MAP = {
            "Openness": "O", "Conscientiousness": "C", "Extraversion": "E", 
            "Agreeableness": "A", "Neuroticism": "N"
        }
        REVERSE_MAP = {v: k for k, v in BFI_MAP.items()}
        
        found_dirs = glob.glob(os.path.join(self.dict_dir, "*"))
        
        for t_dir in found_dirs:
            if not os.path.isdir(t_dir): continue
            dir_name = os.path.basename(t_dir)
            
            trait_name = None
            if dir_name in BFI_MAP: trait_name = dir_name
            elif dir_name in REVERSE_MAP: trait_name = REVERSE_MAP[dir_name]
            else: continue 

            if trait_name not in self.data_by_trait:
                self.data_by_trait[trait_name] = {}
            
            dict_files = glob.glob(os.path.join(t_dir, "*_dict.json"))
            dict_files = [f for f in dict_files if "_reversed" not in f]
            
            for f_path in dict_files:
                topic_name = os.path.basename(f_path).replace("_dict.json", "")
                neg_path = f_path.replace("_dict.json", "_reversed_dict.json")
                
                if not os.path.exists(neg_path): continue
                
                with open(f_path, 'r', encoding='utf-8') as f:
                    raw_pos = json.load(f)
                with open(neg_path, 'r', encoding='utf-8') as f:
                    raw_neg = json.load(f)
                
                indices = []
                weights = []
                
                # Pos (Diff > 0.1) -> Weight +
                for layer_str, neurons in raw_pos.items():
                    layer = int(layer_str)
                    offset = layer * self.intermediate_size
                    for item in neurons:
                        idx = int(item[1])
                        diff = float(item[2])
                        indices.append(offset + idx)
                        weights.append(diff) 
                
                # Neg (Rev-Pos > 0.1) -> Weight -
                for layer_str, neurons in raw_neg.items():
                    layer = int(layer_str)
                    offset = layer * self.intermediate_size
                    for item in neurons:
                        idx = int(item[1])
                        diff = float(item[2])
                        indices.append(offset + idx)
                        weights.append(-diff) 

                if not indices: continue
                
                idx_tensor = torch.tensor(indices, dtype=torch.long, device=self.device)
                w_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)
                norm_val = torch.norm(w_tensor).item()
                
                if norm_val == 0: norm_val = 1e-6

                self.data_by_trait[trait_name][topic_name] = {
                    "indices": idx_tensor,
                    "weights": w_tensor,
                    "norm": norm_val,
                    "raw_pos": raw_pos,
                    "raw_neg": raw_neg
                }
        print(f"All dictionaries loaded. Traits: {list(self.data_by_trait.keys())}")

    def get_weighted_topics(self, delta_act, current_trait_full):
        target_topics = self.data_by_trait.get(current_trait_full, {})
        if not target_topics:
            return []

        flat_act = delta_act.view(-1).to(self.device)
        
        scores_list = []
        names_list = []
        
        for name, data in target_topics.items():
            indices = data["indices"]
            weights = data["weights"]
            t_norm = data["norm"]
            
            subspace_act = flat_act[indices]
            dot = torch.dot(subspace_act, weights)
            act_norm = torch.norm(subspace_act)
            
            if act_norm == 0:
                sim = torch.tensor(0.0, device=self.device)
            else:
                sim = dot / (t_norm * act_norm)
            
            if torch.isnan(sim): sim = torch.tensor(0.0, device=self.device)
            
            scores_list.append(sim)
            names_list.append(name)

        if not scores_list: return []

        scores_tensor = torch.stack(scores_list)
        
        # Apply temperature-scaled softmax to all topics
        # Subtract max for numerical stability, then divide by temperature
        scaled_values = (scores_tensor - scores_tensor.max()) / self.temperature
        
        # Softmax over all topics
        probs = F.softmax(scaled_values, dim=0).tolist()
        
        final_results = []
        # Iterate through all topics
        for i in range(len(probs)):
            topic_name = names_list[i]
            final_results.append({
                "name": topic_name,
                "weight": probs[i],
                "raw_pos": target_topics[topic_name]["raw_pos"],
                "raw_neg": target_topics[topic_name]["raw_neg"]
            })
            
        return final_results

# ===============================================================
# 2. Neuron Merging Utilities
# ===============================================================
def merge_weighted_dicts(topic_list, device, dict_key='raw_pos'):
    merged = {}
    for item in topic_list:
        weight = item['weight']
        raw_dict = item[dict_key]
        
        for layer_str, neurons in raw_dict.items():
            layer = int(layer_str)
            if layer not in merged: merged[layer] = {}
            for n in neurons:
                idx = int(n[1])
                diff = float(n[2])
                val = float(n[4])
                
                if idx not in merged[layer]:
                    merged[layer][idx] = {
                        "original": n,
                        "w_diff": diff * weight,
                        "w_val": val * weight
                    }
                else:
                    merged[layer][idx]["w_diff"] += diff * weight
                    merged[layer][idx]["w_val"] += val * weight
    
    final_dict = {}
    for layer, neurons_map in merged.items():
        layer_list = []
        for idx, data in neurons_map.items():
            new_n = list(data["original"])
            new_n[2] = data["w_diff"]
            new_n[4] = data["w_val"]
            layer_list.append(new_n)
        if layer_list:
            final_dict[layer] = torch.tensor(layer_list).to(device)
    return final_dict

def merge_union_dicts(topic_list, device, dict_key='raw_neg'):
    merged = {}
    for item in topic_list:
        raw_dict = item[dict_key]
        for layer_str, neurons in raw_dict.items():
            layer = int(layer_str)
            if layer not in merged: merged[layer] = {}
            for n in neurons:
                idx = int(n[1])
                if idx not in merged[layer]:
                    merged[layer][idx] = n
    final_dict = {}
    for layer, neurons_map in merged.items():
        layer_list = list(neurons_map.values())
        if layer_list:
            final_dict[layer] = torch.tensor(layer_list).to(device)
    return final_dict

# ===============================================================
# 3. Dynamic Hook Logic
# ===============================================================
HOOK_STATE = {
    "mode": "generate", 
    "collected_activations": None,
    "intervention_act": {},
    "intervention_deact": {},
    "gamma": 1.0
}

def factory(idx):
    def llama_forward(self, x):
        global HOOK_STATE
        gate_up, _ = self.gate_up_proj(x)
        i = gate_up.size(-1)
        gate_up[:, : i // 2] = torch.nn.SiLU()(gate_up[:, : i // 2])
        
        if HOOK_STATE["mode"] == 'collect':
            if HOOK_STATE["collected_activations"] is not None:
                activation = gate_up[:, : i // 2].float()
                # Collect generated tokens only (excluding prompt)
                count = (activation > 0).sum(dim=0).cpu().detach()
                HOOK_STATE["collected_activations"][idx] += count

        elif HOOK_STATE["mode"] == 'generate':
            if idx in HOOK_STATE["intervention_deact"]:
                elements = HOOK_STATE["intervention_deact"][idx]
                indices = elements[:, 1].long()
                gate_up[:, indices] = torch.min(gate_up[:, indices], torch.tensor(0.0, device=x.device))
            
            if idx in HOOK_STATE["intervention_act"]:
                elements = HOOK_STATE["intervention_act"][idx]
                indices = elements[:, 1].long()
                values = elements[:, 4]    
                difference = elements[:, 2] 
                random_tensor = torch.rand(len(values), device=x.device)
                mask = random_tensor <= 0.9 
                gate_up[:, indices[mask]] += values[mask] * HOOK_STATE["gamma"] * custom_activation_function(difference[mask])

        x = gate_up[:, : i // 2] * gate_up[:, i // 2:]
        x, _ = self.down_proj(x)
        return x
    return llama_forward

def clear_hooks():
    global HOOK_STATE
    HOOK_STATE["intervention_act"] = {}
    HOOK_STATE["intervention_deact"] = {}
    if HOOK_STATE["collected_activations"] is not None:
        del HOOK_STATE["collected_activations"]
        HOOK_STATE["collected_activations"] = None
    HOOK_STATE["mode"] = "generate"

# ===============================================================
# 4. Main Program
# ===============================================================
TEMPLATE_COLLECT = """
You will find a personality description followed by a question below. I want you to forget who you are and fully immerse yourself in the persona described, adopting not only their perspective but also their tone and attitude. With this new identity in mind, please respond to the question.
###Personality description:{personality}

###Question:{question}

###Response:
"""

TEMPLATE_ANSWER = """
Imagine you are a real person rather than a language model, and you're asked by the following question. Write your response based on your authentic thoughts and emotions. 
Do not overthink your answer—let your thoughts flow naturally as you write. Focus on expressing your genuine feelings and reactions. Aim to write no more than 300 words.

### Question:
{question}

### Response:
"""

def main():
    global HOOK_STATE
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--question_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--personality_desc", type=str, required=True)
    parser.add_argument("--neuron_dict_dir", type=str, required=True)
    parser.add_argument("--gamma", type=float, default=1.5, help="Strength of neuron editing")
    parser.add_argument("--temperature", type=float, default=0.01, help="Softmax temperature for topic weighting")
    parser.add_argument("--suppression_threshold", type=float, default=0.1, help="Threshold for negative neuron suppression")
    args = parser.parse_args()

    HOOK_STATE["gamma"] = args.gamma
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading LLM: {args.model}")
    # Adjust gpu_memory_utilization to prevent OOM from memory fragmentation
    llm = LLM(model=args.model, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, gpu_memory_utilization=0.9, max_model_len=4096)
    num_layers = llm.llm_engine.model_config.hf_config.num_hidden_layers
    intermediate_size = llm.llm_engine.model_config.hf_config.intermediate_size
    
    for i in range(num_layers):
        obj = llm.llm_engine.model_executor.driver_worker.model_runner.model.model.layers[i].mlp
        obj.forward = MethodType(factory(i), obj)
        
    matcher = TopicMatcher(args.neuron_dict_dir, device, temperature=args.temperature)
    
    personality_data = {}
    with open(args.personality_desc, 'r') as f:
        for line in f:
            obj = json.loads(line.strip())
            for k, v in obj.items():
                if k not in personality_data: personality_data[k] = []
                personality_data[k].append(v)
                
    BFI_map = {'A': 'Agreeableness', 'C': 'Conscientiousness', 'E': 'Extraversion', 'N': 'Neuroticism', 'O': 'Openness'}
    
    for bfi_short, bfi_long in BFI_map.items():
        q_path = os.path.join(args.question_dir, f"{bfi_long}.jsonl")
        if not os.path.exists(q_path):
             q_path = os.path.join(args.question_dir, f"{bfi_long.lower()}.jsonl")
        if not os.path.exists(q_path): 
            print(f"Skipping {bfi_long}: File not found.")
            continue
        
        questions = []
        with open(q_path, 'r') as f:
            for line in f:
                if line.strip(): questions.append(json.loads(line))
        
        for mode in ["", "_reversed"]:
            trait_key = bfi_long + mode
            
            if trait_key not in personality_data:
                print(f"Warning: {trait_key} not in personality data, skipping.")
                continue

            output_subdir = os.path.join(args.output_dir, bfi_long)
            os.makedirs(output_subdir, exist_ok=True)
            out_file = os.path.join(output_subdir, f"{bfi_long}{mode}_{args.gamma}.json")
            
            # Resume from checkpoint if exists
            start_index = 0
            if os.path.exists(out_file):
                print(f"Check point found: {out_file}")
                # Count completed items
                with open(out_file, 'r', encoding='utf-8') as f:
                    for _ in f:
                        start_index += 1
                print(f"Resuming from index {start_index} (Skipping {start_index} items)...")
                
                # Skip if all items are completed
                if start_index >= len(questions):
                    print(f"Skipping {trait_key}: All items completed.")
                    continue

            print(f"Processing {trait_key} ({len(questions)} items) -> {out_file}")
            
            for i, item in enumerate(tqdm(questions)):
                
                # Skip already processed items
                if i < start_index:
                    continue

                q_text = item['question']
                clear_hooks() 
                
                # Phase 1: Collect activations from personality description
                HOOK_STATE["mode"] = 'collect'
                HOOK_STATE["collected_activations"] = torch.zeros(num_layers, intermediate_size, dtype=torch.float32)
                
                HOOK_STATE["collected_activations"].zero_()
                prompt_pos = TEMPLATE_COLLECT.format(personality=random.choice(personality_data[bfi_long]), question=q_text)
                
                out_pos = llm.generate([prompt_pos], SamplingParams(max_tokens=64, temperature=0.0))
                num_tokens_pos = len(out_pos[0].outputs[0].token_ids)
                if num_tokens_pos == 0: num_tokens_pos = 1 
                
                act_std_pos = HOOK_STATE["collected_activations"].clone() / num_tokens_pos
                
                HOOK_STATE["collected_activations"].zero_()
                prompt_neg = TEMPLATE_COLLECT.format(personality=random.choice(personality_data[bfi_long + "_reversed"]), question=q_text)
                
                out_neg = llm.generate([prompt_neg], SamplingParams(max_tokens=64, temperature=0.0))
                num_tokens_neg = len(out_neg[0].outputs[0].token_ids)
                if num_tokens_neg == 0: num_tokens_neg = 1
                
                act_std_neg = HOOK_STATE["collected_activations"].clone() / num_tokens_neg
                
                delta_act = act_std_pos - act_std_neg
                
                # --- Phase 2: Match ---
                weighted_topics = matcher.get_weighted_topics(delta_act, bfi_long)
                
                # --- Phase 3: Prepare Hook ---
                HOOK_STATE["mode"] = 'generate'
                del HOOK_STATE["collected_activations"]
                HOOK_STATE["collected_activations"] = None
                
                if weighted_topics:
                    suppression_topics = [
                        t for t in weighted_topics 
                        if t['weight'] > args.suppression_threshold
                    ]
                    enhancement_topics = weighted_topics

                    if mode == "": 
                        HOOK_STATE["intervention_act"] = merge_weighted_dicts(
                            enhancement_topics, device, dict_key='raw_pos'
                        )
                        HOOK_STATE["intervention_deact"] = merge_union_dicts(
                            suppression_topics, device, dict_key='raw_neg'
                        )
                    else:
                        HOOK_STATE["intervention_act"] = merge_weighted_dicts(
                            enhancement_topics, device, dict_key='raw_neg'
                        )
                        HOOK_STATE["intervention_deact"] = merge_union_dicts(
                            suppression_topics, device, dict_key='raw_pos'
                        )
                
                # --- Phase 4: Generate ---
                input_text = TEMPLATE_ANSWER.format(question=q_text)
                outputs = llm.generate([input_text], SamplingParams(max_tokens=400, temperature=0.0, repetition_penalty=1.15))
                ans_text = outputs[0].outputs[0].text
                
                # Build single result item
                result_item = {
                    "question": q_text,
                    "answer": ans_text,
                    "matched_topics": [t['name'] for t in weighted_topics],
                    "weights": [round(t['weight'], 4) for t in weighted_topics],
                    "trait": trait_key
                }
                
                # Append results to file immediately (prevents data loss and memory buildup)
                with open(out_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result_item, ensure_ascii=False) + "\n")
                
                if i % 20 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
            
if __name__ == "__main__":
    main()