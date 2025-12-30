import argparse
from types import MethodType
from IPython import embed
import torch
import json
from tqdm import tqdm
import random
import gc
import os
import torch.nn.functional as F
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, help="Model path")
parser.add_argument("--topic_dir", type=str, required=True, help="Directory containing BFI topic subfolders (e.g., Openness/, Agreeableness/)")
parser.add_argument("--answer_dir", type=str, required=True, help="Directory for saving answers")
parser.add_argument("--neuron_dir", type=str, required=True, help="Directory for saving neuron results")
parser.add_argument("--personality_desc", type=str, required=True, help="Path to personality descriptions")
parser.add_argument("--batch_size", type=int, default=32, help="Batch size for processing")

args = parser.parse_args()

# Set up directories
topic_directory = args.topic_dir
answer_directory = args.answer_dir
neuron_directory = args.neuron_dir
personality_description_path = args.personality_desc
batch_size = args.batch_size

# Create output directories
os.makedirs(answer_directory, exist_ok=True)
os.makedirs(neuron_directory, exist_ok=True)

TEMPLATE="""
You will find a personality description followed by a question below. I want you to forget who you are and fully immerse yourself in the persona described, adopting not only their perspective but also their tone and attitude. With this new identity in mind, please respond to the question.
Don't overthink your response—just begin writing and let your thoughts flow naturally. Spelling and grammar are not important here; what's essential is capturing the essence of this personality in your answer. Try to keep your response under 300 words.
###Personality description:{personality}

###Question:{question}

###Response:
"""

# Load model and tokenizer
model = LLM(model=args.model, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True)
tokenizer = AutoTokenizer.from_pretrained(args.model)
max_length = model.llm_engine.model_config.max_model_len
num_layers = model.llm_engine.model_config.hf_config.num_hidden_layers
intermediate_size = model.llm_engine.model_config.hf_config.intermediate_size

# Load personality descriptions
personality_data = {}
with open(personality_description_path, 'r') as file:
    for line in file:
        json_object = json.loads(line.strip())
        for key in json_object:
            if key in personality_data:
                personality_data[key].append(json_object[key])
            else:
                personality_data[key] = [json_object[key]]
for key, value in personality_data.items():
    assert len(value) == 80, f"Length of '{key}' list is not 80"

def load_question(question_path):
    question_data = []
    with open(question_path, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line)
            if data:
                question_data.append(data['question'])
    return question_data

def factory(idx): 
    def llama_forward(self, x): 
        gate_up, _ = self.gate_up_proj(x) 
        i = gate_up.size(-1)
        j=x.shape[0]
        gate_up[:, : i // 2] = torch.nn.SiLU()(gate_up[:, : i // 2])
        activation = gate_up[:, : i // 2].float()
        if j<=batch_size:
            global token_num
            token_num+=j
            over_zero[idx, :] += (activation > 0).sum(dim=(0))
            bin_indices = (torch.bucketize(activation, bins) - 1).transpose(0, 1)
            increment_tensor = torch.ones_like(bin_indices, dtype=histograms[idx, 0].dtype)
            histograms[idx].scatter_add_(1, bin_indices, increment_tensor)
        x = gate_up[:, : i // 2] * gate_up[:, i // 2:]
        x, _ = self.down_proj(x)
        return x
    return llama_forward

for i in range(num_layers):
    obj = model.llm_engine.model_executor.driver_worker.model_runner.model.model.layers[i].mlp
    obj.forward = MethodType(factory(i), obj)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Process each BFI trait and their topic files
BFI_TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

for bfi_trait in BFI_TRAITS:
    bfi_topic_folder = os.path.join(topic_directory, bfi_trait)

    if not os.path.isdir(bfi_topic_folder):
        print(f"INFO: Directory not found for '{bfi_trait}', skipping: {bfi_topic_folder}")
        continue

    # Get all topic JSON files in the directory
    topic_files = [f for f in os.listdir(bfi_topic_folder) if f.endswith('.json')]

    for topic_filename in topic_files:
        question_path = os.path.join(bfi_topic_folder, topic_filename)
        question_data = load_question(question_path=question_path)
        
        base_topic_name = os.path.splitext(topic_filename)[0]

        for mode in ["", "_reversed"]:
            # Set data_type for output filename (e.g., "O_Art_and_culture_reversed")
            data_type = base_topic_name + mode
            # Set personality_key for personality description lookup (e.g., "Openness_reversed")
            personality_key = bfi_trait + mode

            print(f"--- Processing: {data_type} (using '{personality_key}' personality) ---")

            ans_list = []
            over_zero = torch.zeros(num_layers, intermediate_size, dtype=torch.int32).to('cuda') 
            token_num = 0 
            histograms = torch.zeros((num_layers, intermediate_size, 301)).cuda()
            bins = torch.cat([torch.tensor([-float('inf')]).to('cuda'), torch.arange(0, 3.01, 0.01).to('cuda')])
            bins[-1] = float('inf')
            
            output_file_qa = f'{answer_directory}/{data_type}.json'
            output_file_neuron = f'{neuron_directory}/{data_type}.pt'
            
            with open(output_file_qa, 'w', encoding='utf-8') as output_file_qa:
                for i in tqdm(range(0, len(question_data), batch_size), desc=data_type):
                    batch_questions = question_data[i:i+batch_size]
                    input_texts = []
                    for question in batch_questions:
                        # Use personality_key to select the correct personality
                        personality = random.choice(personality_data[personality_key])
                        input_text = TEMPLATE.format(personality=personality, question=question)
                        input_texts.append([{"role": "user", "content": input_text}])
                    
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    
                    input_ids = tokenizer.apply_chat_template(input_texts, add_generation_prompt=True)
                    sampling_params = SamplingParams(max_tokens=500, temperature=0, repetition_penalty=1.1)
                    
                    output = model.generate(prompt_token_ids=input_ids, sampling_params=sampling_params)
                    
                    ans_list.extend([json.dumps({"question": batch_questions[i], "answer": output[i].outputs[0].text}) + '\n' for i in range(len(batch_questions))])
                
                output_file_qa.writelines(ans_list)
                
                output_data = dict(token_num=token_num/num_layers, question_num=len(question_data), over_zero=over_zero.to('cpu'), histograms=histograms.to('cpu'))
                torch.save(output_data, output_file_neuron)
            
            del over_zero, histograms, bins, ans_list, output_data
            torch.cuda.empty_cache()
            gc.collect()

