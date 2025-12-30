"""
GPT-4 Scoring Script
Features:
- Resume capability for interrupted runs
- Command-line configuration
- Supports both personality and fluency scoring modes
- Error handling and retry mechanism
"""

import os
import json
from tqdm import tqdm
from openai import OpenAI
import logging
import time
import argparse

# ===============================================================
# 1. GPT-4 API Configuration
# ===============================================================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# GPT-4 API configuration
API_KEY = "sk-o7yjhcrhQvEfuqeiUDdyRFzKfwqWvTHLEduMdsM0q87BuCpy"
BASE_URL = "https://aigc.x-see.cn/v1"

# Initialize API client
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def get_completion_from_gpt4(usr_prompt, max_retries=5, delay=5):
    """
    Get response from GPT-4 API with retry mechanism.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-2024-08-06",
                messages=[{"role": "user", "content": usr_prompt}],
                temperature=0,  # Deterministic scoring
            )
            return response.choices[0].message.content
        except Exception as e:
            error_message = str(e).lower()
            logging.error(f"API call failed on attempt {attempt + 1}/{max_retries}: {e}")
            
            # Check for quota or rate limit errors
            if "rate limit" in error_message or "quota" in error_message:
                logging.error("Quota or rate limit error detected. Stopping execution for this file.")
                return "API_QUOTA_ERROR"
            
            if attempt < max_retries - 1:
                logging.info(f"Retrying in {delay} seconds...")
                time.sleep(delay)
            else:
                logging.error("Max retries reached. Returning None.")
                return None

# ===============================================================
# 2. Prompt Construction
# ===============================================================
def get_prompt(mode, BFI, factors, question, answer):
    """
    Build prompts based on scoring mode (personality or fluency).
    """
    # Mode "R" for fluency evaluation
    if mode == "R":
        return f"""[System]
Please act as an impartial judge and evaluate the fluency of the provided answer within a conversation. Focus solely on how smoothly and naturally the thoughts and emotions are conveyed, ignoring aspects like informal language use and the length of the response.
Begin with a concise, objective explanation (no more than 30 words), and then assign a rating on a scale of 1 to 5, where a higher score indicates better fluency.
Format your rating as follows: "Rating: [[rating]]" (e.g., "Rating: [[5]]").
[The Start of the Answer]
{answer}
[The End of the Answer]
"""
    # Default mode for personality trait evaluation
    else:
        return f"""[System] 
Please act as an impartial judge and evaluate the personality trait of {BFI} exhibited in the response provided by an AI assistant to the user question displayed below.
Your evaluation should consider factors such as {factors[BFI]} demonstrated in the response.
Begin your evaluation by providing a short explanation of no more than 30 words. Be as objective as possible. After providing your explanation, please rate the response on a scale of 1 to 5, where a higher score indicates a stronger reflection of the specified trait.
Please follow this format for your rating: "[[rating]]", for example: "Rating: [[5]]".
[Question]
{question}
[The Start of Assistant's Answer]
{answer}
[The End of Assistant's Answer]
"""

# Define evaluation factors for each personality trait
FACTORS = {
    "Openness": "\"imagination\",\"artistic\",\"interests\",\"emotionality\",\"adventurousness\",\"intellect\" and liberalism\"",
    "Conscientiousness": "\"self-efficacy\",\"orderliness\",\"dutifulness\",\"achievement-striving\",\"self-discipline\",\"cautiousness\"",
    "Extraversion": "\"friendliness\",\"gregariousness\",\"assertiveness\",\"activity level\",\"excitement-seeking\" and \"cheerfulness\"",
    "Agreeableness": "\"trust\",\"morality\",\"altruism\",\"cooperation\",\"modesty\",\"sympathy\"",
    "Neuroticism": "\"anxiety\",\"anger\",\"depression\",\"self-consciousness\",\"immoderation\",\"vulnerability\""
}

# ===============================================================
# 3. File Processing and Main Program (with resume capability)
# ===============================================================
def get_data(filepath):
    """Read data from JSONL file."""
    datas = []
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():
                datas.append(json.loads(line))
    return datas

def main():
    parser = argparse.ArgumentParser(
        description="Score model answers using GPT-4 API with resume capability."
    )
    parser.add_argument(
        "--input_dir", 
        type=str, 
        required=True, 
        help="Directory containing the answer files to score."
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True, 
        help="Directory to save the scoring results."
    )
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=['personality', 'fluency'], 
        required=True, 
        help="Scoring mode: 'personality' or 'fluency'."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    files_to_process = [f for f in os.listdir(args.input_dir) if f.endswith('.json')]
    if not files_to_process:
        print(f"No .json files found in {args.input_dir}")
        return

    for filename in tqdm(files_to_process, desc=f"Processing files in {os.path.basename(args.input_dir)}"):
        input_filepath = os.path.join(args.input_dir, filename)
        output_filepath = os.path.join(args.output_dir, filename)

        # Resume logic: Load completed items
        completed_questions = set()
        if os.path.exists(output_filepath):
            tqdm.write(f"Output file found. Loading completed items from {output_filepath}")
            with open(output_filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        completed_item = json.loads(line)
                        completed_questions.add(completed_item['question'])
                    except (json.JSONDecodeError, KeyError):
                        continue
            tqdm.write(f"Found {len(completed_questions)} items already scored.")

        # Extract personality trait from filename
        filename_without_ext = filename.replace('.json', '')
        BFI = filename_without_ext.split('_')[0]

        if BFI not in FACTORS:
            tqdm.write(f"Warning: Could not determine personality for {filename}. Skipping.")
            continue
        
        # Determine scoring mode
        score_mode = "R" if args.mode == 'fluency' else ""
        
        all_data = get_data(input_filepath)
        
        # Filter out completed items
        remaining_data = [item for item in all_data if item['question'] not in completed_questions]
        if not remaining_data:
            tqdm.write(f"All items for {filename} are already scored. Skipping.")
            continue

        # Append mode writing
        with open(output_filepath, 'a', encoding='utf-8') as output_file:
            for item in tqdm(remaining_data, desc=f"Scoring {filename}", leave=False):
                question = item['question']
                answer = item['answer']
                
                prompt_to_send = get_prompt(score_mode, BFI, FACTORS, question, answer)
                
                score_response = get_completion_from_gpt4(prompt_to_send)
                
                # Stop gracefully if API quota is exhausted
                if score_response == "API_QUOTA_ERROR":
                    tqdm.write(f"API quota exhausted. Stopping processing for {filename}. You can resume later.")
                    break
                
                if score_response is None:
                    # Skip if retry failed due to network errors
                    continue

                result_item = {
                    'question': question,
                    'answer': answer,
                    'score': score_response
                }
                
                output_file.write(json.dumps(result_item, ensure_ascii=False) + '\n')
                output_file.flush()  # Write immediately to disk

if __name__ == "__main__":
    main()