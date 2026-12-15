"""Rewrite the selected caption phrase into a plausible alternative.

Implements the caption-rewriting step of the "Inpainting pipeline" (main paper):
Gemma 3 12B maps e.g. "cards" to "dice". The sampling temperature is reported in
"Generation hyperparameters" (supplementary material).
"""

import json
import os
import pandas as pd
from tqdm import tqdm
import ollama
import argparse

# --- CONFIGURATION ---
INPUT_FILE = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement/flux_1_dev/log/processed_log_deduplicated.jsonl"  # Input file with image IDs and the grounded phrase
OUTPUT_DIR = "/absolute/path/to/FakeFlickr/inpaintings/log"
MODEL_NAME = "gemma3:12b"

SYSTEM_PROMPT = """
Act as a semantic image editor. Given a phrase, identify one visually distinct, salient object (original_entity) 
and propose a realistic replacement (new_entity). Generate a new phrase reflecting this change.
The replacement MUST be physically possible and logically consistent with the background to allow the image model to generate a plausible edited image.
Output ONLY JSON in this format:
{"original_entity": "...", "new_entity": "...", "modified_sentence": "..."}
"""

def get_processed_ids(output_file):
    """Return the IDs already processed (checkpointing) and drop incomplete entries."""
    if not os.path.exists(output_file):
        return set()
    processed = set()
    complete_records = []
    incomplete_count = 0
    
    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if "new_phrase" in data:
                    processed.add(data['image_file'])
                    complete_records.append(data)
                else:
                    # Incomplete entry
                    print(f"Dropping incomplete entry for ID {data.get('image_file')}")
                    incomplete_count += 1
            except json.JSONDecodeError:
                print(f"JSON decode error in {output_file}. Line ignored.")
                incomplete_count += 1
    
    # Rewrite the file keeping only complete records
    if incomplete_count > 0:
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in complete_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f"Dropped {incomplete_count} incomplete entries. Remaining: {len(complete_records)}")

    return processed

def process_batch(shard_id=0, num_shards=1):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, f"phrases_modified_complement_{shard_id}.jsonl")
    
    # 1. Load the data and sort it (for a deterministic shard split)
    df = pd.read_json(INPUT_FILE, lines=True)
    df = df.sort_values(by='image_file').reset_index(drop=True)
    
    # Split into shards
    sharded_df = df.iloc[shard_id::num_shards]
    
    processed_ids = get_processed_ids(output_file)
    
    # Keep only what is still outstanding in this shard
    to_process = sharded_df[~sharded_df['image_file'].isin(processed_ids)]
    print(f"[Shard {shard_id}/{num_shards}] assigned {len(sharded_df)} entries. Still to process: {len(to_process)} / {len(sharded_df)}")

    # 2. Processing loop
    with open(output_file, 'a', encoding='utf-8') as f:
        for _, row in tqdm(to_process.iterrows(), total=len(to_process), desc=f"Shard {shard_id}"):
            image_file = row['image_file']
            phrase = row['used_phrase']
            sentence = row['sentence']
            
            retries = 12
            while retries > 0:
                try:
                    options = {
                        'temperature': 2.5,
                        # 'prompt_suffix': "",
                        'prompt_suffix': f"\nRemember, you HAVE TO return a new_phrase that is DIFFERENT from \"{phrase}\".",
                    }
                    response = ollama.generate(
                        model=MODEL_NAME,
                        prompt=f"""Phrase: "{phrase}"
                        Sentence: "{sentence}"
                        Task: Propose a realistic edit of the phrase by replacing one visually distinct, salient object with another. 
                        The replacement MUST be physically possible and logically consistent within the sentence context.
                        The new phrase is intended to replace the object described in the original phrase in an image generation task.
                        Return ONLY JSON with fields: "new_phrase", "new_sentence".
                        """ + options['prompt_suffix'],
                        format='json',
                        options=options
                    )

                    if 'response' not in response:
                        raise ValueError("No 'response' field in the reply.")
                    
                    # Parse and validate
                    result = json.loads(response['response'])

                    if not all(key in result for key in ['new_phrase', 'new_sentence']):
                        raise ValueError("Incomplete data in the reply.")
                    
                    # check if new phrase is different from original
                    if result['new_phrase'] == phrase:
                        raise ValueError("The new phrase is identical to the original.")
                    
                    # check if new sentence differs from original only in the phrase part
                    expected_new_sentence = sentence.replace(phrase, result['new_phrase'])
                    is_generated_sentence_correct = True
                    if result['new_sentence'] != expected_new_sentence:
                        is_generated_sentence_correct = False
                    
                    # Add the ID and the original phrase to the result
                    ordered_result = {
                        'image_file': image_file, # keep the image id first
                        'image_path': row.get('image_path', ''),
                        'original_phrase': phrase,
                        'new_phrase': result['new_phrase'],
                        'original_sentence': sentence,
                        'new_sentence': expected_new_sentence,
                        'generated_new_sentence': result['new_sentence'],
                        'is_generated_sentence_correct': is_generated_sentence_correct,
                        'options': options
                    }
                    f.write(json.dumps(ordered_result, ensure_ascii=False) + '\n')
                    f.flush() # Force the write to disk
                    break # Success, leave the retry loop
                    
                except Exception as e:
                    print(f"Error for ID {image_file}: {e}. Retrying...")
                    retries -= 1
            
            if retries == 0:
                print(f"!!! Failed to process ID {image_file} after all retries.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard_id", type=int, default=0, help="ID of this process (e.g., 0-14)")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of processes (e.g., 15)")
    args = parser.parse_args()

    # Make sure Ollama is running and the model is loaded
    try:
        ollama.pull(MODEL_NAME)
        process_batch(shard_id=args.shard_id, num_shards=args.num_shards)
    except KeyboardInterrupt:
        print("\nInterrupted manually. Progress has been saved.")