import json
import os
import sys

def deduplicate_log(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    # Dictionary to store the latest entry for each image_file
    latest_entries = {}
    # Dictionary to track if used_phrase has ever been different for an image_file
    phrase_mismatches = {}

    files = [f"{img_file.split('.')[0].split('_')[1]}.jpg" for img_file in os.listdir(input_path.replace("log/processed_log.jsonl", "masks"))]

    line_count = 0
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_count += 1
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON on line {line_count}: {e}")
                continue

            img_file = entry.get('image_file')
            used_phrase = entry.get('used_phrase')

            try:
                files.remove(img_file)
            except ValueError:
                if img_file not in latest_entries:
                    print(f"Warning: {img_file} not found in files list.")

            if img_file in latest_entries:
                # Check if the phrase is different from the PREVIOUS latest entry's phrase
                # Note: We track if ANY mismatch happened across the chain
                if phrase_mismatches.get(img_file) or latest_entries[img_file].get('used_phrase') != used_phrase:
                    phrase_mismatches[img_file] = True
                else:
                    phrase_mismatches[img_file] = False
                
                # Overwrite with the later entry (as requested: keep later entry)
                latest_entries[img_file] = entry
            else:
                latest_entries[img_file] = entry
                phrase_mismatches[img_file] = False

    # Apply flags to the final entries
    for img_file, mismatched in phrase_mismatches.items():
        if mismatched:
            latest_entries[img_file]['used_phrase_mismatch'] = True

    # Write to output
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in latest_entries.values():
            f.write(json.dumps(entry) + '\n')

    # print files that were not found
    for file in files:
        print(file)

    print(f"Processed {line_count} lines.")
    print(f"Deduplicated to {len(latest_entries)} entries.")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    # Default paths relative to the repo root
    default_input = "data/masks_entities_ensemble_complement/flux_1_dev/log/processed_log.jsonl"
    default_output = "data/masks_entities_ensemble_complement/flux_1_dev/log/processed_log_deduplicated.jsonl"
    
    input_file = sys.argv[1] if len(sys.argv) > 1 else default_input
    output_file = sys.argv[2] if len(sys.argv) > 2 else default_output
    
    # Ensure absolute paths if needed, or just run from root
    deduplicate_log(input_file, output_file)
