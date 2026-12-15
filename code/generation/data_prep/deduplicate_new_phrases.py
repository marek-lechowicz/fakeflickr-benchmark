import json
import sys
import os

def deduplicate_jsonl(input_file, output_file, key='image_file'):
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    # Using a dictionary automatically keeps the latest entry
    latest_entries = {}
    mismatches = 0
    total_lines = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                img_file = entry.get(key)
                
                if img_file in latest_entries:
                    # Optional: check for changes in new_phrase
                    old_phrase = latest_entries[img_file].get('new_phrase')
                    new_phrase = entry.get('new_phrase')
                    if old_phrase != new_phrase:
                        mismatches += 1
                
                latest_entries[img_file] = entry
            except Exception as e:
                print(f"Skipping line {total_lines} due to error: {e}")

    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in latest_entries.values():
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"Processed {total_lines} lines.")
    print(f"Deduplicated to {len(latest_entries)} unique entries.")
    if mismatches > 0:
        print(f"Note: Detected {mismatches} cases where 'new_phrase' changed between duplicate entries.")
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    # If arguments are provided, use them; otherwise use defaults for the current task
    if len(sys.argv) > 2:
        input_f = sys.argv[1]
        output_f = sys.argv[2]
    else:
        input_f = 'inpaintings/log/phrases_modified_complement.jsonl'
        output_f = 'inpaintings/log/phrases_modified_complement_deduplicated.jsonl'
    
    deduplicate_jsonl(input_f, output_f)
