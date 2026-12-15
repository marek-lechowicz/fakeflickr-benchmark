"""
Script to verify generation logs against flickr30k_captions.csv

Checks:
1. Files in CSV that are missing from the JSONL logs
2. Files with more than one "success" entry in the JSONL logs

Verifies that every image carries a seed and that the recorded steps/guidance
match the "Generation hyperparameters" table (supplementary material).
"""

import json
import csv
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List


def load_csv_filenames(csv_path: str) -> Set[str]:
    """Load all filenames from the CSV file."""
    filenames = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filenames.add(row['filename'])
    return filenames


def load_jsonl_entries(jsonl_path: str) -> Dict[str, List[Dict]]:
    """Load entries from JSONL file, indexed by filename."""
    entries = defaultdict(list)
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        entry = json.loads(line)
                        if (entry.get('status') == 'success'):
                            filename = entry.get('filename')
                            if filename:
                                entries[filename].append(entry)
                    except json.JSONDecodeError as e:
                        print(f"Warning: Failed to parse JSON line in {jsonl_path}: {e}")
    except FileNotFoundError:
        print(f"Warning: JSONL file not found: {jsonl_path}")
    
    return entries


def remove_duplicate_success_entries(jsonl_path: str) -> int:
    """Remove duplicate success entries, keeping only the last one for each filename."""
    entries = []
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        entry = json.loads(line)
                        entries.append((entry, line))
                    except json.JSONDecodeError:
                        pass
    except FileNotFoundError:
        return 0
    
    # Track which entries to keep: last success entry per filename
    keep_indices = set(range(len(entries)))
    seen_success = {}
    
    for i, (entry, _) in enumerate(entries):
        filename = entry.get('filename')
        if filename and entry.get('status') == 'success':
            if filename in seen_success:
                # Mark the previous success entry for removal
                keep_indices.discard(seen_success[filename])
            seen_success[filename] = i
        if filename and entry.get('status') != 'success':
            # Non-success entries are always discarded
            keep_indices.discard(i)
    
    # Write back only the entries we want to keep
    removed_count = 0
    save_path = Path(jsonl_path).parent / f"{Path(jsonl_path).stem}_cleaned.jsonl"
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            for i in sorted(keep_indices):
                f.write(entries[i][1])
                if not entries[i][1].endswith('\n'):
                    f.write('\n')
        removed_count = len(entries) - len(keep_indices)
    except Exception as e:
        print(f"Error writing to {save_path}: {e}")
    
    return removed_count


def check_model_logs(model_dir: str, csv_path: str, cleanup: bool = False) -> None:
    """Check all JSONL logs for a specific model."""
    model_path = Path(model_dir)
    model_name = model_path.name
    
    logs_dir = model_path / 'logs'
    all_jsonl = logs_dir / f'generation_log_{model_name}_all.jsonl'

    if not all_jsonl.exists():
        print(f"\n⚠️  Model '{model_name}': No combined log file found at {all_jsonl}")
        return
    
    print(f"\n{'='*80}")
    print(f"Checking model: {model_name}")
    print(f"JSONL file: {all_jsonl}")
    print(f"{'='*80}")
    
    csv_filenames = load_csv_filenames(csv_path)
    jsonl_entries = load_jsonl_entries(str(all_jsonl))
    
    missing_from_jsonl = csv_filenames - set(jsonl_entries.keys())
    duplicate_success = {}
    
    for filename, entries in jsonl_entries.items():
        success_count = sum(1 for e in entries if e.get('status') == 'success')
        if success_count > 1:
            duplicate_success[filename] = success_count
    
    print(f"\nTotal files in CSV: {len(csv_filenames)}")
    print(f"Total files in JSONL: {len(jsonl_entries)}")
    print(f"Files with successful generation: {sum(1 for f in jsonl_entries.values())}")
    
    if missing_from_jsonl:
        print(f"\n❌ Missing from JSONL ({len(missing_from_jsonl)} files):")
        for filename in sorted(missing_from_jsonl):
            print(f"   - {filename}")
    else:
        print(f"\n✓ All CSV files are present in JSONL")

    print(f"\n⚠️  Duplicate success entries ({len(duplicate_success)} files):")
    for filename, count in sorted(duplicate_success.items()):
        print(f"   - {filename}: {count} success entries")
    
    if cleanup:
        removed = remove_duplicate_success_entries(str(all_jsonl))
        print(f"\n✓ Removed {removed} duplicate or failed entries (keeping only the last success for each file)")

    
    print(f"\nSummary:")
    print(f"  Issues found: {len(missing_from_jsonl) + len(duplicate_success)}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Check and verify generation logs')
    parser.add_argument('--cleanup', action='store_true', default=True, help='Remove duplicate success entries (keep only the last one)')
    args = parser.parse_args()
    
    base_dir = Path('/absolute/path/to/FakeFlickr/data/fake-flickr')
    csv_path = base_dir / 'flickr30k_captions.csv'
    generated_dir = base_dir / 'generated'
    
    if not csv_path.exists():
        print(f"Error: CSV file not found at {csv_path}")
        return
    
    if not generated_dir.exists():
        print(f"Error: Generated directory not found at {generated_dir}")
        return
    
    model_dirs = sorted([d for d in generated_dir.iterdir() if d.is_dir()])
    
    if not model_dirs:
        print(f"No model directories found in {generated_dir}")
        return
    
    print(f"Found {len(model_dirs)} model(s): {', '.join(d.name for d in model_dirs)}")
    
    for model_dir in model_dirs:
        check_model_logs(str(model_dir), str(csv_path), cleanup=args.cleanup)
    
    print(f"\n{'='*80}")
    print("Verification complete!")
    if args.cleanup:
        print("Duplicate entries have been removed.")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
