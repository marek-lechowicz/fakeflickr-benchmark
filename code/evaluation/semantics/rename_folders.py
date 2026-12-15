import os
import random

def rename_folders(target_dir):
    # Get all subdirectories in the target directory
    subdirs = [d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))]
    
    if not subdirs:
        print("No subdirectories found in", target_dir)
        return

    # Check if we have exactly 2 folders for "A/B" renaming
    # If there are more, we could extend this, but the request was "to A/B"
    if len(subdirs) != 2:
        print(f"Warning: Found {len(subdirs)} subdirectories, but 'A/B' renaming usually implies 2. Proceeding with mapping...")
        target_names = [chr(65 + i) for i in range(len(subdirs))] # A, B, C...
    else:
        target_names = ['A', 'B']

    # Shuffle subdirs for random assignment
    random.shuffle(subdirs)

    mapping = {}
    
    print("Renaming folders:")
    for original, target in zip(subdirs, target_names):
        original_path = os.path.join(target_dir, original)
        target_path = os.path.join(target_dir, target)
        
        # Check if target already exists (e.g. from a previous run)
        if os.path.exists(target_path):
            print(f"Error: Target {target} already exists. Skipping {original}.")
            continue
            
        os.rename(original_path, target_path)
        mapping[target] = original
        print(f"  {original} -> {target}")

    # Save mapping to mapping.txt
    mapping_file = os.path.join(target_dir, "mapping.txt")
    with open(mapping_file, "w") as f:
        for target, original in mapping.items():
            f.write(f"{target}: {original}\n")
    
    print(f"\nMapping saved to {mapping_file}")

if __name__ == "__main__":
    target_path = "/absolute/path/to/FakeFlickr/semantics"
    rename_folders(target_path)
