#!/bin/bash

# Configuration
OUTPUT_DIR="./inpaintings/log"

# Iterate over all image sources (subdirectories in OUTPUT_DIR)
for img_source_dir in "$OUTPUT_DIR"/*; do
    if [ -d "$img_source_dir" ]; then
        img_source=$(basename "$img_source_dir")
        log_dir="$img_source_dir"
        
        echo "Merging logs for source: $img_source"
        
        # Remove results of any earlier merge
        rm -f "$log_dir"/processed_log.jsonl "$log_dir"/empty_masks_log.jsonl

        # Merge processed logs
        if ls "$log_dir"/processed_log_*.jsonl 1> /dev/null 2>&1; then
            cat "$log_dir"/processed_log_*.jsonl > "$log_dir"/processed_log.jsonl
            echo "  - Merged processed logs into processed_log.jsonl"
        else
            echo "  - No processed logs found for $img_source"
        fi
    fi
done

echo "Done!"
