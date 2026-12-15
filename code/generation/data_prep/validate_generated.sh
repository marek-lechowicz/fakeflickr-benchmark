#!/bin/bash


SOURCE_BASE="/absolute/path/to/FakeFlickr/data/fake-flickr/generated"

# Check PNG magic bytes - very fast validation
is_valid_png() {
    [ "$(head -c 8 "$1" | od -An -tx1 | tr -d ' ')" = "89504e470d0a1a0a" ] && return 0 || return 1
}

echo "Starting validation of generated PNG files..."

for model_dir in "$SOURCE_BASE"/*; do

    VALID_COUNT=0
    CORRUPTED_COUNT=0

    model_name=$(basename "$model_dir")
    echo "################## Summary for $model_name ##################"
    
    # skip if model dir is in flux_1_dev, sd_3_5_large, z_image_turbo
    if [[ "$model_name" == *"flux_1_dev"* || "$model_name" == *"sd_3_5_large"* || "$model_name" == *"z_image_turbo"* ]]; then
        continue
    fi


    if [ -d "$model_dir/img" ]; then
        # Validate before rsync
        for file in "$model_dir/img"/*.png; do
            [ -f "$file" ] || continue
            if is_valid_png "$file"; then
                ((VALID_COUNT++))
            else
                echo "⚠ Corrupted: $file"
                ((CORRUPTED_COUNT++))
            fi
        done
        echo "Processed images from $model_dir/img"
    else
        echo "No img directory in $model_dir"
    fi

    echo "✓ Valid images copied: $VALID_COUNT"
    echo "✗ Corrupted images skipped: $CORRUPTED_COUNT"
    echo "All counted images: $((VALID_COUNT + CORRUPTED_COUNT)) (Expected 31783)"
    echo "#############################################################"
done



echo "Done!"