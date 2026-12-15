"""Select the Flickr30k-Entities phrase to be repainted in each image.

First step of the "Inpainting pipeline" (main paper, Fig. 2): picks an entity that is
present in all three base images (real, FLUX.1-dev, SD 3.5 Large) so the same
manipulation can be applied across backgrounds.
"""

import os
import pandas as pd
from tqdm import tqdm
from flickr30k_entities_utils import get_sentence_data

# --- CONFIGURATION ---
BASE_DIR = "/absolute/path/to/FakeFlickr"
COMPLEMENT_DIR = os.path.join(BASE_DIR, "data/for_segmentation_complement/real")
SENTENCE_DATA_DIR = os.path.join(BASE_DIR, "data/flickr30k_entities/annotations/Sentences")

OUTPUT_MAIN = os.path.join(BASE_DIR, "inpaintings/phrase_selection_complement.csv")
OUTPUT_ALTS = os.path.join(BASE_DIR, "inpaintings/phrase_selection_alternatives_complement.csv")

EXCLUDED_TYPES = ["scene", "notvisual", "bodyparts"]

def process_phrases():
    if not os.path.exists(COMPLEMENT_DIR):
        print(f"Error: {COMPLEMENT_DIR} does not exist yet. Wait for the copy script to finish or at least start populating it.")
        return

    # Image IDs are the filenames in the complement directory
    image_files = [f for f in os.listdir(COMPLEMENT_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(image_files)} images in complement directory.")

    main_data = []
    alt_data = []

    for image_file in tqdm(image_files):
        img_id = image_file.replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
        sentence_file = img_id + ".txt"
        sentence_path = os.path.join(SENTENCE_DATA_DIR, sentence_file)

        if not os.path.exists(sentence_path):
            continue

        try:
            sentences = get_sentence_data(sentence_path)
            
            p_seen = set()
            chosen_main = False

            for sentence_info in sentences:
                sentence_text = sentence_info['sentence']
                for phrase_info in sentence_info['phrases']:
                    phrase_text = phrase_info['phrase']
                    phrase_id = phrase_info['phrase_id']
                    
                    phrase_types = phrase_info['phrase_type']
                    if all(pt.lower() in EXCLUDED_TYPES for pt in phrase_types):
                        continue

                    if phrase_text.lower() in p_seen:
                        continue
                    p_seen.add(phrase_text.lower())

                    row = {
                        "image_file": image_file,
                        "sentence": sentence_text,
                        "phrase": phrase_text,
                        "phrase_type": phrase_types[0] if phrase_types else "other",
                        "phrase_id": phrase_id
                    }

                    if not chosen_main:
                        main_data.append(row)
                        chosen_main = True
                    else:
                        alt_data.append(row)
                        
        except Exception as e:
            print(f"Error processing {img_id}: {e}")

    # Create DataFrames
    df_main = pd.DataFrame(main_data)
    df_alts = pd.DataFrame(alt_data)

    print(f"Main phrases count: {len(df_main)}")
    print(f"Alternative phrases count: {len(df_alts)}")

    # Save to CSV
    df_main.to_csv(OUTPUT_MAIN, index=False)
    df_alts.to_csv(OUTPUT_ALTS, index=False)
    print(f"Saved to {OUTPUT_MAIN} and {OUTPUT_ALTS}")

if __name__ == "__main__":
    process_phrases()
