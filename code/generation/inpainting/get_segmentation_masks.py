"""Grounded segmentation of the selected entity (single-model variant).

Second step of the "Inpainting pipeline" (main paper, Fig. 2): turns the selected
Flickr30k-Entities phrase into a mask that follows the object's extent.
"""

import json
import os
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm
import numpy as np
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import pandas as pd


PHRASE_FILE = Path("/absolute/path/to/FakeFlickr/inpaintings/phrase_selection.csv")
ALTERNATIVE_PHRASE_FILE = Path("/absolute/path/to/FakeFlickr/inpaintings/phrase_selection_alternatives.csv")
OUTPUT_DIR = Path("/absolute/path/to/FakeFlickr/data/masks_entities")
IMAGES_DIR = Path("/absolute/path/to/FakeFlickr/data/for_segmentation")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEBUG = False
if DEBUG:
    print("!!!!!!!!!!!! Debug mode is ON. !!!!!!!!!!!!")
    print(f"Using phrase file: {PHRASE_FILE}")
    print(f"Using alternative phrase file: {ALTERNATIVE_PHRASE_FILE}")

def load_bbox_model():
    model_id = "IDEA-Research/grounding-dino-base"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)
    return processor, model

BBOX_PROCESSOR, BBOX_MODEL = load_bbox_model()

def get_bounding_box(image, text_prompt):
    """Return the best bounding box [xmin, ymin, xmax, ymax] for the given text."""
    inputs = BBOX_PROCESSOR(images=image, text=text_prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = BBOX_MODEL(**inputs)

    results = BBOX_PROCESSOR.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        text_threshold=0.25,
        target_sizes=[image.size[::-1]] # (height, width)
    )
    
    # If any boxes were found, return the one with the highest score
    if len(results[0]["boxes"]) > 0:
        best_idx = results[0]["scores"].argmax()
        best_box = results[0]["boxes"][best_idx].cpu().numpy().tolist()
        return best_box, results[0]["scores"][best_idx].item()  # [xmin, ymin, xmax, ymax]
    return None, None

def normalize_box_for_sam(box, image_width, image_height):
    """Convert a box [xmin, ymin, xmax, ymax] to SAM format [center_x, center_y, width, height], normalised to [0, 1]."""
    xmin, ymin, xmax, ymax = box
    center_x = (xmin + xmax) / 2 / image_width
    center_y = (ymin + ymax) / 2 / image_height
    box_width = (xmax - xmin) / image_width
    box_height = (ymax - ymin) / image_height
    return [center_x, center_y, box_width, box_height]

def find_missing_records(phrase_file, processed_log_file):
    processed_ids = set()
    if os.path.exists(processed_log_file):
        with open(processed_log_file, 'r') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    processed_ids.add(record.get('image_file'))
    
    missing_records = []
    if ".jsonl" == phrase_file.suffix:
        with open(phrase_file, 'r') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    image_file = record.get('image_file')
                    if image_file not in processed_ids:
                        missing_records.append(record)
    elif ".csv" == phrase_file.suffix:
        df = pd.read_csv(phrase_file)
        for _, row in df.iterrows():
            image_file = row.get('image_file')
            if image_file not in processed_ids:
                missing_records.append(row.to_dict())
    else:
        raise ValueError("Unsupported captions file format. Use .jsonl or .csv")
    
    return missing_records

def get_img_path(record, img_source):
    image_file = record['image_file'].split('.')[0]
    image_files = list((IMAGES_DIR / img_source).glob(f"{image_file}.*"))
    if not image_files:
        raise FileNotFoundError(f"Image file for ID {image_file} not found in source {img_source}.")
    elif len(image_files) > 1:
        print(f"Warning: Multiple images found for {image_file} (source: {img_source}), using the first one.")
    return image_files[0]

def get_mask_with_grounding(processor, image, prompt):
    # Reset state
    inference_state = processor.set_image(image)
    output = {"masks": [], "boxes": [], "scores": [], "grounding_bbox": None, "grounding_box_score": None}
    bbox, bbox_score = get_bounding_box(image, prompt)
    if bbox is not None:
        center_x, center_y, box_width, box_height = normalize_box_for_sam(
            bbox, image.width, image.height
        )

        processor.add_geometric_prompt(
            box=[center_x, center_y, box_width, box_height],
            label=True,
            state=inference_state
        )

        if DEBUG:
            # Visualise the box on the image for debugging
            draw = ImageDraw.Draw(image)
            draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline="red", width=3)
            # Add text showing the searched entity
            draw.text((10, 10), f"Searching for: {prompt}", fill="red")
            image.show()
        
        output = processor.set_text_prompt(state=inference_state, prompt=prompt)
        output["grounding_bbox"] = bbox
        output["grounding_box_score"] = bbox_score
    return output


def get_mask_without_grounding(processor, image, prompt):
    inference_state = processor.set_image(image)
    output = processor.set_text_prompt(state=inference_state, prompt=prompt)
    output["grounding_bbox"] = None
    output["grounding_box_score"] = None
    return output


def get_segmentation_masks(to_log, processor, image, record, alternative_phrases_df):
    candidates = alternative_phrases_df[
        alternative_phrases_df['image_file'] == record['image_file']
    ].to_dict(orient='records')
    candidates.insert(0, record)  # Ensure original phrase is first
    failed_phrases = []
    for candidate in candidates:
        prompt = candidate['phrase']
        current_attempt = 1
        while current_attempt <= 2:
            if current_attempt == 1:
                output = get_mask_without_grounding(processor, image, prompt)
            elif current_attempt == 2:
                output = get_mask_with_grounding(processor, image, prompt)
            else:
                raise ValueError("Something went wrong with attempts counting.")
            
            if len(output["masks"]) > 0:

                to_log["used_phrase"] = prompt
                to_log["failed_phrases"] = failed_phrases

                to_log["sentence"] = candidate['sentence']
                to_log["phrase_type"] = candidate['phrase_type']
                to_log["phrase_id"] = candidate['phrase_id']
                
                if output["grounding_bbox"] is not None:
                    to_log["grounding_bbox"] = output["grounding_bbox"]
                    to_log["grounding_bbox_score"] = output["grounding_box_score"]

                return output

            current_attempt += 1

        failed_phrases.append(prompt)

    to_log["failed_phrases"] = failed_phrases
    return {"masks": [], "boxes": [], "scores": [], "grounding_bbox": None, "grounding_box_score": None}


def get_smentic_mask_from_outputs(image, outputs):

    semantic_mask = np.zeros((image.height, image.width), dtype="uint8")    
    boxes_list = []
    scores_list = []

    for mask, box, score in zip(outputs["masks"], outputs["boxes"], outputs["scores"]):
        mask = mask.cpu().numpy().squeeze().astype("uint8")
        semantic_mask += mask 
        boxes_list.append(box.cpu().numpy().tolist())
        scores_list.append(score.cpu().numpy().tolist())

    semantic_mask = (semantic_mask > 0).astype("uint8") * 255

    return semantic_mask, boxes_list, scores_list


def process_images():
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    alternative_phrases_df = pd.read_csv(ALTERNATIVE_PHRASE_FILE)

    for img_source in os.listdir(IMAGES_DIR):
        os.makedirs(OUTPUT_DIR / img_source / "masks", exist_ok=True)
        os.makedirs(OUTPUT_DIR / img_source / "log", exist_ok=True)
        
        log_path = OUTPUT_DIR / img_source / "log" / "processed_log.jsonl"
        empty_masks_log_path = OUTPUT_DIR / img_source / "log" / "empty_masks_log.jsonl"

        missing_records = find_missing_records(PHRASE_FILE, log_path)
        print(f"Source: {img_source}. Found {len(missing_records)} missing records.")

        if DEBUG:
            missing_records = missing_records[:5]
            print("Debug mode: processing only first 5 records.")
        
        with open(log_path, 'a', encoding='utf-8') as log_f:
            with open(empty_masks_log_path, 'a', encoding='utf-8') as empty_mask_log_f: 
                
                for record in tqdm(missing_records):
                    image_path = get_img_path(record, img_source)
                    image = Image.open(image_path).convert("RGB")

                    to_log = {
                        "image_file": record['image_file'],
                        "image_path": f"file://{str(image_path)}",
                    }
                                        
                    output = get_segmentation_masks(to_log, processor, image, record, alternative_phrases_df)             
                    semantic_mask, boxes_list, scores_list = get_smentic_mask_from_outputs(image, output)

                    if semantic_mask.sum() == 0:
                        to_log["mask_path"] = None
                        to_log["boxes"] = []
                        to_log["scores"] = []
                        empty_mask_log_f.write(json.dumps(to_log) + "\n")
                        empty_mask_log_f.flush()
                        continue

                    mask_out_path = f"{OUTPUT_DIR}/{img_source}/masks/mask_{record['image_file'].removesuffix('.jpg')}.png"
                    overlay_out_path = f"{OUTPUT_DIR}/{img_source}/masks/overlay_{record['image_file'].removesuffix('.jpg')}.png"
                    
                    to_log["mask_path"] = mask_out_path
                    to_log["boxes"] = boxes_list
                    to_log["scores"] = scores_list
                    to_log["mask_coverage"] = int(semantic_mask.sum() / 255)
                    to_log["mask_coverage_ratio"] = float(semantic_mask.sum() / (image.width * image.height * 255))

                    Image.fromarray(semantic_mask).save(mask_out_path)

                    if DEBUG:
                    # Visualazation
                        overlay = Image.fromarray(((np.array(image) * 0.5) + (np.stack([semantic_mask]*3, axis=-1) * 0.5)).astype("uint8"))
                        # Add text showing the searched entity
                        draw_overlay = ImageDraw.Draw(overlay)
                        draw_overlay.text((10, 10), f"Entity: {record['phrase']}", fill=(255, 0, 0))
                        overlay.save(overlay_out_path)

                    log_f.write(json.dumps(to_log) + "\n")
                    log_f.flush()

if __name__ == "__main__":
    try:
        process_images()
    except KeyboardInterrupt:
        print("\nExecution interrupted by user. Exiting gracefully.")