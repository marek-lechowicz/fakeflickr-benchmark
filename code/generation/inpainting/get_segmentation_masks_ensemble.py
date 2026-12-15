"""Grounded segmentation of the selected entity (ensemble variant, used for the release).

Second step of the "Inpainting pipeline" (main paper, Fig. 2): combines the detector
and SAM outputs into the entity mask that defines the manipulated region.
"""

import json
import os
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm
import numpy as np
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import pandas as pd


PHRASE_FILE = Path("/absolute/path/to/FakeFlickr/inpaintings/phrase_selection_complement.csv")
ALTERNATIVE_PHRASE_FILE = Path("/absolute/path/to/FakeFlickr/inpaintings/phrase_selection_alternatives_complement.csv")
OUTPUT_DIR = Path("/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement")
IMAGES_DIR = Path("/absolute/path/to/FakeFlickr/data/for_segmentation_complement")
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
    """Returns the best bounding box [xmin, ymin, xmax, ymax] for a given text."""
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
    """Converts a box [xmin, ymin, xmax, ymax] to SAM format [center_x, center_y, width, height] normalized to [0, 1]."""
    xmin, ymin, xmax, ymax = box
    center_x = (xmin + xmax) / 2 / image_width
    center_y = (ymin + ymax) / 2 / image_height
    box_width = (xmax - xmin) / image_width
    box_height = (ymax - ymin) / image_height
    return [center_x, center_y, box_width, box_height]


def load_all_records(phrase_file):
    """Load all records from the phrase file."""
    all_records = {}
    if ".jsonl" == phrase_file.suffix:
        with open(phrase_file, 'r') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    all_records[record['image_file']] = record
    elif ".csv" == phrase_file.suffix:
        df = pd.read_csv(phrase_file)
        for _, row in df.iterrows():
            all_records[row['image_file']] = row.to_dict()
    else:
        raise ValueError("Unsupported captions file format. Use .jsonl or .csv")
    return all_records


def filter_processed_records(records, img_sources):
    """
    Returns only records that are missing mask files in at least one source.
    Checks actual mask files in masks/ directories (ground truth).
    """
    processed_ids_per_source = {}
    for img_source in img_sources:
        processed_ids_per_source[img_source] = set()
        masks_dir = OUTPUT_DIR / img_source / "masks"
        if masks_dir.exists():
            for mask_file in masks_dir.glob("mask_*.png"):
                image_id = mask_file.stem.replace("mask_", "")
                image_file = f"{image_id}.jpg"
                processed_ids_per_source[img_source].add(image_file)
    
    missing_records = []
    for record in records:
        image_file = record['image_file']
        has_mask_in_all_sources = all(
            image_file in processed_ids_per_source.get(img_source, set())
            for img_source in img_sources
        )
        if not has_mask_in_all_sources:
            missing_records.append(record)
            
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


def try_single_mask(processor, image, prompt):
    """Try to get mask for a single image with a given prompt (without grounding first, then with)."""
    for attempt in [1, 2]:
        if attempt == 1:
            output = get_mask_without_grounding(processor, image, prompt)
        else:
            output = get_mask_with_grounding(processor, image, prompt)
        
        if len(output["masks"]) > 0:
            return output
    
    return {"masks": [], "boxes": [], "scores": [], "grounding_bbox": None, "grounding_box_score": None}


def get_segmentation_masks_all_sources(processor, images_dict, record, alternative_phrases_df):
    """
    Try to find masks for all image sources at once.
    Returns dict with outputs per source and metadata, or None if no candidate works for all sources.
    
    Args:
        processor: SAM processor
        images_dict: dict mapping img_source -> PIL Image
        record: manually (using script) chosen phrase record
        alternative_phrases_df: DataFrame with alternative phrases
    
    Returns:
        dict with 'outputs' (per source), 'candidate' info, 'failed_phrases' or None if all failed
    """
    candidates = alternative_phrases_df[
        alternative_phrases_df['image_file'] == record['image_file']
    ].to_dict(orient='records')
    candidates.insert(0, record)  # Ensure manually chosen phrase is first
    
    failed_phrases = []
    
    for candidate in candidates:
        prompt = candidate['phrase']
        
        # Try to get mask for all sources with this prompt
        outputs_per_source = {}
        all_sources_success = True
        
        for img_source, image in images_dict.items():
            output = try_single_mask(processor, image, prompt)
            
            if len(output["masks"]) == 0 or not any(mask.sum() > 0 for mask in output["masks"]):
                all_sources_success = False
                break
            
            outputs_per_source[img_source] = output
        
        if all_sources_success:
            return {
                'outputs': outputs_per_source,
                'candidate': candidate,
                'failed_phrases': failed_phrases
            }
        
        failed_phrases.append(prompt)
    
    return {
        'outputs': None,
        'candidate': None,
        'failed_phrases': failed_phrases
    }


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


def process_images(shard_id=0, num_shards=1):
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=0.05)
    alternative_phrases_df = pd.read_csv(ALTERNATIVE_PHRASE_FILE)

    # Get all image sources
    img_sources = [d for d in os.listdir(IMAGES_DIR) if (IMAGES_DIR / d).is_dir()]
    
    # Prepare output directories and log paths for all sources
    log_paths = {}
    empty_masks_log_paths = {}
    for img_source in img_sources:
        os.makedirs(OUTPUT_DIR / img_source / "masks", exist_ok=True)
        os.makedirs(OUTPUT_DIR / img_source / "log", exist_ok=True)
        log_paths[img_source] = OUTPUT_DIR / img_source / "log" / f"processed_log_{shard_id}.jsonl"
        empty_masks_log_paths[img_source] = OUTPUT_DIR / img_source / "log" / f"empty_masks_log_{shard_id}.jsonl"

    # 1. Load ALL records first
    all_records_dict = load_all_records(PHRASE_FILE)

    # 2. Sort the full list to ensure deterministic sharding
    all_records = sorted(list(all_records_dict.values()), key=lambda x: x['image_file'])
    
    # 3. Shard the FULL list
    sharded_records = all_records[shard_id::num_shards]

    # 4. Filter out items that this shard has already successfully processed previously
    records_to_process = filter_processed_records(sharded_records, img_sources)

    print(f"[Process {shard_id}/{num_shards}] Assigned {len(sharded_records)} total images. {len(records_to_process)} remaining to process after checking disk.")
    
    if DEBUG:
        records_to_process = records_to_process[:5]
        print("Debug mode: processing only first 5 records.")
    
    # Open all log files
    log_files = {src: open(log_paths[src], 'a', encoding='utf-8') for src in img_sources}
    empty_log_files = {src: open(empty_masks_log_paths[src], 'a', encoding='utf-8') for src in img_sources}
    
    try:
        for record in tqdm(records_to_process, desc=f"Shard {shard_id}"):
            # Load images from all sources
            images_dict = {}
            image_paths_dict = {}
            sources_with_image = []
            
            for img_source in img_sources:
                image_path = get_img_path(record, img_source)
                image = Image.open(image_path).convert("RGB")
                images_dict[img_source] = image
                image_paths_dict[img_source] = image_path
                sources_with_image.append(img_source)
            
            # Try to find masks for all sources at once
            result = get_segmentation_masks_all_sources(
                processor, images_dict, record, alternative_phrases_df
            )
            
            if result['outputs'] is None:
                # No candidate worked for all sources - log as empty for all
                for img_source in sources_with_image:
                    to_log = {
                        "image_file": record['image_file'],
                        "image_path": f"file://{str(image_paths_dict[img_source])}",
                        "mask_path": None,
                        "boxes": [],
                        "scores": [],
                        "failed_phrases": result['failed_phrases']
                    }
                    empty_log_files[img_source].write(json.dumps(to_log) + "\n")
                    empty_log_files[img_source].flush()
                continue
            
            # Save masks for all sources
            candidate = result['candidate']
            for img_source in sources_with_image:
                image = images_dict[img_source]
                output = result['outputs'][img_source]
                
                semantic_mask, boxes_list, scores_list = get_smentic_mask_from_outputs(image, output)
                
                mask_out_path = f"{OUTPUT_DIR}/{img_source}/masks/mask_{record['image_file'].removesuffix('.jpg')}.png"
                overlay_out_path = f"{OUTPUT_DIR}/{img_source}/masks/overlay_{record['image_file'].removesuffix('.jpg')}.png"
                
                to_log = {
                    "image_file": record['image_file'],
                    "image_path": f"file://{str(image_paths_dict[img_source])}",
                    "used_phrase": candidate['phrase'],
                    "failed_phrases": result['failed_phrases'],
                    "sentence": candidate['sentence'],
                    "phrase_type": candidate['phrase_type'],
                    "phrase_id": candidate['phrase_id'],
                    "mask_path": f"file://{mask_out_path}",
                    "boxes": boxes_list,
                    "scores": scores_list,
                    "mask_coverage": int(semantic_mask.sum() / 255),
                    "mask_coverage_ratio": float(semantic_mask.sum() / (image.width * image.height * 255))
                }
                
                if output["grounding_bbox"] is not None:
                    to_log["grounding_bbox"] = output["grounding_bbox"]
                    to_log["grounding_bbox_score"] = output["grounding_box_score"]
                
                Image.fromarray(semantic_mask).save(mask_out_path)
                
                if DEBUG:
                    # Visualization
                    overlay = Image.fromarray(((np.array(image) * 0.5) + (np.stack([semantic_mask]*3, axis=-1) * 0.5)).astype("uint8"))
                    draw_overlay = ImageDraw.Draw(overlay)
                    draw_overlay.text((10, 10), f"Entity: {record['phrase']}", fill=(255, 0, 0))
                    overlay.save(overlay_out_path)
                
                log_files[img_source].write(json.dumps(to_log) + "\n")
                log_files[img_source].flush()
    
    finally:
        # Close all log files
        for f in log_files.values():
            f.close()
        for f in empty_log_files.values():
            f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard_id", type=int, default=0, help="ID of this process (e.g., 0-14)")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of processes (e.g., 15)")
    args = parser.parse_args()

    try:
        process_images(shard_id=args.shard_id, num_shards=args.num_shards)
    except KeyboardInterrupt:
        print("\nExecution interrupted by user. Exiting gracefully.")