"""Entry point for FakeFlickr dataset generation.

Reads config/generation_config.yaml and runs the text-to-image or inpainting
pipeline described in "Dataset construction" (main paper).
"""

# Fix imports for both module and direct execution (debugger)
import sys
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src import generators
from src import utils

import os
import random
import diffusers
import transformers
from typing import List, Dict, Any
import pandas as pd
import yaml
import argparse
import torch
import logging
import json
from pathlib import Path
from datetime import datetime
import time
import platform
import shutil
import gc


def get_images_to_produce(annotations: pd.DataFrame, output_path: str, prompt_template: str, model_name: str, alternative_output_image_paths: List[str]) -> List[Dict[str, Any]]:
    """Check for missing images based on annotations and existing files"""
    existing_basenames = set()
    
    # Check primary output path
    image_output_dir = os.path.join(output_path, generators.IMAGE_OUTPUT_SUBDIR)
    if os.path.exists(image_output_dir):
        existing_files = set(os.listdir(image_output_dir))
        existing_basenames.update({os.path.splitext(f)[0] for f in existing_files})
    
    for base_path in alternative_output_image_paths:
        if os.path.exists(base_path):
            # Search for any 'img' directories recursively
            for root, dirs, files in os.walk(base_path):
                if (root.endswith("/img") or root.endswith("\\img")) and model_name in root:
                    for f in files:
                        existing_basenames.add(os.path.splitext(f)[0])

    missing_images = []
    for _, row in annotations.iterrows():
        filename = row['filename']
        basename = os.path.splitext(filename)[0]  # Remove extension
        
        if basename not in existing_basenames:
            input_row = row.to_dict()
            descriptions_list_str = ""
            if not generators.IS_INPAINTING:
                for _, cap in enumerate(row["captions"].split(' | ')):
                    descriptions_list_str += f"- {cap}\n"
                input_row['prompt'] = prompt_template.format(descriptions=descriptions_list_str)
            else:
                input_row['prompt'] = row["new_phrase"] 
            missing_images.append(input_row)

    return missing_images


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_generator(config: Dict[str, Any], base_resolution: int, logger: logging.Logger) -> generators.ImageGenerator:
    """Factory function to get the appropriate generator"""
    model_name = config["model"].lower()
    enable_vram_optimizations = config["enable_vram_optimizations"]
    if model_name == generators.FLUX_1_DEV:
        return generators.FluxGenerator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.SD_1_5:
        return generators.StableDiffusion1_5_Generator(base_resolution=base_resolution, model_name=model_name)
    elif model_name == generators.SDXL_TURBO:
        return generators.StableDiffusionXL_Turbo_Generator(base_resolution=base_resolution, model_name=model_name)
    elif model_name == generators.SDXL:
        return generators.StableDiffusionXL_Generator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.QWEN_IMAGE:
        return generators.QwenImage_Generator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.Z_IMAGE_TURBO:
        return generators.ZImage_Turbo_Generator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.SD_3_5_LARGE:
        return generators.StableDiffusion3_5_Large_Generator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.SD_3_5_MEDIUM:
        return generators.StableDiffusion3_5_Medium_Generator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    # elif model_name == generators.FLUX_2_KLEIN:
    #     return generators.Flux2KleinGenerator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations)
    elif model_name == generators.FLUX_FILL:
        return generators.FluxFillGenerator(base_resolution=base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations, logger=logger)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    

def validate_model_presets(preset: Dict[str, Any], model_name: str):
    """Validate that required model presets are present"""
    required_keys = ["guidance_scale", "num_inference_steps", "base_resolution"]
    if model_name == generators.SDXL:
        required_keys.append("denoising_split")
    missing = [k for k in required_keys if k not in preset]
    if missing:
        raise ValueError(f"Missing required model presets for '{model_name}': {missing}")

def get_model_presets(config: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Retrieve model-specific presets from configuration"""
    model_presets = config.get("model_presets", {})
    if model_name not in model_presets:
        raise ValueError(f"Model '{model_name}' not found in model_presets. Available: {list(model_presets.keys())}")
    model_preset = model_presets[model_name]
    validate_model_presets(model_preset, model_name)
    return model_preset


def setup_logging(output_path: str, model_name: str, args: argparse.Namespace) -> tuple[logging.Logger, str]:
    """Setup logging to both console and file"""
    # Create logs directory
    logs_dir = Path(output_path) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("generation")
    logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # File handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"generation_{model_name}_{timestamp}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Starting generation session with config: {args.config}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"System: {platform.system()} {platform.release()}")
    logger.info(f"Python: {platform.python_version()}")
    logger.info(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    logger.info(f"Base random seed: {args.seed}")
    return logger, str(log_file)


def get_generation_log_path(output_path: str, model_name: str) -> str:
    """Get the path to the generation tracking log"""
    logs_dir = Path(output_path) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return str(logs_dir / f"generation_log_{model_name}.jsonl")


def load_generation_log(log_path: str) -> Dict[str, Dict[str, Any]]:
    """Load generation log as a dictionary mapping filename -> generation result"""
    generated = {}
    if Path(log_path).exists():
        with open(log_path, 'r') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    generated[entry["filename"]] = entry
    return generated



def log_generation_result(log_path: str, status: str, context: generators.GeneratorContext, 
                         generation_time: float, model_info: Dict[str, Any], 
                         error: str | None = None, **kwargs):
    """
    Append a generation result to the log file with comprehensive metadata
    
    Args:
        log_path: Path to JSONL log file
        filename: Generated image filename
        status: 'success' or 'failed'
        context: GeneratorContext object with all generation parameters
        generation_time: Time taken to generate (in seconds)
        error: Error message if failed
        model_info: Dictionary with model component versions and info
        **kwargs: Additional metadata
    """
    entry: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "filename": context.filename,
        "status": status,
    }
    
    entry["generation_params"] = {
        "prompt": context.prompt,
        "guidance_scale": context.guidance_scale,
        "height": context.height,
        "width": context.width,
        "num_inference_steps": context.num_inference_steps,
        "seed": context.seed,
    }
    
    if model_info:
        entry["model_info"] = model_info
    
    if generation_time is not None:
        entry["generation_time_seconds"] = round(generation_time, 3)
    
    if error:
        entry["error"] = error
    
    entry.update(kwargs)
    
    with open(log_path, 'a') as f:
        f.write(json.dumps(entry) + "\n")

def make_model_specific_output_path(config: Dict[str, Any], model_name: str) -> str:
    """Create model-specific output directory"""
    if generators.IS_INPAINTING:
        original_image_source = config.get("images_path", "unknown_source").split(os.sep)[-1]
        model_name = f"{model_name}_{original_image_source}"
    model_output_path = os.path.join(config["output_path"], model_name)
    os.makedirs(model_output_path, exist_ok=True)
    return model_output_path


def copy_annotations_to_output(annotations_path: str, output_path: str, model_name: str):
    """Copy annotations CSV to output directory for reference"""
    dest_dir = os.path.join(output_path, "logs")
    annotation_filename, ext = os.path.splitext(os.path.basename(annotations_path))
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"{annotation_filename}_{model_name}{ext}")
    shutil.copy(annotations_path, dest_path)  
    return dest_path


def get_pipeline_model_info(generator: generators.ImageGenerator) -> dict[str, Any]:
    """Extract detailed model component information for reproducibility."""
    if generator.model_name == generators.SDXL:
        base_pipe, refiner_pipe = generator._get_pipe()
        info = {
            "base": dict(base_pipe.config),
            "refiner": dict(refiner_pipe.config),
            "diffusers_version": diffusers.__version__,
            "transformers_version": transformers.__version__,
            "class_name_base": base_pipe.__class__.__name__,
            "class_name_refiner": refiner_pipe.__class__.__name__,
        }
        return info
    
    pipe = generator._get_pipe()
    info = {
        **dict(pipe.config),
        "diffusers_version": diffusers.__version__,
        "transformers_version": transformers.__version__,
        "class_name": pipe.__class__.__name__,
    }
    return info


def read_batching_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieve batching configuration from the main config"""
    batching_config = config.get("batching", {})
    if batching_config.get("enabled", False):
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = batching_config["batch_size"]
    else:
        generators.GENERATION_BATCHING_ENABLED = False
    return batching_config


def read_inpainting_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieve inpainting configuration from the main config"""
    inpainting_config = config.get("inpainting", {})
    generators.IS_INPAINTING = inpainting_config.get("is_inpainting", False)
    generators.MASKS_PATH = inpainting_config.get("masks_path", None)

    if generators.IS_INPAINTING:
        if not generators.MASKS_PATH:
            raise ValueError("Inpainting is enabled but 'masks_path' is not specified in the configuration.")
        elif not os.path.exists(generators.MASKS_PATH):
            raise ValueError(f"Inpainting masks path does not exist: {generators.MASKS_PATH}")
    
    if generators.IS_INPAINTING:
        print("Inpainting mode is enabled.")

    return inpainting_config


def batch_context(context_all: List[generators.GeneratorContext]) -> List[List[generators.GeneratorContext]]:
    """Batch contexts by aspect ratio if batching is enabled"""
    if not generators.GENERATION_BATCHING_ENABLED:
        return [[context] for context in context_all]
    
    batches = [[context_all[0]]]
    for i, elem in enumerate(context_all[1:]):
        # context_all is sorted by resolution, so just check last batch
        if generators.GENERATION_BATCH_SIZE > len(batches[-1]) and elem.width == batches[-1][0].width and elem.height == batches[-1][0].height:
            batches[-1].append(elem)
        else:
            batches.append([elem])
    return batches


def log_batch_generation_result(status: str, batch: List[generators.GeneratorContext], gen_log_path: str, generation_time_per_image: float, model_info: Dict[str, Any], error_msg: str | None = None, **kwargs):
    """Log generation results for a batch of images"""
    for context in batch:
        if status == "success":
            log_generation_result(
                gen_log_path, 
                "success",
                context=context,
                generation_time=generation_time_per_image,
                model_info=model_info,
                flickr_original_resolution=f"{context.original_width}x{context.original_height}",
                **kwargs
            )
        elif status == "failed":
            log_generation_result(
                gen_log_path,
                "failed",
                context=context,
                generation_time=generation_time_per_image,
                model_info=model_info,
                error=error_msg,
                **kwargs
            )


def validate_config(config):
    required_keys = ["model", "annotations_path", "images_path", "output_path", "num_images", "prompt_template", "enable_vram_optimizations"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

def main():
    """Main entry point for image generation from config"""
    parser = argparse.ArgumentParser(description="Generate images using diffusion models")
    parser.add_argument("--config", type=str, default="config/generation_config.yaml", help="Path to configuration YAML file")
    parser.add_argument("--seed", type=int, default=random.randint(0, 2**32 - 1), help="Random seed (logged for reproducibility)")
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    
    model_name = config["model"]
    prompt_template = config["prompt_template"]
    images_path = config["images_path"]
    read_batching_config(config)
    read_inpainting_config(config)

    alternative_output_image_paths = config.get("alternative_output_image_paths", [])
    output_path = make_model_specific_output_path(config, model_name)
    if config.get("clean_previous_results", False):
        utils.clean_output_directory(output_path)
    
    num_images = config["num_images"]
    if num_images < 0:
        num_images = float('inf')

    logger, log_file = setup_logging(output_path, model_name, args)
    
    session_start_time = time.time()

    annotations_path = copy_annotations_to_output(config["annotations_path"], output_path, model_name)
    annotations = utils.load_annotations(images_path, annotations_path, is_inpainting=generators.IS_INPAINTING)

    gen_params = get_model_presets(config, model_name)
    generator = get_generator(config, base_resolution=gen_params["base_resolution"], logger=logger)
    pending_data = get_images_to_produce(annotations, output_path, prompt_template, model_name=model_name, alternative_output_image_paths=alternative_output_image_paths)
    model_info = get_pipeline_model_info(generator)
    
    gen_log_path = get_generation_log_path(output_path, generator.model_name)
    generated_files = load_generation_log(gen_log_path)
    logger.info(f"Loaded generation log with {len(generated_files)} previously generated images. Log path: {gen_log_path}")
    
    logger.info(f"Found {len(pending_data)} missing images.")
    logger.info(f"Model: {model_name}")
    logger.info(f"Model base resolution: {generator.base_resolution}")
    logger.info(f"Enable VRAM optimizations: {config.get('enable_vram_optimizations')}")
    logger.info(f"Generation parameters: {gen_params}")
    
    if not pending_data:
        logger.info("All images have been generated!")
        return


    context_all = []
    for i, item in enumerate(pending_data):
        if i >= num_images:
            logger.info(f"Prepared {i} images for generation as per configuration limit.")
            break

        filename = item["filename"]

        resolution_str = item[utils.IMAGE_RESOLUTION_COLUMN].split('x')
        width, height = int(resolution_str[0]), int(resolution_str[1])  
        if not generators.IS_INPAINTING:
            adj_width, adj_height = utils.get_optimal_aspect_ratio_bucket(width, height, model_base=generator.base_resolution, mp1_buckets=gen_params.get("mp1_aspect_ratio_buckets", False))
        elif generators.IS_INPAINTING:
            adj_width, adj_height = width, height
        else:
            raise ValueError("Invalid inpainting configuration.")
        
        context = generators.GeneratorContext(
            prompt=item["prompt"],
            guidance_scale=gen_params["guidance_scale"],
            height=adj_height,
            width=adj_width,
            num_inference_steps=gen_params["num_inference_steps"],
            output_path=output_path,
            filename=filename,
            input_image_path=os.path.join(images_path, filename),
            seed=args.seed + i,
            denoising_split=gen_params.get("denoising_split"), # pyright: ignore[reportArgumentType] used only for SDXL and validated earlier,
            original_width=width,
            original_height=height,
        )

        context_all.append(context)

    context_all.sort(key=lambda c: (c.width, c.height))
    # save pending data after sorting for debugging
    pending_data_sorted_path = Path(output_path) / "logs" / f"pending_data_sorted_{model_name}.csv"
    pd.DataFrame([c.__dict__ for c in context_all]).to_csv(pending_data_sorted_path, index=False)
    logger.info(f"Saved sorted pending data to: {pending_data_sorted_path}")    
    
    batches = batch_context(context_all)
    logger.info(f"Prepared {len(batches)} batches for generation.")

    successful_count = 0
    failed_count = 0
    all_files_count = len(pending_data)
    consecutive_error_count = 0
    for batch in batches:
        if consecutive_error_count >= 3:
            logger.error("Aborting the program due to 3 consecutive errors.")
            break
        logger.info(f"Processing batch of size {len(batch)}. Common resolution: {batch[0].width}x{batch[0].height}")
        for context in batch:
            logger.debug(f"Generating {context.filename}: target={context.original_width}x{context.original_height}, adjusted={context.width}x{context.height}, steps={context.num_inference_steps}, guidance={context.guidance_scale}")
        
        start_time = time.time()
        try:
            if any(c.prompt is None for c in batch):
                raise ValueError("Prompt is None, cannot generate image.")
            
            generator.generate(batch)    
            generation_time = time.time() - start_time
            generation_time_per_image = generation_time / len(batch)
            log_batch_generation_result("success", batch, gen_log_path, generation_time_per_image, model_info)
            successful_count += len(batch)
            consecutive_error_count = 0
            for i, context in enumerate(batch):
                logger.info(f"[{successful_count+failed_count}/{all_files_count}] ✓ Generated synth mirror for: {context.filename} ({generation_time_per_image:.2f}s)")
            
        except Exception as e:
            consecutive_error_count += 1
            generation_time = time.time() - start_time
            generation_time_per_image = generation_time / len(batch)
            error_msg = str(e)
            
            if "out of memory" in error_msg.lower() and len(batch) > 1:
                logger.warning(f"OOM error encountered with batch size {len(batch)}. Clearing cache and retrying one by one... (Consecutive OOMs: {consecutive_error_count})")
                
                if consecutive_error_count >= 3:
                    logger.error("Aborting the program due to 3 consecutive OOM errors.")
                    break
                
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Retry 1 by 1
                for context in batch:
                    start_time_single = time.time()
                    try:
                        generator.generate([context])
                        generation_time_single = time.time() - start_time_single
                        log_batch_generation_result("success", [context], gen_log_path, generation_time_single, model_info)
                        successful_count += 1
                        consecutive_error_count = 0
                        logger.info(f"[{successful_count+failed_count}/{all_files_count}] ✓ Generated synth mirror for: {context.filename} ({generation_time_single:.2f}s) (recovered from OOM)")
                    except Exception as fallback_e:
                        generation_time_single = time.time() - start_time_single
                        fallback_error_msg = str(fallback_e)
                        log_batch_generation_result("failed", [context], gen_log_path, generation_time_single, model_info, error_msg=fallback_error_msg)
                        failed_count += 1
                        logger.error(f"[{successful_count+failed_count}/{all_files_count}] ✗ Error generating {context.filename} during fallback: {fallback_error_msg}", exc_info=True)
                        consecutive_error_count += 1

                        if "out of memory" in fallback_error_msg.lower():
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            
                        if consecutive_error_count >= 3:
                            logger.error("Aborting the program due to 3 consecutive errors.")
                            break
            else:
                log_batch_generation_result("failed", batch, gen_log_path, generation_time_per_image, model_info, error_msg=error_msg)
                failed_count += len(batch)
                for context in batch:
                    logger.error(f"[{successful_count+failed_count}/{all_files_count}] ✗ Error generating {context.filename}: {error_msg}", exc_info=True)
                if "out of memory" in error_msg.lower():
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    
    session_time = time.time() - session_start_time
    final_generated = load_generation_log(gen_log_path)
    successful = sum(1 for entry in final_generated.values() if entry.get("status") == "success")
    failed = sum(1 for entry in final_generated.values() if entry.get("status") == "failed")
    
    logger.info(f"\n=== Generation Complete ===")
    logger.info(f"Total successful: {successful}")
    logger.info(f"Total failed: {failed}")
    logger.info(f"Session time: {session_time:.2f}s")
    logger.info(f"Generation log: {gen_log_path}")

    if consecutive_error_count >= 3:
        return 1
    return 0

if __name__ == "__main__":
    exit_code = main()
    os._exit(exit_code if exit_code is not None else 0)
