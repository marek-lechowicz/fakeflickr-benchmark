"""Per-model text-to-image generation wrappers (FLUX.1-dev, SD 1.5, SD 3.5 Large,
SDXL Turbo, Z-Image Turbo) and the FLUX.1-Fill inpainting wrapper.

Implements "Dataset construction / Fully generated images pipeline" (main paper).
The sampler settings each wrapper receives are the ones listed in the
"Generation hyperparameters" table of the supplementary material.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch
import os
from typing import Any, List
from PIL import Image
from diffusers import FluxPipeline, StableDiffusionPipeline
from diffusers import AutoPipelineForText2Image
try:
    from diffusers import ZImagePipeline
except ImportError:
    # ZImagePipeline was added in diffusers 0.39; conda_environment.yaml pins 0.35.2,
    # where importing it unconditionally would break every generator in this module.
    ZImagePipeline = None
from diffusers import StableDiffusion3Pipeline
from diffusers import FluxFillPipeline, PipelineQuantizationConfig

@dataclass
class GeneratorContext:
    prompt: str
    guidance_scale: float
    height: int | None
    width: int | None
    num_inference_steps: int
    output_path: str
    filename: str
    input_image_path: str
    seed: int
    original_width: int | None      # for logging purposes
    original_height: int | None     # for logging purposes
    denoising_split: float = 0.8    # For SDXL: fraction of noise for base model



FLUX_1_DEV = "flux_1_dev"
SD_1_5 = "sd_1_5"
SDXL_TURBO = "sdxl_turbo"
SDXL = "sdxl"
SD_3_5_MEDIUM = "sd_3_5_medium"
SD_3_5_LARGE = "sd_3_5_large"
QWEN_IMAGE = "qwen_image"
Z_IMAGE_TURBO = "z_image_turbo"
FLUX_FILL = "flux_fill"
FLUX_2_KLEIN = "flux_2_klein"
IMAGE_OUTPUT_SUBDIR = "img"

GENERATION_BATCHING_ENABLED = False
GENERATION_BATCH_SIZE = 0
IS_INPAINTING = False
MASKS_PATH = None

class ImageGenerator(ABC):
    """Base class for all image generators"""
    
    def __init__(self, base_resolution: int, model_name: str, enable_vram_optimizations: bool = False, **kwargs):
        self.model_name = model_name
        self.base_resolution = base_resolution
        self.enable_vram_optimizations = enable_vram_optimizations
    
    @abstractmethod
    def _get_pipe(self) -> Any:
        """Return the image generation pipeline"""
        pass

    def _get_device(self):
        """Auto-detect the best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    @abstractmethod
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        """Generate an image based on the provided context"""
        pass

    def _save_images(self, images: List[Image.Image] | Image.Image, contexts: List[GeneratorContext] | GeneratorContext):
        """Save multiple images to output directory"""
        if isinstance(images, Image.Image):
            images = [images]
        if isinstance(contexts, GeneratorContext):
            contexts = [contexts]
        for image, context in zip(images, contexts):
            self._save_image(image, context)
    
    def _save_image(self, image, context: GeneratorContext):
        """Save image to output directory"""
        output_dir = os.path.join(context.output_path, "img")
        os.makedirs(output_dir, exist_ok=True)
        filename, ext = os.path.splitext(context.filename)
        filename = filename + ".png"
        image.save(os.path.join(output_dir, filename))

    def _get_generation_params_from_context(self, context: List[GeneratorContext] | GeneratorContext) -> dict:
        """Extract generation parameters from context"""
        if isinstance(context, GeneratorContext):
            context = [context]
        return {
            "prompts": [c.prompt for c in context],
            "guidance_scale": context[0].guidance_scale,
            "height": context[0].height,
            "width": context[0].width,
            "num_inference_steps": context[0].num_inference_steps,
            "denoising_split": context[0].denoising_split,
            "generators": [torch.Generator("cpu").manual_seed(c.seed) for c in context],
        }


class FluxGenerator(ImageGenerator):
    def __init__(self, base_resolution, model_name=FLUX_1_DEV, enable_vram_optimizations=False, **kwargs):
        super().__init__(base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations, **kwargs)
        self.pipe = None
        self.model_id = "black-forest-labs/FLUX.1-dev"
        self.enable_vram_optimizations = enable_vram_optimizations
    
    def _get_pipe(self):
        """Lazy load and cache the pipeline"""
        if self.pipe is None:
            device = self._get_device()
            self.pipe = FluxPipeline.from_pretrained(
                self.model_id, 
                torch_dtype=torch.bfloat16
            )

            if self.enable_vram_optimizations and device == "cuda":
                self.pipe.enable_attention_slicing()
                self.pipe.enable_sequential_cpu_offload()
            else:       
                self.pipe = self.pipe.to(device)
        return self.pipe    
    
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        gen_params = self._get_generation_params_from_context(context)
        
        out = pipe(
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=gen_params["height"],
            width=gen_params["width"],
            num_inference_steps=gen_params["num_inference_steps"],
            max_sequence_length=512,
            generator=gen_params["generators"]
        ).images # pyright: ignore[reportAttributeAccessIssue]
        
        self._save_images(out, context) # pyright: ignore[reportArgumentType]
        return True


class StableDiffusion1_5_Generator(ImageGenerator):
    def __init__(self, base_resolution, model_name=SD_1_5, **kwargs):
        super().__init__(base_resolution, model_name=model_name, **kwargs)
        self.pipe = None
        self.model_id = "sd-legacy/stable-diffusion-v1-5"
    
    def _get_pipe(self):
        """Lazy load and cache the pipeline"""
        if self.pipe is None:
            device = self._get_device()
            self.pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16
            )
            self.pipe = self.pipe.to(device)
        return self.pipe
    
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        gen_params = self._get_generation_params_from_context(context)
        
        out = pipe(
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=gen_params["height"],
            width=gen_params["width"],
            num_inference_steps=gen_params["num_inference_steps"],
            generator=gen_params["generators"]
        ).images # pyright: ignore[reportAttributeAccessIssue]
        
        self._save_images(out, context) # pyright: ignore[reportArgumentType]
        return True
    
    
class StableDiffusionXL_Turbo_Generator(ImageGenerator):
    def __init__(self, base_resolution, model_name=SDXL_TURBO, **kwargs):
        super().__init__(base_resolution, model_name=model_name, **kwargs)
        self.pipe = None
        self.model_id = "stabilityai/sdxl-turbo"
    
    def _get_pipe(self):
        """Lazy load and cache the pipeline"""
        if self.pipe is None:
            device = self._get_device()
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                self.model_id, 
                # torch_dtype=torch.float16 raises "RuntimeError: expected scalar type
                # Half but found Float" with sdxl-turbo; variant="fp16" alone works
                variant="fp16"
            )
            self.pipe.to(device)
        return self.pipe
    
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        gen_params = self._get_generation_params_from_context(context)
        
        out = pipe(
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=gen_params["height"],
            width=gen_params["width"],
            num_inference_steps=gen_params["num_inference_steps"],
            generator=gen_params["generators"]
        ).images # pyright: ignore[reportAttributeAccessIssue]
        
        self._save_images(out, context) # pyright: ignore[reportArgumentType]
        return True

class ZImage_Turbo_Generator(ImageGenerator):
    def __init__(self, base_resolution, model_name=Z_IMAGE_TURBO, enable_vram_optimizations=False, **kwargs):
        super().__init__(base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations, **kwargs)
        self.pipe = None
        self.model_id = "Tongyi-MAI/Z-Image-Turbo"
        self.enable_vram_optimizations = enable_vram_optimizations
    
    def _get_pipe(self):
        """Lazy load and cache the pipeline"""
        if self.pipe is None:
            if ZImagePipeline is None:
                raise ImportError(
                    "Z-Image Turbo generation requires diffusers >= 0.39 (ZImagePipeline)."
                )
            device = self._get_device()

            if device == "cuda":
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float32

            self.pipe = ZImagePipeline.from_pretrained(self.model_id,
                                                       torch_dtype=torch_dtype,
                                                       low_cpu_mem_usage=False,
                                                       )
            if self.enable_vram_optimizations and device == "cuda":
                self.pipe.enable_attention_slicing()
                self.pipe.enable_sequential_cpu_offload()
            else:
                self.pipe = self.pipe.to(device)
        return self.pipe
    
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        gen_params = self._get_generation_params_from_context(context)
        
        out = pipe(
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=gen_params["height"],
            width=gen_params["width"],
            num_inference_steps=gen_params["num_inference_steps"],
            generator=gen_params["generators"]
        ).images # pyright: ignore[reportAttributeAccessIssue]
        
        self._save_images(out, context) # pyright: ignore[reportArgumentType]
        return True


class StableDiffusion3_5_Large_Generator(ImageGenerator):
    def __init__(self, base_resolution, model_name=SD_3_5_LARGE, enable_vram_optimizations=False, **kwargs):
        super().__init__(base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations, **kwargs)
        self.pipe = None
        self.model_id = "stabilityai/stable-diffusion-3.5-large"
        self.enable_vram_optimizations = enable_vram_optimizations

    def _get_pipe(self):
        if self.pipe is None:

                    
            # Enable Tensor Core optimizations for Hopper
            torch.set_float32_matmul_precision("high")

            # 2. Inductor configs specifically for SD3 on H100/GH200
            # These flag combinations often yield 10-15% extra speed over default compile
            torch._inductor.config.conv_1x1_as_mm = True
            torch._inductor.config.coordinate_descent_tuning = True
            torch._inductor.config.epilogue_fusion = False
            torch._inductor.config.coordinate_descent_check_all_directions = True

            self.pipe = StableDiffusion3Pipeline.from_pretrained(
                self.model_id, 
                torch_dtype=torch.bfloat16
            )

            if self.enable_vram_optimizations:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe = self.pipe.to("cuda") 

                # Compilation Target: The Transformer (90% of generation time)
                # 'max-autotune' is slower to start but fastest for inference
                print("Compiling SD3.5 Transformer... (this will take ~2-3 mins on first run)")
                self.pipe.transformer.to(memory_format=torch.channels_last)
                self.pipe.transformer = torch.compile(
                    self.pipe.transformer, 
                    mode="max-autotune", 
                    fullgraph=True
                )

                # Compilation Target: VAE Decoder (runs once at the end)
                # Compiling this removes the slight pause at the end of every batch
                print("Compiling SD3.5 VAE...")
                self.pipe.vae.to(memory_format=torch.channels_last)
                self.pipe.vae.decode = torch.compile(
                    self.pipe.vae.decode, 
                    mode="max-autotune", 
                    fullgraph=True
                )

        return self.pipe
    
    def generate(self, context: GeneratorContext | list[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        gen_params = self._get_generation_params_from_context(context)
        
        out = pipe(
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=gen_params["height"],
            width=gen_params["width"],
            num_inference_steps=gen_params["num_inference_steps"],
            generator=gen_params["generators"],
            max_sequence_length=512,
        ).images
        
        self._save_images(out, context)
        return True

class FluxFillGenerator(ImageGenerator):
    def __init__(self, base_resolution, model_name=FLUX_FILL, enable_vram_optimizations=False, **kwargs):
        super().__init__(base_resolution, model_name=model_name, enable_vram_optimizations=enable_vram_optimizations, **kwargs)
        self.pipe = None
        self.model_id = "black-forest-labs/FLUX.1-Fill-dev"
        self.enable_vram_optimizations = enable_vram_optimizations
        self.logger = kwargs.get("logger", None)
    
    def _get_pipe(self):
        """Lazy load and cache the pipeline"""
        if self.pipe is None:
            if self.enable_vram_optimizations:
                pipeline_quant_config = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_4bit",
                    quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
                    components_to_quantize=["transformer", "text_encoder_2"])

                self.pipe = FluxFillPipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16, quantization_config=pipeline_quant_config)

                self.pipe.enable_model_cpu_offload()
                self.pipe.vae.enable_tiling()
            else:
                self.pipe = FluxFillPipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16)
                self.pipe.to(self._get_device())

                if self.logger:
                    self.logger.info("Compiling FluxFill Transformer... (this will take ~2-3 mins on first run)")
                
                # Compilation for faster inference
                self.pipe.transformer = torch.compile(self.pipe.transformer, mode="max-autotune", fullgraph=True)
                self.pipe.vae.decode = torch.compile(self.pipe.vae.decode, mode="max-autotune", fullgraph=True)

        return self.pipe
    
    def get_image_mask(self, context: GeneratorContext) -> Image.Image:
        """Load the masked image from disk based on context"""
        if self.logger:
            self.logger.info(f"Loading image mask for context: {context}")
        
        if MASKS_PATH is None:
            raise ValueError("MASKS_PATH must be set before calling get_image_mask")
        image_mask_filename = "mask_" + context.filename.removesuffix(".jpg") + ".png"
        image_mask_path = os.path.join(MASKS_PATH, image_mask_filename)
        image_mask = Image.open(image_mask_path).convert("L")
        return image_mask
    

    def get_image(self, context: GeneratorContext) -> Image.Image:
        """Load the input image from disk based on context"""
        if self.logger:
            self.logger.info(f"Loading input image for context: {context}")
        
        if context.input_image_path is None:
            raise ValueError("context.input_image_path must be set before calling get_image")
        if "real" in context.input_image_path:
            image_path = context.input_image_path.removesuffix(".jpg") + ".png"
        else:
            image_path = context.input_image_path.removesuffix(".jpg") + ".webp"
        image = Image.open(image_path).convert("RGB")
        return image
    
    def generate(self, context: GeneratorContext | List[GeneratorContext]) -> bool:
        pipe = self._get_pipe()
        
        if not isinstance(context, list):
            context = [context]

        gen_params = self._get_generation_params_from_context(context)

        images = [self.get_image(c) for c in context]
        image_masks = [self.get_image_mask(c) for c in context]

        # just for logging (assuming all images in batch have same dimensions due to batch_context groupings)
        for c, img in zip(context, images):
            c.height = img.height
            c.width = img.width
            c.original_height = img.height
            c.original_width = img.width
        
        if self.logger:
            self.logger.info(f"Generating {len(context)} inpainted images. Target resolutions: {images[0].width}x{images[0].height}")
            
        out = pipe(
            image=images,
            mask_image=image_masks,
            prompt=gen_params["prompts"],
            guidance_scale=gen_params["guidance_scale"],
            height=images[0].height,
            width=images[0].width,
            num_inference_steps=gen_params["num_inference_steps"],
            generator=gen_params["generators"],
            max_sequence_length=512,
        ).images
        
        if self.logger:
            self.logger.info(f"Generated {len(context)} inpainted images.")
            
        self._save_images(out, context)
        return True
