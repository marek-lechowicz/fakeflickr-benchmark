#!/usr/bin/env python3
"""
Convert all images in a directory to JPG format.

This script recursively processes all image files in a source directory and converts them to JPG format,
saving them to a destination directory while maintaining the original directory structure.
"""

import argparse
from pathlib import Path
from PIL import Image
import logging
from typing import Set

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Supported image formats (common raster formats)
SUPPORTED_FORMATS = {'.png', '.bmp', '.gif', '.tiff', '.webp', '.ico', '.ppm', '.pgm', '.pbm'}


def get_image_files(directory: Path, recursive: bool = True) -> Set[Path]:
    """
    Get all image files in a directory.
    
    Args:
        directory: Path to the directory to search
        recursive: Whether to search recursively in subdirectories
    
    Returns:
        Set of Path objects for all image files found
    """
    image_files = set()
    
    if not directory.exists():
        logger.error(f"Directory does not exist: {directory}")
        return image_files
    
    if not directory.is_dir():
        logger.error(f"Path is not a directory: {directory}")
        return image_files
    
    pattern = "**/*" if recursive else "*"
    
    # Search for all common image formats
    for suffix in ['.jpg', '.jpeg'] + list(SUPPORTED_FORMATS):
        for file_path in directory.glob(f"{pattern}{suffix}"):
            if file_path.is_file():
                image_files.add(file_path)
    
    return image_files


def convert_image_to_jpg(
    input_path: Path,
    output_path: Path,
    quality: int = 95,
    preserve_structure: bool = True
) -> bool:
    """
    Convert a single image to JPG format.
    
    Args:
        input_path: Path to the input image
        output_path: Path where the JPG will be saved
        quality: JPG quality (1-100)
        preserve_structure: Whether to preserve the original directory structure
    
    Returns:
        True if conversion was successful, False otherwise
    """
    try:
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Open and convert image
        with Image.open(input_path) as img:
            # Convert RGBA to RGB (JPG doesn't support transparency)
            if img.mode in ('RGBA', 'LA', 'P'):
                # Create white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Save as JPG
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            logger.info(f"Converted: {input_path.name} -> {output_path}")
            return True
    
    except Exception as e:
        logger.error(f"Failed to convert {input_path}: {str(e)}")
        return False


def convert_directory(
    source_dir: Path,
    output_dir: Path,
    quality: int = 95,
    preserve_structure: bool = True,
    recursive: bool = True
) -> tuple[int, int]:
    """
    Convert all images in a directory to JPG format.
    
    Args:
        source_dir: Source directory containing images
        output_dir: Destination directory for converted JPGs
        quality: JPG quality (1-100)
        preserve_structure: Whether to preserve the original directory structure
        recursive: Whether to search recursively
    
    Returns:
        Tuple of (successful_conversions, failed_conversions)
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    logger.info(f"Starting conversion from: {source_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    image_files = get_image_files(source_dir, recursive=recursive)
    
    if not image_files:
        logger.warning("No image files found in the specified directory")
        return 0, 0
    
    logger.info(f"Found {len(image_files)} image(s) to convert")
    
    successful = 0
    failed = 0
    
    for input_path in sorted(image_files):
        # Calculate output path
        if preserve_structure:
            # Preserve directory structure
            relative_path = input_path.relative_to(source_dir)
            output_path = output_dir / relative_path.parent / f"{input_path.stem}.jpg"
        else:
            # Flatten structure
            output_path = output_dir / f"{input_path.stem}.jpg"
        
        if convert_image_to_jpg(input_path, output_path, quality=quality):
            successful += 1
        else:
            failed += 1
    
    return successful, failed


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description='Convert all images in a directory to JPG format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert all images in a directory to JPG
  python convert_to_jpgs.py /absolute/path/to/images /absolute/path/to/output
  
  # Convert with specific quality setting
  python convert_to_jpgs.py /absolute/path/to/images /absolute/path/to/output -q 85
  
  # Convert without preserving directory structure
  python convert_to_jpgs.py /absolute/path/to/images /absolute/path/to/output --no-preserve
  
  # Convert only top-level images (no recursion)
  python convert_to_jpgs.py /absolute/path/to/images /absolute/path/to/output --no-recursive
        """
    )
    
    parser.add_argument(
        'source',
        type=str,
        help='Source directory containing images'
    )
    parser.add_argument(
        'output',
        type=str,
        help='Output directory for converted JPGs'
    )
    parser.add_argument(
        '-q', '--quality',
        type=int,
        default=95,
        help='JPG quality (1-100, default: 95)'
    )
    parser.add_argument(
        '--no-preserve',
        action='store_true',
        help='Do not preserve directory structure (flatten all images)'
    )
    parser.add_argument(
        '--no-recursive',
        action='store_true',
        help='Only convert images in the top-level directory'
    )
    
    args = parser.parse_args()
    
    # Validate quality
    if not 1 <= args.quality <= 100:
        logger.error("Quality must be between 1 and 100")
        return 1
    
    # Convert
    try:
        successful, failed = convert_directory(
            source_dir=args.source,
            output_dir=args.output,
            quality=args.quality,
            preserve_structure=not args.no_preserve,
            recursive=not args.no_recursive
        )
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Conversion complete!")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {failed}")
        logger.info(f"{'='*50}")
        
        return 0 if failed == 0 else 1
    
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return 1


if __name__ == '__main__':
    exit(main())
