import os
import json
from pathlib import Path
from PIL import Image

def generate_thumbnails(base_dir, thumbnail_width=400, force=False):
    """
    Generate thumbnails for all images in metadata.

    Args:
        base_dir: Base directory containing images
        thumbnail_width: Target width for thumbnails
        force: Regenerate even if thumbnail exists
    """

    # Load metadata
    metadata_path = Path(base_dir) / 'viewer' / 'image_metadata.json'
    if not metadata_path.exists():
        print("Metadata file not found. Run image_scanner.py first.")
        return

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    thumbnail_dir = Path(base_dir) / 'viewer' / 'static' / 'thumbnails'
    thumbnail_dir.mkdir(parents=True, exist_ok=True)

    image_dir = Path(base_dir)

    total_images = 0
    generated = 0
    skipped = 0

    for section in metadata['sections']:
        for img_info in section['images']:
            total_images += 1

            # Source image path
            source_path = image_dir / img_info['filename']

            if not source_path.exists():
                print(f"Warning: Source image not found: {source_path}")
                continue

            # Thumbnail path
            thumb_path = thumbnail_dir / f"{source_path.stem}_thumb.png"

            # Always update dimensions from source image
            try:
                with Image.open(source_path) as img:
                    img_info['dimensions'] = [img.width, img.height]
            except Exception as e:
                print(f"Warning: Could not read dimensions from {source_path.name}: {e}")

            # Skip thumbnail generation if exists and not forcing
            if thumb_path.exists() and not force:
                skipped += 1
                continue

            try:
                # Open and resize image
                with Image.open(source_path) as img:
                    # Calculate thumbnail size maintaining aspect ratio
                    aspect_ratio = img.height / img.width
                    thumb_height = int(thumbnail_width * aspect_ratio)

                    # Resize
                    thumbnail = img.resize((thumbnail_width, thumb_height), Image.Resampling.LANCZOS)

                    # Save as PNG
                    thumbnail.save(thumb_path, 'PNG', optimize=True)

                    generated += 1
                    print(f"Generated: {thumb_path.name}")

            except Exception as e:
                print(f"Error generating thumbnail for {source_path.name}: {e}")

    # Update metadata with dimensions
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nThumbnail generation complete:")
    print(f"  Total images: {total_images}")
    print(f"  Generated: {generated}")
    print(f"  Skipped (already exist): {skipped}")

if __name__ == '__main__':
    # Run from viewer directory
    base_dir = Path(__file__).parent.parent.parent
    generate_thumbnails(base_dir, thumbnail_width=400)
