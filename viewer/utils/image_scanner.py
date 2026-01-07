import os
import json
from datetime import datetime
from pathlib import Path
import re

def scan_images(base_dir, output_json="image_metadata.json"):
    """
    Scan directory for image processing outputs and organize into sections.
    """

    sections = []

    # Define processing runs based on filename patterns
    patterns = {
        'ridge_optimization': {
            'pattern': r'opt_step.*\.png',
            'title': 'Ridge Detection Optimization',
            'description': 'Parameter optimization: Testing sigma variations (3.5, 4.0, 4.5) and threshold percentiles (96%, 97%, 98%)'
        },
        'mussel_rope_steps_streamlined': {
            'pattern': r'step1\.5_angular_reordering\.png|step[1-6]_.*\.png',
            'title': 'Rope Detection - Streamlined Pipeline with Angular Reordering',
            'description': 'NEW! Optimized pipeline: raw data → angular reordering (reunites split features) → gap filling → Frangi → direct tight catenary fitting (50 ropes detected)',
            'priority': 1
        },
        'mussel_rope_steps': {
            'pattern': r'step\d+_.*\.png',
            'title': 'Rope Detection - Step by Step Breakdown (Legacy)',
            'description': 'Individual processing stages: raw data → gap filling → Frangi → threshold → DBSCAN → RANSAC → final detection',
            'priority': 2
        },
        'mussel_rope_detection': {
            'pattern': r'mussel_rope_detection.*\.png',
            'title': 'Mussel Farm Rope Detection',
            'description': 'Frangi filter + RANSAC catenary fitting - Automated rope detection'
        },
        'polar_with_reference': {
            'pattern': r'polar_with_reference.*\.png',
            'title': 'Polar Data with Radial Reference',
            'description': 'Gap-filled polar data with radial PNG images below for comparison'
        },
        'polar_gap_filled_rotated': {
            'pattern': r'polar_gap_filled_rotated.*\.png',
            'title': 'Gap-Filled Polar Data (Rotated View)',
            'description': 'Continuous scan view with blind spot at edge - includes JPG reference'
        },
        'polar_gap_filled_sidebyside': {
            'pattern': r'polar_gap_filled_sidebyside.*\.png',
            'title': 'Gap-Filled Polar Data Side-by-Side',
            'description': 'SCAN02 vs SCAN04 after radial interpolation - X: Angle, Y: Range'
        },
        'polar_gap_filling': {
            'pattern': r'polar_gap_filling.*\.png',
            'title': 'Polar Data Gap Filling Comparison',
            'description': 'Radial interpolation gap filling - SCAN02 vs SCAN04 with corrected axes'
        },
        'polar_data_comparison': {
            'pattern': r'polar_data_scan.*\.png',
            'title': 'Polar Data Comparison: SCAN02 vs SCAN04',
            'description': 'Side-by-side raw polar data comparison (10-20m vs 40-80m)'
        },
        'polar_ridge': {
            'pattern': r'polar_ridge.*\.png',
            'title': 'Polar Ridge Detection (Raw Data)',
            'description': 'Processing raw sonar NPZ data in native polar coordinates'
        },
        'raw_sonar': {
            'pattern': r'raw_sonar.*\.png',
            'title': 'Raw Sonar Data Analysis',
            'description': 'NPZ file inspection and polar data statistics'
        },
        'ridge_artifact': {
            'pattern': r'ridge_artifact.*\.png',
            'title': 'Ridge Artifact Filtering',
            'description': 'Removing radial lines and concentric rings from detected ridges'
        },
        'ridge_tracing': {
            'pattern': r'ridge_tracing.*\.png',
            'title': 'Ridge Tracing with Smoothness Constraints',
            'description': 'Dynamic programming path following with curvature filtering'
        },
        'frangi_ridge': {
            'pattern': r'frangi.*\.png',
            'title': 'Frangi Multi-Scale Ridge Detection',
            'description': 'Hessian-based vesselness filtering for tubular structures'
        },
        'radial_interp_clahe': {
            'pattern': r'radial_interp_clahe.*\.png',
            'title': 'Radial Interpolation + CLAHE',
            'description': 'Adaptive contrast enhancement handling near-field to far-field brightness variation'
        },
        'curve_fitting': {
            'pattern': r'curve_fitting.*\.png',
            'title': 'Curve Fitting Arc Detection',
            'description': 'Spline fitting through clustered ridge fragments'
        },
        'ridge_detection_threshold': {
            'pattern': r'ridge_detection_threshold.*\.png',
            'title': 'Ridge Detection - Threshold Comparison',
            'description': 'Testing different percentile thresholds (95-98%)'
        },
        'ridge_detection': {
            'pattern': r'ridge_detection_output.*\.png',
            'title': 'Ridge Detection - Simple Approach',
            'description': 'Thresholding + Skeletonization'
        },
        'arc_segment': {
            'pattern': r'arc_segment.*\.png',
            'title': 'Arc Detection via Segment Linking',
            'description': 'Hough lines + segment connection'
        },
        'long_arc': {
            'pattern': r'long_arc.*\.png',
            'title': 'Long Arc Detection',
            'description': 'Filtering for continuous long curves (300+ px)'
        },
        'filter_ranking': {
            'pattern': r'filter_ranking.*\.png',
            'title': 'Filter Performance Ranking',
            'description': 'Evaluating filters for linear feature enhancement'
        },
        'linear_feature': {
            'pattern': r'linear_feature.*\.png',
            'title': 'Linear Feature Analysis',
            'description': 'Analyzing bottom-right region characteristics'
        },
        'inpainting': {
            'pattern': r'inpainting.*\.png',
            'title': 'Inpainting Methods Comparison',
            'description': 'Filling black streaks with various techniques'
        },
        'filter_comparison': {
            'pattern': r'filter_comparison.*\.png',
            'title': 'Filter Effects Comparison',
            'description': 'Contrast enhancement, noise reduction, morphological filters'
        }
    }

    # Scan for images
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg']:
        image_files.extend(Path(base_dir).glob(f'*{ext}'))

    print(f"Found {len(image_files)} images in {base_dir}")

    # Group images by pattern
    grouped = {}
    unmatched = []

    for img_path in image_files:
        filename = img_path.name
        matched = False

        for key, info in patterns.items():
            if re.match(info['pattern'], filename):
                if key not in grouped:
                    grouped[key] = []
                grouped[key].append(img_path)
                matched = True
                break

        if not matched:
            unmatched.append(img_path)

    # Create sections
    section_id = 0
    for key, info in patterns.items():
        if key not in grouped:
            continue

        images = grouped[key]
        if not images:
            continue

        # Get most recent modification time
        timestamps = [img.stat().st_mtime for img in images]
        latest_time = max(timestamps)
        timestamp_str = datetime.fromtimestamp(latest_time).isoformat()

        section = {
            'id': f"{key}_{int(latest_time)}",
            'title': info['title'],
            'description': info['description'],
            'timestamp': timestamp_str,
            'script_name': f"{key}.py",
            'collapsed': False,
            'images': []
        }

        # Add images to section
        for img_path in sorted(images, key=lambda x: x.name):
            # Generate label from filename
            label = img_path.stem.replace('_', ' ').title()
            label = label.replace('Output', '').replace('Comparison', '').strip()

            # Get file info
            stat = img_path.stat()

            image_info = {
                'id': f"img_{section_id}_{len(section['images'])}",
                'filename': img_path.name,
                'path': f"images/{img_path.name}",
                'thumbnail': f"thumbnails/{img_path.stem}_thumb.png",
                'label': label,
                'description': '',
                'dimensions': [0, 0],  # Will be filled by thumbnail generator
                'filesize': stat.st_size,
                'filters_applied': [],
                'metadata': {}
            }

            section['images'].append(image_info)

        sections.append(section)
        section_id += 1

    # Sort sections by timestamp (newest first)
    sections.sort(key=lambda x: x['timestamp'], reverse=True)

    # Create metadata structure
    metadata = {
        'sections': sections,
        'last_updated': datetime.now().isoformat(),
        'total_images': sum(len(s['images']) for s in sections)
    }

    # Save to JSON
    output_path = Path(base_dir) / 'viewer' / output_json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved metadata to {output_path}")
    print(f"Total sections: {len(sections)}")
    print(f"Total images: {metadata['total_images']}")

    # Print unmatched files
    if unmatched:
        print(f"\nUnmatched files ({len(unmatched)}):")
        for img in unmatched[:5]:
            print(f"  - {img.name}")
        if len(unmatched) > 5:
            print(f"  ... and {len(unmatched) - 5} more")

    return metadata

if __name__ == '__main__':
    # Run from viewer/utils directory
    # Base dir is the parent of viewer (where images are)
    base_dir = Path(__file__).parent.parent.parent
    print(f"Base directory: {base_dir}")
    scan_images(base_dir)
