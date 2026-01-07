import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from skimage.morphology import skeletonize

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("LONG ARCING LINE DETECTION (REVISED APPROACH)")
print("="*80)

# Get image properties
h, w = img_original.shape
center_y, center_x = h // 2, w // 2

print(f"Image size: {w}x{h}")
print(f"Center point: ({center_x}, {center_y})")

# ===== CREATE RADIAL ANGULAR INTERPOLATION =====
print("\n" + "="*80)
print("STEP 1: Creating Radial Angular Interpolation")
print("="*80)

y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

threshold = 15
radial_interp = img_original.copy()
max_radius = int(np.sqrt(center_x**2 + center_y**2))

for radius in range(0, max_radius, 1):
    radius_mask = (r >= radius - 0.5) & (r < radius + 0.5)
    if not np.any(radius_mask):
        continue

    angles = theta[radius_mask].flatten()
    values = img_original[radius_mask].flatten()
    dark_spots = values < threshold

    if not np.any(dark_spots):
        continue

    good_angles = angles[~dark_spots]
    good_values = values[~dark_spots]

    if len(good_angles) < 3:
        continue

    extended_angles = np.concatenate([good_angles - 2*np.pi, good_angles, good_angles + 2*np.pi])
    extended_values = np.tile(good_values, 3)
    sort_idx = np.argsort(extended_angles)
    extended_angles = extended_angles[sort_idx]
    extended_values = extended_values[sort_idx]

    interpolated = np.interp(angles, extended_angles, extended_values)
    values[dark_spots] = interpolated[dark_spots]
    radial_interp[radius_mask] = values.reshape(radius_mask[radius_mask].shape)

img_radial_interp = radial_interp
print("Radial angular interpolation complete")

# ===== NEW DETECTION ALGORITHM FOR LONG ARCS =====
print("\n" + "="*80)
print("STEP 2: Long Arc Detection Algorithm")
print("="*80)

def detect_long_arcs(image, image_name, min_arc_length=300):
    """
    Detect long, continuous arcing lines (not small blobs).

    Strategy:
    1. Enhance the image to make lines stand out
    2. Detect edges
    3. Use morphological closing to connect nearby edges into continuous curves
    4. Find contours and filter by LONG length (300+ pixels)
    5. Filter out radial artifacts
    6. Keep only smooth, long arcs
    """

    print(f"\nProcessing: {image_name}")
    print("-" * 60)

    # === STAGE 1: Enhancement ===
    print("Stage 1: Image enhancement...")

    # Strong CLAHE for local contrast
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)

    # Bilateral filter to smooth while preserving edges
    smoothed = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # === STAGE 2: Ridge/Line Enhancement ===
    print("Stage 2: Ridge enhancement...")

    # Enhance bright ridges (lines appear as bright features)
    # Use top-hat to isolate bright structures
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    tophat = cv2.morphologyEx(smoothed, cv2.MORPH_TOPHAT, kernel_tophat)

    # Combine with enhanced image
    ridge_enhanced = cv2.add(smoothed, tophat)

    # === STAGE 3: Edge Detection ===
    print("Stage 3: Edge detection...")

    # Use adaptive thresholding for better edge detection
    edges = cv2.Canny(ridge_enhanced, 20, 80)

    # === STAGE 4: Morphological Closing to Connect Edges ===
    print("Stage 4: Connecting edge fragments into continuous curves...")

    # Use elongated kernels to connect nearby edges
    # This helps bridge small gaps in the arcing lines
    kernel_line = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_line, iterations=2)

    # Dilate slightly to merge very close edges
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges_connected = cv2.dilate(edges_closed, kernel_dilate, iterations=1)

    # === STAGE 5: Find Contours ===
    print("Stage 5: Finding contours...")

    contours, hierarchy = cv2.findContours(edges_connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    print(f"Total contours found: {len(contours)}")

    # === STAGE 6: Aggressive Filtering for Long Arcs ===
    print("Stage 6: Filtering for long, smooth arcs...")

    detected_arcs = []
    stats = {
        'total_contours': len(contours),
        'filtered_short': 0,
        'filtered_radial': 0,
        'filtered_not_smooth': 0,
        'filtered_low_brightness': 0,
        'accepted': 0
    }

    # Thresholds - MUCH MORE STRICT
    MIN_ARC_LENGTH = min_arc_length  # Much longer minimum
    MAX_RADIAL_ALIGNMENT = 20  # Degrees - stricter
    MIN_BRIGHTNESS = 50  # Higher brightness threshold
    MAX_WIDTH_TO_LENGTH_RATIO = 0.15  # Filter out blobs (width << length for lines)

    for contour in contours:
        # Filter 1: Minimum length (VERY STRICT)
        arc_length = cv2.arcLength(contour, False)
        if arc_length < MIN_ARC_LENGTH:
            stats['filtered_short'] += 1
            continue

        # Filter 2: Check aspect ratio (length vs width)
        # Long lines should be thin relative to their length
        # Get bounding rectangle
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if width == 0 or height == 0:
            stats['filtered_not_smooth'] += 1
            continue

        # Width is the smaller dimension
        line_width = min(width, height)
        line_length = max(width, height)

        if line_length > 0:
            width_to_length = line_width / line_length
            if width_to_length > MAX_WIDTH_TO_LENGTH_RATIO:
                stats['filtered_not_smooth'] += 1  # It's a blob, not a line
                continue

        # Filter 3: Radial artifact check
        # Sample points along contour and check if it follows radial pattern
        num_samples = min(30, len(contour))
        sample_indices = np.linspace(0, len(contour)-1, num_samples, dtype=int)
        sampled_points = contour[sample_indices].reshape(-1, 2)

        # Calculate angles from center
        angles_from_center = np.arctan2(
            sampled_points[:, 1] - center_y,
            sampled_points[:, 0] - center_x
        )

        # Calculate contour directions
        if len(sampled_points) > 2:
            contour_directions = []
            for i in range(1, len(sampled_points)-1):
                p_prev = sampled_points[i-1]
                p_next = sampled_points[i+1]
                direction = np.arctan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
                contour_directions.append(direction)

            contour_directions = np.array(contour_directions)
            radial_directions = angles_from_center[1:-1]

            # Angular difference
            angle_diff = np.abs(contour_directions - radial_directions)
            angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
            angle_diff_degrees = np.degrees(angle_diff)

            # Check how much the curve aligns with radial direction
            # For arcing lines, they should be mostly perpendicular or diagonal to radial
            radial_alignment = np.sum(angle_diff_degrees < MAX_RADIAL_ALIGNMENT) / len(angle_diff_degrees)

            if radial_alignment > 0.5:  # More than 50% aligned with radial
                stats['filtered_radial'] += 1
                continue

        # Filter 4: Brightness check
        mask = np.zeros_like(image)
        cv2.drawContours(mask, [contour], -1, 255, thickness=3)
        contour_pixels = image[mask > 0]

        if len(contour_pixels) > 0:
            avg_brightness = np.mean(contour_pixels)
            if avg_brightness < MIN_BRIGHTNESS:
                stats['filtered_low_brightness'] += 1
                continue
        else:
            stats['filtered_low_brightness'] += 1
            continue

        # Filter 5: Smoothness check using curvature
        # Fit polynomial to check smoothness
        if len(contour) > 10:
            # Approximate the contour
            epsilon = 0.005 * arc_length  # Very small epsilon for smooth curves
            approx = cv2.approxPolyDP(contour, epsilon, False)

            # Smooth curves should not reduce much with approximation
            if len(approx) < 5:  # Too simple after approximation
                stats['filtered_not_smooth'] += 1
                continue

        # PASSED ALL FILTERS - This is a long arc!
        detected_arcs.append(contour)
        stats['accepted'] += 1

    print(f"Detection results:")
    print(f"  - Filtered (too short, <{MIN_ARC_LENGTH}px): {stats['filtered_short']}")
    print(f"  - Filtered (radial artifact): {stats['filtered_radial']}")
    print(f"  - Filtered (not smooth/blob): {stats['filtered_not_smooth']}")
    print(f"  - Filtered (low brightness): {stats['filtered_low_brightness']}")
    print(f"  - ACCEPTED LONG ARCS: {stats['accepted']}")

    return detected_arcs, stats, edges, edges_connected, ridge_enhanced

# ===== APPLY DETECTION =====
print("\n" + "="*80)
print("STEP 3: Detecting Long Arcs in Both Images")
print("="*80)

arcs_original, stats_orig, edges_orig, connected_orig, enhanced_orig = detect_long_arcs(
    img_original, "Original Image", min_arc_length=300
)

arcs_interp, stats_interp, edges_interp, connected_interp, enhanced_interp = detect_long_arcs(
    img_radial_interp, "Radial Angular Interpolation", min_arc_length=300
)

# ===== CREATE OVERLAYS =====
print("\n" + "="*80)
print("STEP 4: Creating Overlay Visualizations")
print("="*80)

def create_overlay(image, detected_arcs, transparency=0.15):
    """Create overlay with detected arcs at specified transparency."""
    # Create RGB version
    img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Dim the background
    dimmed = (img_rgb * (1 - transparency)).astype(np.uint8)

    # Create overlay with detected arcs
    overlay = dimmed.copy()

    # Draw each arc in a bright color
    for i, arc in enumerate(detected_arcs):
        # Use different colors for different arcs
        if i % 3 == 0:
            color = (0, 255, 255)  # Cyan
        elif i % 3 == 1:
            color = (255, 0, 255)  # Magenta
        else:
            color = (0, 255, 0)    # Green

        cv2.drawContours(overlay, [arc], -1, color, thickness=4)

    return overlay

overlay_original = create_overlay(img_original, arcs_original, transparency=0.15)
overlay_interp = create_overlay(img_radial_interp, arcs_interp, transparency=0.15)

print(f"Created overlays with {len(arcs_original)} and {len(arcs_interp)} detected arcs")

# ===== VISUALIZATION =====
print("\n" + "="*80)
print("STEP 5: Creating Comprehensive Visualization")
print("="*80)

fig = plt.figure(figsize=(24, 16))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.25)

# Row 1: Original
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img_original, cmap='gray')
ax1.set_title('Original Image', fontsize=14, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(enhanced_orig, cmap='gray')
ax2.set_title('Ridge Enhanced', fontsize=14, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(connected_orig, cmap='gray')
ax3.set_title('Connected Edges', fontsize=14, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(overlay_original)
ax4.set_title(f'Detected Arcs: {len(arcs_original)}\n(15% transparency)', fontsize=14, fontweight='bold')
ax4.axis('off')

# Row 2: Interpolated
ax5 = fig.add_subplot(gs[1, 0])
ax5.imshow(img_radial_interp, cmap='gray')
ax5.set_title('Radial Angular Interpolation', fontsize=14, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(enhanced_interp, cmap='gray')
ax6.set_title('Ridge Enhanced', fontsize=14, fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[1, 2])
ax7.imshow(connected_interp, cmap='gray')
ax7.set_title('Connected Edges', fontsize=14, fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[1, 3])
ax8.imshow(overlay_interp)
ax8.set_title(f'Detected Arcs: {len(arcs_interp)}\n(15% transparency)', fontsize=14, fontweight='bold')
ax8.axis('off')

# Row 3: Statistics
ax9 = fig.add_subplot(gs[2, :2])
categories = ['Total\nContours', 'Too Short\n(<300px)', 'Radial\nArtifact', 'Not Smooth\n/Blob', 'Low\nBrightness', 'ACCEPTED\nARCS']
orig_values = [
    stats_orig['total_contours'],
    stats_orig['filtered_short'],
    stats_orig['filtered_radial'],
    stats_orig['filtered_not_smooth'],
    stats_orig['filtered_low_brightness'],
    stats_orig['accepted']
]
interp_values = [
    stats_interp['total_contours'],
    stats_interp['filtered_short'],
    stats_interp['filtered_radial'],
    stats_interp['filtered_not_smooth'],
    stats_interp['filtered_low_brightness'],
    stats_interp['accepted']
]

x = np.arange(len(categories))
width = 0.35

bars1 = ax9.bar(x - width/2, orig_values, width, label='Original', color='#1f77b4', alpha=0.8)
bars2 = ax9.bar(x + width/2, interp_values, width, label='Radial Interp', color='#ff7f0e', alpha=0.8)

ax9.set_xlabel('Filter Category', fontsize=12, fontweight='bold')
ax9.set_ylabel('Count', fontsize=12, fontweight='bold')
ax9.set_title('Detection Statistics - Long Arc Filtering', fontsize=14, fontweight='bold')
ax9.set_xticks(x)
ax9.set_xticklabels(categories, fontsize=10)
ax9.legend(fontsize=11)
ax9.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax9.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=9)

# Summary text
ax10 = fig.add_subplot(gs[2, 2:])
summary_text = f"""
LONG ARC DETECTION SUMMARY

Original Image:
  • Long arcs detected: {stats_orig['accepted']}
  • Min arc length: 300 pixels
  • Radial artifacts filtered: {stats_orig['filtered_radial']}

Radial Angular Interpolation:
  • Long arcs detected: {stats_interp['accepted']}
  • Min arc length: 300 pixels
  • Radial artifacts filtered: {stats_interp['filtered_radial']}

Key Improvements:
  ✓ Minimum arc length: 300px (not 50px)
  ✓ Width/length ratio filter (removes blobs)
  ✓ Morphological closing (connects fragments)
  ✓ Ridge enhancement (highlights lines)
  ✓ Stricter smoothness requirements

Color Coding in Overlay:
  • Cyan: Arc 1, 4, 7...
  • Magenta: Arc 2, 5, 8...
  • Green: Arc 3, 6, 9...

Note: Only long, smooth, arcing lines are detected.
Small blobs and radial artifacts are filtered out.
"""

ax10.text(0.05, 0.95, summary_text, transform=ax10.transAxes,
         fontsize=11, verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
ax10.axis('off')

fig.suptitle('Long Arcing Line Detection - Revised Algorithm',
             fontsize=18, fontweight='bold', y=0.995)

# Save outputs
output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\long_arc_detection_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved visualization to: {output_path}")

# Save individual overlays
overlay_orig_path = output_path.replace('.png', '_original_overlay.png')
overlay_interp_path = output_path.replace('.png', '_interpolated_overlay.png')

cv2.imwrite(overlay_orig_path, cv2.cvtColor(overlay_original, cv2.COLOR_RGB2BGR))
cv2.imwrite(overlay_interp_path, cv2.cvtColor(overlay_interp, cv2.COLOR_RGB2BGR))

print(f"Saved original overlay to: {overlay_orig_path}")
print(f"Saved interpolated overlay to: {overlay_interp_path}")

plt.close()

print("\n" + "="*80)
print("LONG ARC DETECTION COMPLETE")
print("="*80)
print(f"\nFinal Results:")
print(f"  Original: {stats_orig['accepted']} long arcs (min 300px)")
print(f"  Interpolated: {stats_interp['accepted']} long arcs (min 300px)")
print(f"  Total filtered out: {stats_orig['total_contours'] - stats_orig['accepted']} (original)")
