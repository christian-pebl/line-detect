import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("CURVED LINE DETECTION FOR HYPERBOLIC FEATURES")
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

# Convert to polar coordinates
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

# Radial interpolation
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

    # Circular interpolation with wrap-around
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

# ===== CURVED LINE DETECTION FUNCTION =====
print("\n" + "="*80)
print("STEP 2: Defining Curved Line Detection Algorithm")
print("="*80)

def detect_curved_lines(image, image_name, debug=False):
    """
    Detect curved/hyperbolic lines while filtering out radial artifacts.

    Parameters:
    - image: grayscale image
    - image_name: name for reporting
    - debug: if True, print detailed debug info

    Returns:
    - detected_lines: list of contours representing curved lines
    - stats: dictionary of detection statistics
    """

    print(f"\nProcessing: {image_name}")
    print("-" * 60)

    # Pre-processing for better curve detection
    # Apply CLAHE for contrast
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    enhanced = clahe.apply(image)

    # Bilateral filter to reduce noise while preserving edges
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Edge detection
    edges = cv2.Canny(denoised, 30, 100)

    # Dilate slightly to connect nearby edge pixels (helps with continuous curves)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)

    # Find contours (these represent potential curved lines)
    contours, hierarchy = cv2.findContours(edges_dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    print(f"Total contours found: {len(contours)}")

    # Filter contours
    detected_lines = []
    stats = {
        'total_contours': len(contours),
        'filtered_short': 0,
        'filtered_radial': 0,
        'filtered_low_brightness': 0,
        'filtered_jagged': 0,
        'accepted': 0
    }

    # Thresholds
    MIN_CONTOUR_LENGTH = 50  # Minimum arc length in pixels
    MAX_RADIAL_ALIGNMENT = 25  # Maximum degrees alignment with radial direction
    MIN_BRIGHTNESS = 40  # Minimum average brightness along contour
    MAX_CURVATURE_VARIANCE = 0.3  # Maximum variance in curvature (smoothness)

    for contour in contours:
        # Filter 1: Minimum length
        arc_length = cv2.arcLength(contour, False)
        if arc_length < MIN_CONTOUR_LENGTH:
            stats['filtered_short'] += 1
            continue

        # Filter 2: Check if contour is radial (emanating from center)
        # Sample points along the contour
        num_samples = min(20, len(contour))
        sample_indices = np.linspace(0, len(contour)-1, num_samples, dtype=int)
        sampled_points = contour[sample_indices].reshape(-1, 2)

        # Calculate the angle from center for each point
        angles_from_center = np.arctan2(
            sampled_points[:, 1] - center_y,
            sampled_points[:, 0] - center_x
        )

        # Calculate the direction of the contour at each point
        # Direction = vector from previous to next point
        contour_directions = []
        for i in range(1, len(sampled_points)-1):
            p_prev = sampled_points[i-1]
            p_next = sampled_points[i+1]
            direction = np.arctan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
            contour_directions.append(direction)

        if len(contour_directions) > 0:
            contour_directions = np.array(contour_directions)

            # Compare contour direction with radial direction
            # If contour follows radial lines, the difference should be close to 0 or 180
            radial_directions = angles_from_center[1:-1]  # Match length with contour_directions

            # Calculate angular difference
            angle_diff = np.abs(contour_directions - radial_directions)
            # Normalize to 0-180 range
            angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
            angle_diff_degrees = np.degrees(angle_diff)

            # If the contour mostly follows radial direction, filter it out
            radial_alignment = np.sum(angle_diff_degrees < MAX_RADIAL_ALIGNMENT) / len(angle_diff_degrees)

            if radial_alignment > 0.6:  # More than 60% aligned with radial
                stats['filtered_radial'] += 1
                continue

        # Filter 3: Check brightness along contour
        # Create a mask for this contour
        mask = np.zeros_like(image)
        cv2.drawContours(mask, [contour], -1, 255, thickness=2)

        # Get pixels along the contour
        contour_pixels = image[mask > 0]

        if len(contour_pixels) > 0:
            avg_brightness = np.mean(contour_pixels)

            if avg_brightness < MIN_BRIGHTNESS:
                stats['filtered_low_brightness'] += 1
                continue
        else:
            stats['filtered_low_brightness'] += 1
            continue

        # Filter 4: Check smoothness (curved lines should be smooth, not jagged)
        # Use contour approximation to measure smoothness
        epsilon = 0.01 * arc_length
        approx = cv2.approxPolyDP(contour, epsilon, False)

        # Smooth curves should not reduce much with approximation
        smoothness_ratio = len(approx) / len(contour)

        # Very jagged lines will have high point count even after approximation
        if smoothness_ratio > MAX_CURVATURE_VARIANCE and len(approx) > 20:
            stats['filtered_jagged'] += 1
            continue

        # Passed all filters - this is a valid curved line
        detected_lines.append(contour)
        stats['accepted'] += 1

    print(f"Detection results:")
    print(f"  - Filtered (too short): {stats['filtered_short']}")
    print(f"  - Filtered (radial artifact): {stats['filtered_radial']}")
    print(f"  - Filtered (low brightness): {stats['filtered_low_brightness']}")
    print(f"  - Filtered (jagged/noisy): {stats['filtered_jagged']}")
    print(f"  - ACCEPTED: {stats['accepted']}")

    return detected_lines, stats, edges

# ===== APPLY DETECTION TO BOTH IMAGES =====
print("\n" + "="*80)
print("STEP 3: Detecting Curved Lines")
print("="*80)

lines_original, stats_original, edges_original = detect_curved_lines(
    img_original,
    "Original Image"
)

lines_interp, stats_interp, edges_interp = detect_curved_lines(
    img_radial_interp,
    "Radial Angular Interpolation"
)

# ===== CREATE OVERLAYS =====
print("\n" + "="*80)
print("STEP 4: Creating Overlay Visualizations")
print("="*80)

def create_overlay(image, detected_lines, transparency=0.15):
    """Create overlay with detected lines at specified transparency."""
    # Create RGB version of grayscale image
    img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Create overlay with detected lines
    overlay = img_rgb.copy()

    # Draw detected lines in bright colors
    for line in detected_lines:
        # Use cyan color (stands out against grayscale)
        cv2.drawContours(overlay, [line], -1, (0, 255, 255), thickness=3)

    # Blend: mostly original image (85%) + overlay (15%)
    # Alpha blending: result = image * (1 - alpha) + overlay * alpha
    # But we want lines visible, so invert the logic:
    # Show full intensity lines on dimmed background

    # Dim the original image
    dimmed = (img_rgb * (1 - transparency)).astype(np.uint8)

    # Create line mask
    line_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(line_mask, detected_lines, -1, 255, thickness=3)

    # Expand mask to 3 channels
    line_mask_3ch = cv2.cvtColor(line_mask, cv2.COLOR_GRAY2RGB)

    # Where there are lines, use bright overlay color
    result = np.where(line_mask_3ch > 0, overlay, dimmed)

    return result.astype(np.uint8), line_mask

overlay_original, mask_original = create_overlay(img_original, lines_original, transparency=0.15)
overlay_interp, mask_interp = create_overlay(img_radial_interp, lines_interp, transparency=0.15)

print(f"Created overlays with {len(lines_original)} and {len(lines_interp)} detected lines")

# ===== CREATE COMPREHENSIVE VISUALIZATION =====
print("\n" + "="*80)
print("STEP 5: Creating Comparison Visualization")
print("="*80)

fig = plt.figure(figsize=(24, 16))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.25)

# Row 1: Original image processing
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img_original, cmap='gray')
ax1.set_title('Original Image', fontsize=14, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(edges_original, cmap='gray')
ax2.set_title(f'Edge Detection\n(Original)', fontsize=14, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
lines_only_original = np.zeros_like(img_original)
cv2.drawContours(lines_only_original, lines_original, -1, 255, thickness=2)
ax3.imshow(lines_only_original, cmap='hot')
ax3.set_title(f'Detected Curves Only\n({len(lines_original)} curves)', fontsize=14, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(overlay_original)
ax4.set_title('Final Overlay (Original)\n15% Transparency', fontsize=14, fontweight='bold')
ax4.axis('off')

# Row 2: Radial interpolation processing
ax5 = fig.add_subplot(gs[1, 0])
ax5.imshow(img_radial_interp, cmap='gray')
ax5.set_title('Radial Angular Interpolation', fontsize=14, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(edges_interp, cmap='gray')
ax6.set_title(f'Edge Detection\n(Interpolated)', fontsize=14, fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[1, 2])
lines_only_interp = np.zeros_like(img_radial_interp)
cv2.drawContours(lines_only_interp, lines_interp, -1, 255, thickness=2)
ax7.imshow(lines_only_interp, cmap='hot')
ax7.set_title(f'Detected Curves Only\n({len(lines_interp)} curves)', fontsize=14, fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[1, 3])
ax8.imshow(overlay_interp)
ax8.set_title('Final Overlay (Interpolated)\n15% Transparency', fontsize=14, fontweight='bold')
ax8.axis('off')

# Row 3: Statistics and comparison
ax9 = fig.add_subplot(gs[2, :2])
categories = ['Total\nContours', 'Too Short', 'Radial\nArtifact', 'Low\nBrightness', 'Jagged', 'ACCEPTED']
original_values = [
    stats_original['total_contours'],
    stats_original['filtered_short'],
    stats_original['filtered_radial'],
    stats_original['filtered_low_brightness'],
    stats_original['filtered_jagged'],
    stats_original['accepted']
]
interp_values = [
    stats_interp['total_contours'],
    stats_interp['filtered_short'],
    stats_interp['filtered_radial'],
    stats_interp['filtered_low_brightness'],
    stats_interp['filtered_jagged'],
    stats_interp['accepted']
]

x = np.arange(len(categories))
width = 0.35

bars1 = ax9.bar(x - width/2, original_values, width, label='Original', color='#1f77b4', alpha=0.8)
bars2 = ax9.bar(x + width/2, interp_values, width, label='Radial Interp', color='#ff7f0e', alpha=0.8)

ax9.set_xlabel('Filter Category', fontsize=12, fontweight='bold')
ax9.set_ylabel('Count', fontsize=12, fontweight='bold')
ax9.set_title('Detection Statistics Comparison', fontsize=14, fontweight='bold')
ax9.set_xticks(x)
ax9.set_xticklabels(categories)
ax9.legend(fontsize=11)
ax9.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax9.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=9)

# Side-by-side comparison
ax10 = fig.add_subplot(gs[2, 2:])
comparison_text = f"""
DETECTION SUMMARY

Original Image:
  • Total contours detected: {stats_original['total_contours']}
  • Filtered as radial artifacts: {stats_original['filtered_radial']}
  • Accepted curved lines: {stats_original['accepted']}
  • Acceptance rate: {stats_original['accepted']/max(stats_original['total_contours'],1)*100:.1f}%

Radial Angular Interpolation:
  • Total contours detected: {stats_interp['total_contours']}
  • Filtered as radial artifacts: {stats_interp['filtered_radial']}
  • Accepted curved lines: {stats_interp['accepted']}
  • Acceptance rate: {stats_interp['accepted']/max(stats_interp['total_contours'],1)*100:.1f}%

Key Filters Applied:
  ✓ Minimum arc length: 50 pixels
  ✓ Maximum radial alignment: 25°
  ✓ Minimum brightness: 40/255
  ✓ Smoothness check: enabled

Note: Cyan curves in overlay represent detected
hyperbolic/curved features, excluding radial artifacts
from the acoustic scan pattern.
"""

ax10.text(0.05, 0.95, comparison_text, transform=ax10.transAxes,
         fontsize=11, verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
ax10.axis('off')

fig.suptitle('Hyperbolic Curved Line Detection - Acoustic Scan Analysis',
             fontsize=18, fontweight='bold', y=0.995)

# Save outputs
output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\curved_line_detection_output.png"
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
print("CURVED LINE DETECTION COMPLETE")
print("="*80)
print(f"\nFinal Results:")
print(f"  Original image: {stats_original['accepted']} curved lines detected")
print(f"  Interpolated image: {stats_interp['accepted']} curved lines detected")
print(f"  Radial artifacts filtered: {stats_original['filtered_radial']} (original), {stats_interp['filtered_radial']} (interp)")
