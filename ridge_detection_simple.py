import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.morphology import skeletonize, remove_small_objects
from skimage import measure

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("SIMPLE RIDGE DETECTION APPROACH")
print("="*80)

h, w = img_original.shape
center_y, center_x = h // 2, w // 2

# Create radial interpolation
print("\nCreating radial interpolation...")
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

threshold_black = 15
radial_interp = img_original.copy()
max_radius = int(np.sqrt(center_x**2 + center_y**2))

for radius in range(0, max_radius, 1):
    radius_mask = (r >= radius - 0.5) & (r < radius + 0.5)
    if not np.any(radius_mask):
        continue
    angles = theta[radius_mask].flatten()
    values = img_original[radius_mask].flatten()
    dark_spots = values < threshold_black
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

#===== SIMPLE RIDGE DETECTION =====
def detect_bright_ridges(image, image_name, brightness_threshold_percentile=90, min_ridge_length=300):
    """
    Simple approach:
    1. Enhance contrast
    2. Threshold for bright features (top percentile)
    3. Clean up small blobs
    4. Skeletonize to get single-pixel ridges
    5. Find contours of skeleton
    6. Filter by length and non-radial orientation
    """

    print(f"\n{'='*80}")
    print(f"Processing: {image_name}")
    print('='*80)

    # Step 1: Enhancement
    print("Step 1: Enhancing image...")
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)

    # Step 2: Threshold for bright features
    print(f"Step 2: Thresholding (keeping top {100-brightness_threshold_percentile}%)...")
    threshold_value = np.percentile(enhanced, brightness_threshold_percentile)
    print(f"  Threshold value: {threshold_value:.1f}")

    binary = (enhanced > threshold_value).astype(np.uint8) * 255

    # Step 3: Morphological operations to clean up and connect
    print("Step 3: Morphological operations...")
    # Remove very small objects
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Close small gaps
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Step 4: Skeletonize
    print("Step 4: Skeletonizing...")
    binary_bool = binary > 0
    skeleton = skeletonize(binary_bool)
    skeleton_img = (skeleton * 255).astype(np.uint8)

    # Step 5: Find contours in skeleton
    print("Step 5: Finding skeleton contours...")
    contours, _ = cv2.findContours(skeleton_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    print(f"  Found {len(contours)} skeleton contours")

    # Step 6: Filter contours
    print(f"Step 6: Filtering contours (min length {min_ridge_length}px)...")

    detected_ridges = []
    stats = {
        'total_contours': len(contours),
        'too_short': 0,
        'radial': 0,
        'accepted': 0
    }

    for contour in contours:
        arc_length = cv2.arcLength(contour, False)

        # Filter by length
        if arc_length < min_ridge_length:
            stats['too_short'] += 1
            continue

        # Filter radial artifacts
        # Sample points and check orientation
        num_samples = min(20, len(contour))
        if len(contour) < 10:
            stats['too_short'] += 1
            continue

        sample_indices = np.linspace(0, len(contour)-1, num_samples, dtype=int)
        sampled_points = contour[sample_indices].reshape(-1, 2)

        # Calculate direction from center for each point
        angles_from_center = np.arctan2(
            sampled_points[:, 1] - center_y,
            sampled_points[:, 0] - center_x
        )

        # Calculate contour direction
        directions = []
        for i in range(1, len(sampled_points)-1):
            p_prev = sampled_points[i-1]
            p_next = sampled_points[i+1]
            direction = np.arctan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
            directions.append(direction)

        if len(directions) > 0:
            directions = np.array(directions)
            radial_dirs = angles_from_center[1:-1]

            angle_diffs = np.abs(directions - radial_dirs)
            angle_diffs = np.minimum(angle_diffs, 2*np.pi - angle_diffs)
            angle_diffs_deg = np.degrees(angle_diffs)

            # If mostly aligned with radial, skip
            radial_alignment = np.sum(angle_diffs_deg < 30) / len(angle_diffs_deg)

            if radial_alignment > 0.6:
                stats['radial'] += 1
                continue

        # Passed all filters
        detected_ridges.append(contour)
        stats['accepted'] += 1

    print(f"Results:")
    print(f"  - Too short: {stats['too_short']}")
    print(f"  - Radial artifacts: {stats['radial']}")
    print(f"  - ACCEPTED: {stats['accepted']}")

    return detected_ridges, stats, enhanced, binary, skeleton_img

# Apply detection
arcs_orig, stats_orig, enh_orig, binary_orig, skel_orig = detect_bright_ridges(
    img_original, "Original Image", brightness_threshold_percentile=90, min_ridge_length=300
)

arcs_interp, stats_interp, enh_interp, binary_interp, skel_interp = detect_bright_ridges(
    img_radial_interp, "Radial Angular Interpolation", brightness_threshold_percentile=90, min_ridge_length=300
)

# Create overlays
def create_overlay(image, ridges, transparency=0.15):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    dimmed = (img_rgb * (1 - transparency)).astype(np.uint8)
    overlay = dimmed.copy()

    colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0), (255, 128, 0)]

    for idx, ridge in enumerate(ridges):
        color = colors[idx % len(colors)]
        cv2.drawContours(overlay, [ridge], -1, color, thickness=3)

    return overlay

overlay_orig = create_overlay(img_original, arcs_orig, 0.15)
overlay_interp = create_overlay(img_radial_interp, arcs_interp, 0.15)

# Visualization
fig = plt.figure(figsize=(24, 16))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.25)

# Row 1: Original
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img_original, cmap='gray')
ax1.set_title('Original Image', fontsize=13, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(enh_orig, cmap='gray')
ax2.set_title('CLAHE Enhanced', fontsize=13, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(binary_orig, cmap='gray')
ax3.set_title(f'Bright Threshold (90th percentile)', fontsize=13, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(skel_orig, cmap='gray')
ax4.set_title('Skeleton', fontsize=13, fontweight='bold')
ax4.axis('off')

# Row 2: Interpolated
ax5 = fig.add_subplot(gs[1, 0])
ax5.imshow(img_radial_interp, cmap='gray')
ax5.set_title('Radial Interpolation', fontsize=13, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(enh_interp, cmap='gray')
ax6.set_title('CLAHE Enhanced', fontsize=13, fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[1, 2])
ax7.imshow(binary_interp, cmap='gray')
ax7.set_title(f'Bright Threshold (90th percentile)', fontsize=13, fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[1, 3])
ax8.imshow(skel_interp, cmap='gray')
ax8.set_title('Skeleton', fontsize=13, fontweight='bold')
ax8.axis('off')

# Row 3: Overlays
ax9 = fig.add_subplot(gs[2, :2])
ax9.imshow(overlay_orig)
ax9.set_title(f'Detected Ridges: {len(arcs_orig)}\n(Original, 15% transparency)', fontsize=14, fontweight='bold')
ax9.axis('off')

ax10 = fig.add_subplot(gs[2, 2:])
ax10.imshow(overlay_interp)
ax10.set_title(f'Detected Ridges: {len(arcs_interp)}\n(Interpolated, 15% transparency)', fontsize=14, fontweight='bold')
ax10.axis('off')

fig.suptitle('Ridge Detection via Thresholding + Skeletonization',
             fontsize=18, fontweight='bold')

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\ridge_detection_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved to: {output_path}")

# Save overlays
cv2.imwrite(output_path.replace('.png', '_original_overlay.png'),
            cv2.cvtColor(overlay_orig, cv2.COLOR_RGB2BGR))
cv2.imwrite(output_path.replace('.png', '_interpolated_overlay.png'),
            cv2.cvtColor(overlay_interp, cv2.COLOR_RGB2BGR))

plt.close()

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"Original: {len(arcs_orig)} ridges detected")
print(f"Interpolated: {len(arcs_interp)} ridges detected")
