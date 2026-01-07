import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.morphology import skeletonize

# Load images
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("OPTIMIZED RIDGE DETECTION - ONLY BRIGHTEST FEATURES")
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

def detect_brightest_ridges(image, image_name, percentile=98, min_length=200):
    """
    Detect ONLY the brightest features using very high percentile threshold.
    """
    print(f"\n{'='*80}")
    print(f"Processing: {image_name}")
    print(f"Percentile threshold: {percentile}%")
    print('='*80)

    # Enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)

    # Aggressive brightness threshold
    threshold_value = np.percentile(enhanced, percentile)
    print(f"Threshold value: {threshold_value:.1f}")
    print(f"Pixels above threshold: {np.sum(enhanced > threshold_value)} ({np.sum(enhanced > threshold_value)/enhanced.size*100:.2f}%)")

    binary = (enhanced > threshold_value).astype(np.uint8) * 255

    # Morphological closing to connect fragments
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=3)

    # Remove very small objects
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Skeletonize
    skeleton = skeletonize(binary > 0)
    skeleton_img = (skeleton * 255).astype(np.uint8)

    # Find contours
    contours, _ = cv2.findContours(skeleton_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    print(f"Found {len(contours)} skeleton contours")

    # Filter
    detected_ridges = []
    for contour in contours:
        arc_length = cv2.arcLength(contour, False)

        if arc_length < min_length:
            continue

        # Filter radial
        if len(contour) < 10:
            continue

        num_samples = min(20, len(contour))
        sample_indices = np.linspace(0, len(contour)-1, num_samples, dtype=int)
        sampled_points = contour[sample_indices].reshape(-1, 2)

        angles_from_center = np.arctan2(
            sampled_points[:, 1] - center_y,
            sampled_points[:, 0] - center_x
        )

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
            radial_alignment = np.sum(angle_diffs_deg < 30) / len(angle_diffs_deg)

            if radial_alignment > 0.6:
                continue

        detected_ridges.append(contour)

    print(f"Accepted ridges: {len(detected_ridges)}")

    return detected_ridges, enhanced, binary, skeleton_img

# Test different thresholds
percentiles_to_test = [98, 97, 96, 95]

results = {}
for pct in percentiles_to_test:
    print(f"\n\n{'#'*80}")
    print(f"TESTING {pct}TH PERCENTILE")
    print(f"{'#'*80}")

    ridges_orig, enh_orig, binary_orig, skel_orig = detect_brightest_ridges(
        img_original, f"Original ({pct}%)", percentile=pct, min_length=200
    )

    ridges_interp, enh_interp, binary_interp, skel_interp = detect_brightest_ridges(
        img_radial_interp, f"Radial Interp ({pct}%)", percentile=pct, min_length=200
    )

    results[pct] = {
        'orig': (ridges_orig, enh_orig, binary_orig, skel_orig),
        'interp': (ridges_interp, enh_interp, binary_interp, skel_interp)
    }

# Create comprehensive visualization
fig = plt.figure(figsize=(28, 20))
gs = GridSpec(len(percentiles_to_test), 6, figure=fig, hspace=0.35, wspace=0.2)

for row_idx, pct in enumerate(percentiles_to_test):
    ridges_orig, enh_orig, binary_orig, skel_orig = results[pct]['orig']
    ridges_interp, enh_interp, binary_interp, skel_interp = results[pct]['interp']

    # Create overlays
    overlay_orig = cv2.cvtColor(img_original, cv2.COLOR_GRAY2RGB)
    overlay_orig = (overlay_orig * 0.85).astype(np.uint8)
    colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0), (255, 128, 0)]
    for idx, ridge in enumerate(ridges_orig):
        color = colors[idx % len(colors)]
        cv2.drawContours(overlay_orig, [ridge], -1, color, thickness=3)

    overlay_interp = cv2.cvtColor(img_radial_interp, cv2.COLOR_GRAY2RGB)
    overlay_interp = (overlay_interp * 0.85).astype(np.uint8)
    for idx, ridge in enumerate(ridges_interp):
        color = colors[idx % len(colors)]
        cv2.drawContours(overlay_interp, [ridge], -1, color, thickness=3)

    # Original columns
    ax1 = fig.add_subplot(gs[row_idx, 0])
    ax1.imshow(binary_orig, cmap='gray')
    ax1.set_title(f'{pct}% - Binary', fontsize=11, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[row_idx, 1])
    ax2.imshow(skel_orig, cmap='gray')
    ax2.set_title(f'{pct}% - Skeleton', fontsize=11, fontweight='bold')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[row_idx, 2])
    ax3.imshow(overlay_orig)
    ax3.set_title(f'Original: {len(ridges_orig)} ridges', fontsize=11, fontweight='bold')
    ax3.axis('off')

    # Interpolated columns
    ax4 = fig.add_subplot(gs[row_idx, 3])
    ax4.imshow(binary_interp, cmap='gray')
    ax4.set_title(f'{pct}% - Binary', fontsize=11, fontweight='bold')
    ax4.axis('off')

    ax5 = fig.add_subplot(gs[row_idx, 4])
    ax5.imshow(skel_interp, cmap='gray')
    ax5.set_title(f'{pct}% - Skeleton', fontsize=11, fontweight='bold')
    ax5.axis('off')

    ax6 = fig.add_subplot(gs[row_idx, 5])
    ax6.imshow(overlay_interp)
    ax6.set_title(f'Interp: {len(ridges_interp)} ridges', fontsize=11, fontweight='bold')
    ax6.axis('off')

fig.suptitle('Ridge Detection - Testing Different Brightness Thresholds\n(Left: Original | Right: Radial Interpolation)',
             fontsize=18, fontweight='bold')

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\ridge_detection_threshold_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n\nSaved comparison to: {output_path}")

# Save best overlays (98th percentile)
ridges_orig_best, _, _, _ = results[98]['orig']
ridges_interp_best, _, _, _ = results[98]['interp']

overlay_orig_best = cv2.cvtColor(img_original, cv2.COLOR_GRAY2RGB)
overlay_orig_best = (overlay_orig_best * 0.85).astype(np.uint8)
for idx, ridge in enumerate(ridges_orig_best):
    color = colors[idx % len(colors)]
    cv2.drawContours(overlay_orig_best, [ridge], -1, color, thickness=3)

overlay_interp_best = cv2.cvtColor(img_radial_interp, cv2.COLOR_GRAY2RGB)
overlay_interp_best = (overlay_interp_best * 0.85).astype(np.uint8)
for idx, ridge in enumerate(ridges_interp_best):
    color = colors[idx % len(colors)]
    cv2.drawContours(overlay_interp_best, [ridge], -1, color, thickness=3)

cv2.imwrite(output_path.replace('.png', '_98pct_original.png'),
            cv2.cvtColor(overlay_orig_best, cv2.COLOR_RGB2BGR))
cv2.imwrite(output_path.replace('.png', '_98pct_interpolated.png'),
            cv2.cvtColor(overlay_interp_best, cv2.COLOR_RGB2BGR))

plt.close()

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
for pct in percentiles_to_test:
    ridges_orig, _, _, _ = results[pct]['orig']
    ridges_interp, _, _, _ = results[pct]['interp']
    print(f"{pct}th percentile: Original={len(ridges_orig)} ridges, Interpolated={len(ridges_interp)} ridges")
