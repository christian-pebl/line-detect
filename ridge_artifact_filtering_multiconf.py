import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from skimage.filters import frangi
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
from scipy.interpolate import splprep, splev

print("="*80)
print("RIDGE ARTIFACT FILTERING - Multi-Confidence Analysis")
print("="*80)

# Load and preprocess
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("\n[1/4] Preprocessing...")
h, w = img_original.shape
center_y, center_x = h // 2, w // 2
threshold = 15

y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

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

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
img_enhanced = clahe.apply(radial_interp)
print("   Complete")

# Apply Frangi filter
print("\n[2/4] Applying Frangi...")
img_norm = img_enhanced.astype(float) / 255.0
sigmas = np.arange(1, 17, 2)
frangi_response = frangi(img_norm, sigmas=sigmas, black_ridges=False)
print("   Complete")

def analyze_path_geometry(path_coords, center_y, center_x):
    """Analyze if path is radial or ring artifact."""
    sample_indices = np.linspace(0, len(path_coords)-1, min(50, len(path_coords)), dtype=int)
    samples = path_coords[sample_indices]

    angles_from_center = np.arctan2(samples[:, 0] - center_y, samples[:, 1] - center_x)
    radii_from_center = np.sqrt((samples[:, 1] - center_x)**2 + (samples[:, 0] - center_y)**2)

    if len(samples) < 3:
        return 0, 0

    tangent_angles = []
    for i in range(1, len(samples)-1):
        prev = samples[i-1]
        next_pt = samples[i+1]
        tangent = np.arctan2(next_pt[0] - prev[0], next_pt[1] - prev[1])
        tangent_angles.append(tangent)
    tangent_angles = np.array(tangent_angles)

    radial_directions = angles_from_center[1:-1]

    angle_diff = np.abs(tangent_angles - radial_directions)
    angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
    angle_diff_deg = np.rad2deg(angle_diff)

    # Stricter thresholds for artifact detection
    radial_aligned = np.sum(angle_diff_deg < 30) / len(angle_diff_deg)
    perpendicular_diff = np.abs(angle_diff_deg - 90)
    ring_aligned = np.sum(perpendicular_diff < 30) / len(perpendicular_diff)

    radius_variance = np.std(radii_from_center) / np.mean(radii_from_center)
    ring_score_radius = 1.0 - min(radius_variance * 5, 1.0)  # Less strict
    ring_score = (ring_aligned + ring_score_radius) / 2.0

    return radial_aligned, ring_score

def extract_and_classify_paths(frangi_response, conf_level, min_length=100):
    """Extract paths at given confidence level and classify them."""
    binary = frangi_response > conf_level
    if not np.any(binary):
        return []

    skeleton = skeletonize(binary)
    labeled = label(skeleton)
    regions = regionprops(labeled)

    long_ridges = [r for r in regions if r.area >= min_length]

    classified_paths = []

    for region in long_ridges:
        coords = region.coords

        if len(coords) < 50:
            continue

        coords_list = coords.tolist()
        ordered = [coords_list[0]]
        remaining = set(range(1, len(coords_list)))

        while remaining:
            last_pt = ordered[-1]
            min_dist = float('inf')
            nearest_idx = None

            for idx_pt in remaining:
                pt = coords_list[idx_pt]
                dist = np.sqrt((pt[0] - last_pt[0])**2 + (pt[1] - last_pt[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = idx_pt

            if nearest_idx is None or min_dist > 5:
                break

            ordered.append(coords_list[nearest_idx])
            remaining.remove(nearest_idx)

        if len(ordered) < 50:
            continue

        ordered_coords = np.array(ordered)

        try:
            tck, u = splprep([ordered_coords[:, 1], ordered_coords[:, 0]],
                            s=len(ordered_coords)*0.5, k=3)
            u_fine = np.linspace(0, 1, len(ordered_coords) * 2)
            x_smooth, y_smooth = splev(u_fine, tck)
            smooth_path = np.column_stack([y_smooth, x_smooth])

            path_length = np.sum(np.sqrt(np.sum(np.diff(smooth_path, axis=0)**2, axis=1)))

            radial_score, ring_score = analyze_path_geometry(smooth_path, center_y, center_x)
            artifact_score = max(radial_score, ring_score)

            if radial_score > ring_score:
                artifact_type = 'radial'
            else:
                artifact_type = 'ring'

            classified_paths.append({
                'coords': smooth_path,
                'length': path_length,
                'radial_score': radial_score,
                'ring_score': ring_score,
                'artifact_score': artifact_score,
                'artifact_type': artifact_type
            })
        except:
            continue

    return classified_paths

# Test multiple confidence levels
print("\n[3/4] Testing multiple confidence levels...")
confidence_levels = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]

all_results = {}

for conf in confidence_levels:
    paths = extract_and_classify_paths(frangi_response, conf)
    all_results[conf] = paths

    if paths:
        artifacts = [p for p in paths if p['artifact_score'] > 0.6]
        features = [p for p in paths if p['artifact_score'] <= 0.6]
        print(f"   Conf {conf}: {len(paths)} paths ({len(artifacts)} artifacts, {len(features)} features)")
    else:
        print(f"   Conf {conf}: 0 paths")

# Create visualizations
print("\n[4/4] Creating visualizations...")

# Figure 1: Confidence comparison with artifact filtering
artifact_threshold = 0.6  # Less strict

fig = plt.figure(figsize=(32, 20))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)

for idx, conf in enumerate(confidence_levels[:12]):
    row = idx // 4
    col = idx % 4

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(img_enhanced, cmap='gray')

    if conf in all_results:
        paths = all_results[conf]

        # Draw artifacts in red
        for path_info in paths:
            if path_info['artifact_score'] > artifact_threshold:
                coords = path_info['coords']
                ax.plot(coords[:, 1], coords[:, 0], 'r-', linewidth=1.5, alpha=0.5)

        # Draw features in green
        for path_info in paths:
            if path_info['artifact_score'] <= artifact_threshold:
                coords = path_info['coords']
                length = path_info['length']

                if length > 300:
                    color = 'lime'
                    width = 3
                elif length > 200:
                    color = 'cyan'
                    width = 2.5
                else:
                    color = 'yellow'
                    width = 2

                ax.plot(coords[:, 1], coords[:, 0], color=color, linewidth=width, alpha=0.9)

        n_artifacts = len([p for p in paths if p['artifact_score'] > artifact_threshold])
        n_features = len([p for p in paths if p['artifact_score'] <= artifact_threshold])

        ax.set_title(f'Confidence = {conf}\n{n_features} features (color), {n_artifacts} artifacts (red)',
                     fontsize=10, fontweight='bold')
    else:
        ax.set_title(f'Confidence = {conf}\nNo paths', fontsize=10, fontweight='bold')

    ax.axis('off')

fig.suptitle(f'Artifact Filtering at Multiple Confidence Levels (Artifact Score > {artifact_threshold} = Red)',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_artifact_multiconf_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Figure 2: Different artifact thresholds at optimal confidence
print("\nTesting different artifact thresholds...")

optimal_conf = 0.10  # Choose one confidence level
artifact_thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

fig = plt.figure(figsize=(28, 20))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

for idx, art_thresh in enumerate(artifact_thresholds[:9]):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(img_enhanced, cmap='gray')

    if optimal_conf in all_results:
        paths = all_results[optimal_conf]

        # Draw artifacts dimmed
        for path_info in paths:
            if path_info['artifact_score'] > art_thresh:
                coords = path_info['coords']
                ax.plot(coords[:, 1], coords[:, 0], 'r-', linewidth=1, alpha=0.3)

        # Draw features bright
        for path_info in paths:
            if path_info['artifact_score'] <= art_thresh:
                coords = path_info['coords']
                length = path_info['length']

                if length > 300:
                    color = 'lime'
                    width = 3
                elif length > 200:
                    color = 'cyan'
                    width = 2.5
                else:
                    color = 'yellow'
                    width = 2

                ax.plot(coords[:, 1], coords[:, 0], color=color, linewidth=width, alpha=0.9)

        n_features = len([p for p in paths if p['artifact_score'] <= art_thresh])
        total_length = sum(p['length'] for p in paths if p['artifact_score'] <= art_thresh)

        ax.set_title(f'Artifact Threshold = {art_thresh}\n{n_features} features, {total_length:.0f}px total',
                     fontsize=11, fontweight='bold')

    ax.axis('off')

fig.suptitle(f'Artifact Threshold Comparison (Confidence = {optimal_conf})',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_artifact_threshold_sweep.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Figure 3: Detail crops
print("\nCreating detail crops...")

roi_y_min, roi_y_max = 1000, 1400
roi_x_min, roi_x_max = 1000, 1400

fig = plt.figure(figsize=(32, 20))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)

for idx, conf in enumerate(confidence_levels[:12]):
    row = idx // 4
    col = idx % 4

    ax = fig.add_subplot(gs[row, col])

    img_crop = img_enhanced[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
    ax.imshow(img_crop, cmap='gray')

    if conf in all_results:
        paths = all_results[conf]

        for path_info in paths:
            coords = path_info['coords']

            in_roi = (coords[:, 0] >= roi_y_min) & (coords[:, 0] < roi_y_max) & \
                     (coords[:, 1] >= roi_x_min) & (coords[:, 1] < roi_x_max)

            if np.any(in_roi):
                roi_coords = coords[in_roi]
                roi_coords[:, 0] -= roi_y_min
                roi_coords[:, 1] -= roi_x_min

                if path_info['artifact_score'] > 0.6:
                    ax.plot(roi_coords[:, 1], roi_coords[:, 0], 'r-', linewidth=1.5, alpha=0.4)
                else:
                    length = path_info['length']
                    if length > 300:
                        color = 'lime'
                        width = 3
                    elif length > 200:
                        color = 'cyan'
                        width = 2.5
                    else:
                        color = 'yellow'
                        width = 2

                    ax.plot(roi_coords[:, 1], roi_coords[:, 0], color=color, linewidth=width, alpha=0.9)

        n_features = len([p for p in paths if p['artifact_score'] <= 0.6])
        ax.set_title(f'Conf = {conf}\n{n_features} features (Bottom-Right)',
                     fontsize=10, fontweight='bold')
    else:
        ax.set_title(f'Conf = {conf}\nNo paths', fontsize=10, fontweight='bold')

    ax.axis('off')

fig.suptitle('Ridge Artifact Filtering: Bottom-Right Sector Detail',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_artifact_multiconf_detail.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("Generated 3 visualization files:")
print("  1. ridge_artifact_multiconf_comparison.png - Multiple confidence levels")
print("  2. ridge_artifact_threshold_sweep.png - Different artifact thresholds")
print("  3. ridge_artifact_multiconf_detail.png - Detail crops")
print("\nSummary:")
for conf in confidence_levels:
    if conf in all_results:
        paths = all_results[conf]
        artifacts = [p for p in paths if p['artifact_score'] > 0.6]
        features = [p for p in paths if p['artifact_score'] <= 0.6]
        print(f"  Conf {conf}: {len(features)} features, {len(artifacts)} artifacts")
