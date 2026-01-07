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
print("RIDGE ARTIFACT FILTERING - Remove Radial Lines and Concentric Rings")
print("="*80)

# Load and preprocess
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("\n[1/6] Preprocessing: Radial interpolation + CLAHE...")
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
print("   Preprocessing complete")

# Apply Frangi filter
print("\n[2/6] Applying Frangi ridge detection...")
img_norm = img_enhanced.astype(float) / 255.0
sigmas = np.arange(1, 17, 2)
frangi_response = frangi(img_norm, sigmas=sigmas, black_ridges=False)
print("   Frangi filter complete")

# Extract ridges at optimal confidence level
print("\n[3/6] Extracting ridge skeletons...")
conf_level = 0.10
binary = frangi_response > conf_level
skeleton = skeletonize(binary)
labeled = label(skeleton)
regions = regionprops(labeled)
print(f"   Found {len(regions)} connected components")

# Filter by minimum length
min_length = 100
long_ridges = [r for r in regions if r.area >= min_length]
print(f"   {len(long_ridges)} components longer than {min_length} pixels")

# Trace and smooth paths
print("\n[4/6] Tracing and smoothing paths...")
all_paths = []

for idx, region in enumerate(long_ridges):
    coords = region.coords  # (row, col)

    if len(coords) < 50:
        continue

    # Order points along path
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

    # Smooth with spline
    try:
        tck, u = splprep([ordered_coords[:, 1], ordered_coords[:, 0]], s=len(ordered_coords)*0.5, k=3)
        u_fine = np.linspace(0, 1, len(ordered_coords) * 2)
        x_smooth, y_smooth = splev(u_fine, tck)
        smooth_path = np.column_stack([y_smooth, x_smooth])  # (row, col)

        # Calculate path length
        path_length = np.sum(np.sqrt(np.sum(np.diff(smooth_path, axis=0)**2, axis=1)))

        all_paths.append({
            'coords': smooth_path,
            'length': path_length
        })
    except:
        continue

print(f"   Successfully traced {len(all_paths)} smooth paths")

# Analyze artifact geometry
print("\n[5/6] Analyzing artifact geometry...")

def analyze_path_geometry(path_coords, center_y, center_x):
    """
    Analyze if a path is a radial artifact or ring artifact.

    Returns:
        radial_score: 0-1, how aligned with radial lines (1 = perfect radial)
        ring_score: 0-1, how aligned with concentric circles (1 = perfect ring)
    """
    # Sample points along path
    sample_indices = np.linspace(0, len(path_coords)-1, min(50, len(path_coords)), dtype=int)
    samples = path_coords[sample_indices]

    # Calculate angle from center for each point
    angles_from_center = np.arctan2(samples[:, 0] - center_y, samples[:, 1] - center_x)

    # Calculate radius from center for each point
    radii_from_center = np.sqrt((samples[:, 1] - center_x)**2 + (samples[:, 0] - center_y)**2)

    # Calculate path tangent direction at each point
    if len(samples) < 3:
        return 0, 0

    tangent_angles = []
    for i in range(1, len(samples)-1):
        prev = samples[i-1]
        next_pt = samples[i+1]
        tangent = np.arctan2(next_pt[0] - prev[0], next_pt[1] - prev[1])
        tangent_angles.append(tangent)

    tangent_angles = np.array(tangent_angles)

    # RADIAL ARTIFACT CHECK:
    # For radial lines, tangent should align with radial direction
    # Radial direction = angle from center
    radial_directions = angles_from_center[1:-1]  # Match tangent array length

    # Calculate alignment (angle difference)
    angle_diff = np.abs(tangent_angles - radial_directions)
    angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)  # Handle wrap-around
    angle_diff_deg = np.rad2deg(angle_diff)

    # Radial score: what fraction of tangents align with radial direction?
    radial_aligned = np.sum(angle_diff_deg < 20) / len(angle_diff_deg)  # Within 20 degrees

    # RING ARTIFACT CHECK:
    # For rings, tangent should be perpendicular to radial direction
    # Perpendicular = 90 degrees offset
    perpendicular_diff = np.abs(angle_diff_deg - 90)
    ring_aligned = np.sum(perpendicular_diff < 20) / len(perpendicular_diff)  # Within 20 degrees of perpendicular

    # Also check radius consistency (rings have constant radius)
    radius_variance = np.std(radii_from_center) / np.mean(radii_from_center)
    ring_score_radius = 1.0 - min(radius_variance * 10, 1.0)  # Lower variance = higher ring score

    # Combined ring score
    ring_score = (ring_aligned + ring_score_radius) / 2.0

    return radial_aligned, ring_score

# Classify all paths
classified_paths = []

for path_info in all_paths:
    coords = path_info['coords']
    radial_score, ring_score = analyze_path_geometry(coords, center_y, center_x)

    # Determine classification
    artifact_score = max(radial_score, ring_score)

    if radial_score > ring_score:
        artifact_type = 'radial'
    else:
        artifact_type = 'ring'

    classified_paths.append({
        'coords': coords,
        'length': path_info['length'],
        'radial_score': radial_score,
        'ring_score': ring_score,
        'artifact_score': artifact_score,
        'artifact_type': artifact_type
    })

print(f"   Analyzed {len(classified_paths)} paths")

# Statistics
radial_artifacts = [p for p in classified_paths if p['artifact_type'] == 'radial' and p['artifact_score'] > 0.5]
ring_artifacts = [p for p in classified_paths if p['artifact_type'] == 'ring' and p['artifact_score'] > 0.5]
real_features = [p for p in classified_paths if p['artifact_score'] < 0.5]

print(f"   Likely radial artifacts: {len(radial_artifacts)}")
print(f"   Likely ring artifacts: {len(ring_artifacts)}")
print(f"   Likely real features: {len(real_features)}")

# Create filtered versions at different thresholds
print("\n[6/6] Creating filtered versions at different thresholds...")

artifact_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

filtered_versions = {}

for threshold in artifact_thresholds:
    filtered = [p for p in classified_paths if p['artifact_score'] < threshold]
    filtered_versions[threshold] = filtered
    print(f"   Artifact threshold < {threshold}: {len(filtered)} paths remain")

# Visualizations
print("\n[7/7] Creating visualizations...")

# Figure 1: Artifact classification
fig = plt.figure(figsize=(30, 20))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

# All paths
ax = fig.add_subplot(gs[0, 0])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    coords = path_info['coords']
    ax.plot(coords[:, 1], coords[:, 0], 'y-', linewidth=2, alpha=0.7)
ax.set_title(f'All Detected Paths\n{len(classified_paths)} total', fontsize=12, fontweight='bold')
ax.axis('off')

# Radial artifacts (RED)
ax = fig.add_subplot(gs[0, 1])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    if path_info['artifact_type'] == 'radial' and path_info['radial_score'] > 0.5:
        coords = path_info['coords']
        ax.plot(coords[:, 1], coords[:, 0], 'r-', linewidth=2.5, alpha=0.8)
ax.set_title(f'Radial Artifacts (RED)\n{len([p for p in classified_paths if p["artifact_type"]=="radial" and p["radial_score"]>0.5])} paths',
             fontsize=12, fontweight='bold')
ax.axis('off')

# Ring artifacts (BLUE)
ax = fig.add_subplot(gs[0, 2])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    if path_info['artifact_type'] == 'ring' and path_info['ring_score'] > 0.5:
        coords = path_info['coords']
        ax.plot(coords[:, 1], coords[:, 0], 'b-', linewidth=2.5, alpha=0.8)
ax.set_title(f'Ring Artifacts (BLUE)\n{len([p for p in classified_paths if p["artifact_type"]=="ring" and p["ring_score"]>0.5])} paths',
             fontsize=12, fontweight='bold')
ax.axis('off')

# Combined artifact view
ax = fig.add_subplot(gs[1, 0])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    coords = path_info['coords']
    if path_info['artifact_type'] == 'radial' and path_info['radial_score'] > 0.5:
        ax.plot(coords[:, 1], coords[:, 0], 'r-', linewidth=2, alpha=0.7)
    elif path_info['artifact_type'] == 'ring' and path_info['ring_score'] > 0.5:
        ax.plot(coords[:, 1], coords[:, 0], 'b-', linewidth=2, alpha=0.7)
ax.set_title('Artifacts Combined\nRed=Radial, Blue=Ring', fontsize=12, fontweight='bold')
ax.axis('off')

# Real features (GREEN)
ax = fig.add_subplot(gs[1, 1])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    if path_info['artifact_score'] < 0.5:
        coords = path_info['coords']
        ax.plot(coords[:, 1], coords[:, 0], 'lime', linewidth=2.5, alpha=0.9)
ax.set_title(f'Real Features (GREEN)\nArtifact Score < 0.5\n{len([p for p in classified_paths if p["artifact_score"]<0.5])} paths',
             fontsize=12, fontweight='bold')
ax.axis('off')

# Heatmap of artifact scores
ax = fig.add_subplot(gs[1, 2])
ax.imshow(img_enhanced, cmap='gray')
for path_info in classified_paths:
    coords = path_info['coords']
    score = path_info['artifact_score']
    # Color map: green (low score) to red (high score)
    color = plt.cm.RdYlGn_r(score)
    ax.plot(coords[:, 1], coords[:, 0], color=color, linewidth=2, alpha=0.8)
ax.set_title('Artifact Score Heatmap\nGreen=Real, Red=Artifact', fontsize=12, fontweight='bold')
ax.axis('off')

# Scatter plot: radial vs ring scores
ax = fig.add_subplot(gs[2, 0])
radial_scores = [p['radial_score'] for p in classified_paths]
ring_scores = [p['ring_score'] for p in classified_paths]
ax.scatter(radial_scores, ring_scores, alpha=0.6, s=50)
ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
ax.axvline(x=0.5, color='r', linestyle='--', alpha=0.5)
ax.set_xlabel('Radial Alignment Score', fontsize=11, fontweight='bold')
ax.set_ylabel('Ring Alignment Score', fontsize=11, fontweight='bold')
ax.set_title('Path Classification\nRed lines = threshold 0.5', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# Length vs artifact score
ax = fig.add_subplot(gs[2, 1])
lengths = [p['length'] for p in classified_paths]
artifact_scores = [p['artifact_score'] for p in classified_paths]
ax.scatter(lengths, artifact_scores, alpha=0.6, s=50)
ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
ax.set_xlabel('Path Length (pixels)', fontsize=11, fontweight='bold')
ax.set_ylabel('Artifact Score', fontsize=11, fontweight='bold')
ax.set_title('Length vs Artifact Score', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# Histogram of artifact scores
ax = fig.add_subplot(gs[2, 2])
ax.hist(artifact_scores, bins=20, alpha=0.7, edgecolor='black')
ax.axvline(x=0.5, color='r', linestyle='--', linewidth=2, label='Threshold 0.5')
ax.set_xlabel('Artifact Score', fontsize=11, fontweight='bold')
ax.set_ylabel('Count', fontsize=11, fontweight='bold')
ax.set_title('Distribution of Artifact Scores', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

fig.suptitle('Ridge Artifact Analysis: Radial Lines and Concentric Rings',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_artifact_classification.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Figure 2: Filtering at different thresholds
fig = plt.figure(figsize=(28, 20))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

for idx, threshold in enumerate(artifact_thresholds[:9]):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(img_enhanced, cmap='gray')

    filtered = filtered_versions[threshold]

    for path_info in filtered:
        coords = path_info['coords']
        length = path_info['length']

        # Color by length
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

    total_length = sum(p['length'] for p in filtered)
    ax.set_title(f'Artifact Score < {threshold}\n{len(filtered)} paths, {total_length:.0f}px total',
                 fontsize=11, fontweight='bold')
    ax.axis('off')

fig.suptitle('Ridge Artifact Filtering: Different Thresholds (Green=Long, Cyan=Med, Yellow=Short)',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_artifact_filtering_thresholds.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Figure 3: Detail crops at different thresholds
print("\nCreating detail crops...")

# Bottom-right ROI
roi_y_min, roi_y_max = 1000, 1400
roi_x_min, roi_x_max = 1000, 1400

fig = plt.figure(figsize=(24, 18))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

for idx, threshold in enumerate(artifact_thresholds[:9]):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])

    img_crop = img_enhanced[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
    ax.imshow(img_crop, cmap='gray')

    filtered = filtered_versions[threshold]

    for path_info in filtered:
        coords = path_info['coords']

        # Filter to ROI
        in_roi = (coords[:, 0] >= roi_y_min) & (coords[:, 0] < roi_y_max) & \
                 (coords[:, 1] >= roi_x_min) & (coords[:, 1] < roi_x_max)

        if np.any(in_roi):
            roi_coords = coords[in_roi]
            roi_coords[:, 0] -= roi_y_min
            roi_coords[:, 1] -= roi_x_min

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

    ax.set_title(f'Artifact < {threshold}\n(Bottom-Right Detail)',
                 fontsize=11, fontweight='bold')
    ax.axis('off')

fig.suptitle('Ridge Artifact Filtering: Bottom-Right Sector Detail',
             fontsize=16, fontweight='bold', y=0.98)
output_path = "ridge_artifact_filtering_detail.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("Generated 3 visualization files:")
print("  1. ridge_artifact_classification.png - Classification analysis")
print("  2. ridge_artifact_filtering_thresholds.png - 6 filtering thresholds")
print("  3. ridge_artifact_filtering_detail.png - Detail crops with filtering")
print(f"\nArtifact filtering complete:")
print(f"  Total paths detected: {len(classified_paths)}")
print(f"  Radial artifacts (score > 0.5): {len(radial_artifacts)}")
print(f"  Ring artifacts (score > 0.5): {len(ring_artifacts)}")
print(f"  Real features (score < 0.5): {len(real_features)}")
print(f"\nRecommended threshold: 0.5-0.6 for good balance")
