import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from skimage.filters import frangi
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
from scipy.interpolate import splprep, splev
import heapq

print("="*80)
print("RIDGE TRACING - Dynamic Programming Path Following")
print("="*80)

# Load and preprocess
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("\n[1/5] Preprocessing: Radial interpolation + CLAHE...")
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
print("\n[2/5] Applying Frangi ridge detection...")
img_norm = img_enhanced.astype(float) / 255.0
sigmas = np.arange(1, 17, 2)
frangi_response = frangi(img_norm, sigmas=sigmas, black_ridges=False)
print("   Frangi filter complete")

# Calculate ridge orientation (gradient perpendicular to ridge)
print("\n[3/5] Calculating ridge orientations...")
gy, gx = np.gradient(frangi_response)
ridge_orientation = np.arctan2(gy, gx)
print("   Ridge orientation calculated")

# Skeletonize at different confidence levels
print("\n[4/5] Extracting ridge skeletons at multiple confidence levels...")
confidence_levels = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]

all_traced_paths = {}

for conf_level in confidence_levels:
    print(f"\n   Processing confidence level: {conf_level}")

    # Threshold and skeletonize
    binary = frangi_response > conf_level
    if not np.any(binary):
        print(f"      No ridge pixels at threshold {conf_level}")
        continue

    skeleton = skeletonize(binary)

    # Label connected components
    labeled = label(skeleton)
    regions = regionprops(labeled)

    print(f"      Found {len(regions)} connected components")

    # Filter by length (reject very short fragments)
    min_length = 100  # pixels
    long_ridges = [r for r in regions if r.area >= min_length]
    print(f"      {len(long_ridges)} components longer than {min_length} pixels")

    traced_paths = []

    # For each ridge component, trace and smooth
    for idx, region in enumerate(long_ridges):
        coords = region.coords  # (row, col) format

        if len(coords) < 50:
            continue

        # Order points along the path
        # Start from one endpoint
        coords_list = coords.tolist()
        ordered = [coords_list[0]]
        remaining = set(range(1, len(coords_list)))

        # Greedy nearest-neighbor ordering
        while remaining:
            last_pt = ordered[-1]
            min_dist = float('inf')
            nearest_idx = None

            for idx in remaining:
                pt = coords_list[idx]
                dist = np.sqrt((pt[0] - last_pt[0])**2 + (pt[1] - last_pt[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = idx

            if nearest_idx is None or min_dist > 5:  # Gap too large
                break

            ordered.append(coords_list[nearest_idx])
            remaining.remove(nearest_idx)

        if len(ordered) < 50:
            continue

        # Convert to numpy array (row, col)
        ordered_coords = np.array(ordered)

        # Smooth with spline
        try:
            # Note: splprep expects (x, y) = (col, row)
            tck, u = splprep([ordered_coords[:, 1], ordered_coords[:, 0]], s=len(ordered_coords)*0.5, k=3)
            u_fine = np.linspace(0, 1, len(ordered_coords) * 2)
            x_smooth, y_smooth = splev(u_fine, tck)

            smooth_path = np.column_stack([y_smooth, x_smooth])  # Back to (row, col)

            # Calculate path length
            path_length = np.sum(np.sqrt(np.sum(np.diff(smooth_path, axis=0)**2, axis=1)))

            # Calculate curvature
            dx = np.gradient(smooth_path[:, 1])
            dy = np.gradient(smooth_path[:, 0])
            ddx = np.gradient(dx)
            ddy = np.gradient(dy)
            curvature = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2)**1.5
            curvature = np.nan_to_num(curvature)
            max_curvature = np.max(curvature)
            mean_curvature = np.mean(curvature)

            traced_paths.append({
                'coords': smooth_path,
                'length': path_length,
                'max_curvature': max_curvature,
                'mean_curvature': mean_curvature,
                'num_points': len(smooth_path)
            })

        except Exception as e:
            print(f"         Spline fitting failed for component {idx}: {e}")
            continue

    print(f"      Successfully traced {len(traced_paths)} smooth paths")

    # Sort by length (longest first)
    traced_paths.sort(key=lambda p: p['length'], reverse=True)

    all_traced_paths[conf_level] = traced_paths

    if traced_paths:
        print(f"      Longest path: {traced_paths[0]['length']:.1f} pixels")
        print(f"      Max curvature: {traced_paths[0]['max_curvature']:.4f}")

# Apply smoothness filter
print("\n[5/5] Applying smoothness constraints...")

curvature_thresholds = [0.01, 0.02, 0.05, 0.10]

filtered_paths = {}

for curv_thresh in curvature_thresholds:
    filtered_paths[curv_thresh] = {}

    for conf_level, paths in all_traced_paths.items():
        # Filter by curvature
        smooth_paths = [p for p in paths if p['max_curvature'] < curv_thresh]
        filtered_paths[curv_thresh][conf_level] = smooth_paths

        if smooth_paths:
            print(f"   Curvature < {curv_thresh}, Confidence {conf_level}: {len(smooth_paths)} paths (longest: {smooth_paths[0]['length']:.1f}px)")

# Create visualizations
print("\n[6/6] Creating visualizations...")

# Figure 1: Confidence level comparison with traced paths
fig = plt.figure(figsize=(30, 20))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

for idx, conf_level in enumerate([0.05, 0.10, 0.15, 0.20, 0.30, 0.40]):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])

    # Show enhanced image
    ax.imshow(img_enhanced, cmap='gray')

    # Overlay traced paths
    if conf_level in all_traced_paths:
        paths = all_traced_paths[conf_level]

        for path_info in paths:
            coords = path_info['coords']
            ax.plot(coords[:, 1], coords[:, 0], 'y-', linewidth=2, alpha=0.8)

        ax.set_title(f'Confidence = {conf_level}\n{len(paths)} paths traced',
                     fontsize=12, fontweight='bold')
    else:
        ax.set_title(f'Confidence = {conf_level}\nNo paths found',
                     fontsize=12, fontweight='bold')

    ax.axis('off')

# Add Frangi response for reference
ax = fig.add_subplot(gs[2, 2])
ax.imshow(frangi_response, cmap='hot')
ax.set_title('Frangi Ridge Response\n(Reference)', fontsize=12, fontweight='bold')
ax.axis('off')

fig.suptitle('Ridge Tracing: Confidence Level Comparison',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_tracing_confidence.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Figure 2: Curvature filtering comparison
fig = plt.figure(figsize=(32, 20))
gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.2)

plot_idx = 0
for curv_thresh in curvature_thresholds:
    for conf_level in [0.10, 0.15, 0.20, 0.30]:
        if plot_idx >= 16:
            break

        row = plot_idx // 4
        col = plot_idx % 4

        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img_enhanced, cmap='gray')

        if curv_thresh in filtered_paths and conf_level in filtered_paths[curv_thresh]:
            paths = filtered_paths[curv_thresh][conf_level]

            for path_info in paths:
                coords = path_info['coords']
                ax.plot(coords[:, 1], coords[:, 0], 'c-', linewidth=2.5, alpha=0.9)

            total_length = sum(p['length'] for p in paths)
            ax.set_title(f'Conf={conf_level}, MaxCurv<{curv_thresh}\n{len(paths)} paths, {total_length:.0f}px total',
                         fontsize=10, fontweight='bold')
        else:
            ax.set_title(f'Conf={conf_level}, MaxCurv<{curv_thresh}\nNo paths',
                         fontsize=10, fontweight='bold')

        ax.axis('off')
        plot_idx += 1

fig.suptitle('Ridge Tracing: Smoothness Filtering (Curvature Constraints)',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_tracing_smoothness.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Figure 3: Best results showcase
print("\nCreating best results showcase...")

best_combinations = [
    (0.10, 0.05, 'High Recall - More Paths'),
    (0.15, 0.02, 'Balanced'),
    (0.20, 0.01, 'High Precision - Smooth Only'),
    (0.30, 0.01, 'Very Strict')
]

fig = plt.figure(figsize=(28, 20))
gs = GridSpec(4, 2, figure=fig, hspace=0.25, wspace=0.15)

for idx, (conf, curv, description) in enumerate(best_combinations):
    # Full image
    ax = fig.add_subplot(gs[idx, 0])
    ax.imshow(img_enhanced, cmap='gray')

    if curv in filtered_paths and conf in filtered_paths[curv]:
        paths = filtered_paths[curv][conf]

        # Color code by length
        for path_info in paths:
            coords = path_info['coords']
            length = path_info['length']

            if length > 1000:
                color = 'lime'
                width = 3
            elif length > 500:
                color = 'cyan'
                width = 2.5
            else:
                color = 'yellow'
                width = 2

            ax.plot(coords[:, 1], coords[:, 0], color=color, linewidth=width, alpha=0.9)

        total_length = sum(p['length'] for p in paths)
        longest = max(p['length'] for p in paths) if paths else 0

        ax.set_title(f'{description}\nConf={conf}, MaxCurv<{curv}\n{len(paths)} paths, Longest={longest:.0f}px',
                     fontsize=11, fontweight='bold')
    else:
        ax.set_title(f'{description}\nNo paths found', fontsize=11, fontweight='bold')

    ax.axis('off')

    # Detail crop (bottom-right)
    ax = fig.add_subplot(gs[idx, 1])

    # ROI coordinates
    roi_y_min, roi_y_max = 1000, 1400
    roi_x_min, roi_x_max = 1000, 1400

    img_crop = img_enhanced[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
    ax.imshow(img_crop, cmap='gray')

    if curv in filtered_paths and conf in filtered_paths[curv]:
        paths = filtered_paths[curv][conf]

        for path_info in paths:
            coords = path_info['coords']
            length = path_info['length']

            # Filter to ROI
            in_roi = (coords[:, 0] >= roi_y_min) & (coords[:, 0] < roi_y_max) & \
                     (coords[:, 1] >= roi_x_min) & (coords[:, 1] < roi_x_max)

            if np.any(in_roi):
                roi_coords = coords[in_roi]
                roi_coords[:, 0] -= roi_y_min
                roi_coords[:, 1] -= roi_x_min

                if length > 1000:
                    color = 'lime'
                    width = 3
                elif length > 500:
                    color = 'cyan'
                    width = 2.5
                else:
                    color = 'yellow'
                    width = 2

                ax.plot(roi_coords[:, 1], roi_coords[:, 0], color=color, linewidth=width, alpha=0.9)

    ax.set_title(f'Detail Crop\n(Bottom-Right Region)', fontsize=11, fontweight='bold')
    ax.axis('off')

fig.suptitle('Ridge Tracing: Best Results (Green=Long, Cyan=Medium, Yellow=Short)',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "ridge_tracing_best_results.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("Generated 3 visualization files:")
print("  1. ridge_tracing_confidence.png - Paths at different confidence levels")
print("  2. ridge_tracing_smoothness.png - Curvature filtering comparison")
print("  3. ridge_tracing_best_results.png - Best parameter combinations")
print("\nRidge tracing complete - paths follow high-confidence ridges")
print("with smoothness constraints applied")
