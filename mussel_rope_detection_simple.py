import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
from skimage.filters import frangi
from skimage.morphology import label, remove_small_objects, binary_closing, disk
from skimage.measure import regionprops
from scipy.optimize import curve_fit
import cv2

print("="*80)
print("MUSSEL FARM ROPE DETECTION - SIMPLIFIED (TIGHT U-SHAPES ONLY)")
print("="*80)

# Load SCAN04 (40-80m)
npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
png_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

print("\nLoading data...")
data_04 = np.load(npz_scan04)
polar_04_raw = data_04['polar_db']
r_min = float(data_04['r_min'])
r_max = float(data_04['r_max'])

img_ref = cv2.imread(png_scan04)
img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)

print(f"Polar data shape: {polar_04_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Common color scale
vmin = np.percentile(polar_04_raw[~np.isnan(polar_04_raw)], 2)
vmax = np.percentile(polar_04_raw[~np.isnan(polar_04_raw)], 98)

# =============================================================================
# STEP 1: Original Raw Polar Data
# =============================================================================
print("\nSTEP 1: Visualizing original raw polar data...")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

polar_masked = np.ma.masked_invalid(polar_04_raw)
im = ax.imshow(polar_masked, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 1: Original Raw Polar Data',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)

plt.savefig('step1_raw_polar_data.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step1_raw_polar_data.png")
plt.close()

# =============================================================================
# STEP 2: Gap Filling
# =============================================================================
print("\nSTEP 2: Gap filling using radial interpolation...")

def radial_gap_fill(polar_data):
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape
    filled_count = 0

    for angle_idx in range(num_angles):
        row = polar_data[angle_idx, :]
        valid_mask = ~np.isnan(row)
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) < 2:
            if len(valid_indices) == 1:
                filled[angle_idx, :] = row[valid_indices[0]]
            else:
                filled[angle_idx, :] = 0
            continue

        valid_values = row[valid_indices]
        interp_func = interp1d(valid_indices, valid_values,
                              kind='linear', fill_value='extrapolate')
        all_indices = np.arange(num_ranges)
        filled[angle_idx, :] = interp_func(all_indices)
        filled_count += np.sum(~valid_mask)

    return filled, filled_count

polar_filled, filled_count = radial_gap_fill(polar_04_raw)
print(f"  Filled {filled_count} samples ({100*filled_count/polar_04_raw.size:.1f}%)")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(polar_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 2: Gap-Filled Polar Data',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)

plt.savefig('step2_gap_filled.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step2_gap_filled.png")
plt.close()

# =============================================================================
# STEP 3: Frangi Filter (sigma=3)
# =============================================================================
print("\nSTEP 3: Applying Frangi ridge filter at optimal scale (sigma=3)...")

polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))
optimal_sigma = 3
frangi_response = frangi(polar_normalized, sigmas=[optimal_sigma], black_ridges=False)

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(frangi_response, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 3: Frangi Filter at Optimal Scale (sigma=3)',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Ridge Response', fraction=0.046, pad=0.04)

plt.savefig('step3_frangi_filter.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step3_frangi_filter.png")
plt.close()

# =============================================================================
# STEP 4: Thresholding
# =============================================================================
print("\nSTEP 4: Thresholding Frangi response to extract ridge candidates...")

threshold = np.percentile(frangi_response, 97)
print(f"  Threshold (97th percentile): {threshold:.4f}")

ridge_mask = frangi_response > threshold
ridge_points = np.column_stack(np.where(ridge_mask))
print(f"  Detected {len(ridge_points)} ridge pixels")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(ridge_mask, aspect='auto', cmap='binary_r',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 4: Binary Ridge Mask (white = ridge candidate)',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Ridge Detected', fraction=0.046, pad=0.04)

plt.savefig('step4_binary_mask.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step4_binary_mask.png")
plt.close()

# =============================================================================
# STEP 5: Morphological Closing to Connect Nearby Pixels
# =============================================================================
print("\nSTEP 5: Applying morphological closing to connect nearby ridge pixels...")

# Use a small disk-shaped structuring element to connect nearby pixels
selem = disk(3)  # 3-pixel radius disk
ridge_mask_closed = binary_closing(ridge_mask, selem)

print(f"  Before closing: {np.sum(ridge_mask)} pixels")
print(f"  After closing: {np.sum(ridge_mask_closed)} pixels")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

im1 = ax1.imshow(ridge_mask, aspect='auto', cmap='binary_r',
                 extent=[0, 360, r_max/1000, r_min/1000])
ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title('Before Closing\n(Fragmented)',
              fontweight='bold', fontsize=16, pad=15)
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

im2 = ax2.imshow(ridge_mask_closed, aspect='auto', cmap='binary_r',
                 extent=[0, 360, r_max/1000, r_min/1000])
ax2.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax2.set_title('After Closing\n(Connected)',
              fontweight='bold', fontsize=16, pad=15)
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

fig.suptitle('Step 5: Morphological Closing to Connect Ridge Pixels',
             fontsize=20, fontweight='bold', y=0.98)

plt.savefig('step5_morphological_closing.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step5_morphological_closing.png")
plt.close()

# =============================================================================
# STEP 6: Find Connected Components
# =============================================================================
print("\nSTEP 6: Finding connected components...")

labeled_mask = label(ridge_mask_closed, connectivity=2)  # 8-connectivity
num_components = labeled_mask.max()
print(f"  Found {num_components} connected components")

# Filter out very small components
min_component_size = 50
labeled_mask_filtered = remove_small_objects(labeled_mask, min_size=min_component_size)
num_components_filtered = len(np.unique(labeled_mask_filtered)) - 1
print(f"  After filtering (>= {min_component_size} pixels): {num_components_filtered} components")

# Extract component information
component_groups = []
for region in regionprops(labeled_mask_filtered):
    coords = region.coords
    if len(coords) >= min_component_size:
        component_groups.append({
            'label': region.label,
            'points': coords,
            'area': region.area,
            'bbox': region.bbox,
            'centroid': region.centroid
        })

print(f"  Extracted {len(component_groups)} components for curve fitting")

# Sort by area
component_groups.sort(key=lambda x: x['area'], reverse=True)

# Visualize top 20 components
fig, axes = plt.subplots(4, 5, figsize=(25, 20))
axes = axes.flatten()

for idx, comp in enumerate(component_groups[:20]):
    ax = axes[idx]

    comp_mask = labeled_mask_filtered == comp['label']
    ax.imshow(comp_mask, aspect='auto', cmap='binary_r',
              extent=[0, 360, r_max/1000, r_min/1000])

    bbox = comp['bbox']
    angle_span = bbox[2] - bbox[0]
    range_span = bbox[3] - bbox[1]

    ax.set_title(f"Component {idx+1}\nArea: {comp['area']} px\nAngles: {angle_span}, Ranges: {range_span}",
                 fontsize=10)
    ax.set_xlabel('Angle (°)', fontsize=8)
    ax.set_ylabel('Range (m)', fontsize=8)

plt.tight_layout()
plt.savefig('step6_connected_components.png', dpi=150, bbox_inches='tight')
print("  Saved: step6_connected_components.png")
plt.close()

# =============================================================================
# STEP 7: Fit Tight U-Shapes (Catenary) to Each Component
# =============================================================================
print("\nSTEP 7: Fitting tight U-shaped catenaries to connected components...")

def catenary(x, a, h, v):
    return a * np.cosh((x - h) / a) + v

def fit_catenary_to_component(points, a_bounds=(10, 80)):
    """Fit catenary curve to component points"""
    if len(points) < 10:
        return None, []

    x_coords = points[:, 0]  # angle indices
    y_coords = points[:, 1]  # range indices

    # Initial guess
    a_init = (a_bounds[0] + a_bounds[1]) / 2
    h_init = np.mean(x_coords)
    v_init = np.mean(y_coords) - a_init

    try:
        from scipy.optimize import curve_fit

        # Fit with bounds for tight U-shapes
        bounds = ([a_bounds[0], 0, -np.inf],
                 [a_bounds[1], polar_filled.shape[0], np.inf])

        params, _ = curve_fit(catenary, x_coords, y_coords,
                             p0=[a_init, h_init, v_init],
                             bounds=bounds,
                             maxfev=10000)

        a, h, v = params

        # Calculate fit quality (how many points are close to the curve)
        y_predicted = catenary(x_coords, a, h, v)
        distances = np.abs(y_coords - y_predicted)
        inliers = distances < 15  # 15 pixel threshold
        inlier_ratio = np.sum(inliers) / len(points)

        if inlier_ratio > 0.5:  # At least 50% of points should fit
            return params, inliers
        else:
            return None, []

    except Exception as e:
        return None, []

detected_ropes = []

for comp_idx, component in enumerate(component_groups):
    points = component['points']

    params, inliers = fit_catenary_to_component(points, a_bounds=(10, 80))

    if params is not None and np.sum(inliers) >= 20:
        a, h, v = params
        detected_ropes.append({
            'component_id': comp_idx,
            'params': params,
            'inliers': points[inliers],
            'n_points': np.sum(inliers),
            'total_points': len(points),
            'inlier_ratio': np.sum(inliers) / len(points)
        })

print(f"  Successfully fitted {len(detected_ropes)} tight U-shaped ropes")

# Visualize all fitted ropes
fig, ax = plt.subplots(1, 1, figsize=(16, 12))

ax.imshow(polar_filled, aspect='auto', cmap='hot',
          extent=[0, 360, r_max/1000, r_min/1000],
          vmin=vmin, vmax=vmax)

for rope in detected_ropes:
    params = rope['params']
    a, h, v = params

    # Generate curve
    x_angles = np.linspace(0, polar_filled.shape[0]-1, 500)
    y_ranges = catenary(x_angles, a, h, v)

    angles_deg = x_angles * 360 / polar_filled.shape[0]
    ranges_m = r_min/1000 + y_ranges * (r_max - r_min) / 1000 / polar_filled.shape[1]

    valid = (y_ranges >= 0) & (y_ranges < polar_filled.shape[1])
    ax.plot(angles_deg[valid], ranges_m[valid], 'cyan', linewidth=2, alpha=0.8)

    # Plot inlier points
    inlier_pts = rope['inliers']
    angles_inliers = inlier_pts[:, 0] * 360 / polar_filled.shape[0]
    ranges_inliers = r_min/1000 + inlier_pts[:, 1] * (r_max - r_min) / 1000 / polar_filled.shape[1]
    ax.scatter(angles_inliers, ranges_inliers, c='lime', s=2, alpha=0.4, edgecolors='none')

ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title(f'Step 7: Tight U-Shaped Rope Detection\n{len(detected_ropes)} ropes detected (cyan curves, lime points)',
             fontweight='bold', fontsize=18, pad=20)

textstr = f'Detected ropes: {len(detected_ropes)}\n'
textstr += f'Curve type: Tight U-shapes\n'
textstr += f'Parameter a: 10-80 pixels\n'
textstr += f'Cyan = fitted catenary curves\n'
textstr += f'Lime = inlier points'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='black',
        alpha=0.8, edgecolor='cyan', linewidth=2), color='cyan')

plt.savefig('step7_tight_u_shapes.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step7_tight_u_shapes.png")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nGenerated 7 step-by-step visualizations:")
print("  1. step1_raw_polar_data.png")
print("  2. step2_gap_filled.png")
print("  3. step3_frangi_filter.png")
print("  4. step4_binary_mask.png")
print("  5. step5_morphological_closing.png")
print("  6. step6_connected_components.png")
print("  7. step7_tight_u_shapes.png")
print(f"\nTotal tight U-shaped ropes detected: {len(detected_ropes)}")
print(f"Frangi filter sigma: {optimal_sigma} pixels")
