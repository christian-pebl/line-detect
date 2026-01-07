import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import label
from skimage.measure import regionprops
from scipy.optimize import curve_fit

# Load the data
npz_file = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

print("Loading data...")
data = np.load(npz_file)
polar_raw = data['polar_db']
r_min = float(data['r_min'])
r_max = float(data['r_max'])

print(f"Data shape: {polar_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Simulated Step 5 output - create a binary ridge mask
# For testing, let's load or create a simple threshold mask
from skimage.filters import frangi
from scipy.interpolate import interp1d

# Quick gap filling
def radial_gap_fill(polar_data):
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape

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

    return filled

polar_filled = radial_gap_fill(polar_raw)
polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

# Apply Frangi filter
print("Applying Frangi filter...")
frangi_response = frangi(polar_normalized, sigmas=[3], black_ridges=False)

# Threshold
threshold = np.percentile(frangi_response, 97)
ridge_mask = frangi_response > threshold

print(f"Ridge pixels: {np.sum(ridge_mask)}")

# Find connected components
print("\nFinding connected components...")
labeled_mask = label(ridge_mask, connectivity=2)
num_components = labeled_mask.max()
print(f"Found {num_components} connected components")

# Analyze components
components = []
for region in regionprops(labeled_mask):
    if region.area >= 20:  # Minimum size
        components.append({
            'label': region.label,
            'area': region.area,
            'bbox': region.bbox,
            'centroid': region.centroid,
            'coords': region.coords
        })

print(f"Components with >= 20 pixels: {len(components)}")

# Sort by area to see largest components
components_sorted = sorted(components, key=lambda x: x['area'], reverse=True)

print("\nLargest components:")
for i, comp in enumerate(components_sorted[:10]):
    bbox = comp['bbox']
    print(f"  {i+1}. Area: {comp['area']}, "
          f"Bbox: angles {bbox[0]}-{bbox[2]}, ranges {bbox[1]}-{bbox[3]}, "
          f"Centroid: ({comp['centroid'][0]:.1f}, {comp['centroid'][1]:.1f})")

# Visualize top 10 components
fig, axes = plt.subplots(2, 5, figsize=(25, 10))
axes = axes.flatten()

for idx, comp in enumerate(components_sorted[:10]):
    ax = axes[idx]

    # Create mask for this component only
    comp_mask = np.zeros_like(ridge_mask)
    coords = comp['coords']
    comp_mask[coords[:, 0], coords[:, 1]] = 1

    ax.imshow(comp_mask, aspect='auto', cmap='binary_r',
              extent=[0, 360, r_max/1000, r_min/1000])
    ax.set_title(f"Component {idx+1}\nArea: {comp['area']} px", fontsize=10)
    ax.set_xlabel('Angle (°)', fontsize=8)
    ax.set_ylabel('Range (m)', fontsize=8)

plt.tight_layout()
plt.savefig('connected_components_top10.png', dpi=150, bbox_inches='tight')
print("\nSaved: connected_components_top10.png")
plt.close()

# Now try fitting catenary to the largest component
print("\nTrying to fit catenary to largest component...")

def catenary(x, a, h, v):
    return a * np.cosh((x - h) / a) + v

largest_comp = components_sorted[0]
points = largest_comp['coords']  # (row, col) = (angle_idx, range_idx)

print(f"Fitting to component with {len(points)} points")

# Extract x (angle) and y (range) coordinates
x_coords = points[:, 0]  # angle indices
y_coords = points[:, 1]  # range indices

# Initial parameter guess
a_init = 50
h_init = np.mean(x_coords)
v_init = np.mean(y_coords) - a_init

try:
    # Fit with bounds for tight U-shapes
    bounds = ([10, 0, -np.inf], [80, polar_filled.shape[0], np.inf])
    params, _ = curve_fit(catenary, x_coords, y_coords,
                         p0=[a_init, h_init, v_init],
                         bounds=bounds,
                         maxfev=10000)

    a, h, v = params
    print(f"Fitted parameters: a={a:.2f}, h={h:.2f}, v={v:.2f}")

    # Generate fitted curve
    x_fit = np.linspace(0, polar_filled.shape[0]-1, 500)
    y_fit = catenary(x_fit, a, h, v)

    # Convert to actual coordinates
    angles_deg = x_fit * 360 / polar_filled.shape[0]
    ranges_m = r_min/1000 + y_fit * (r_max - r_min) / 1000 / polar_filled.shape[1]

    # Visualize fit
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    # Show the component
    comp_mask = np.zeros_like(ridge_mask)
    comp_mask[points[:, 0], points[:, 1]] = 1
    ax.imshow(comp_mask, aspect='auto', cmap='binary_r',
              extent=[0, 360, r_max/1000, r_min/1000])

    # Plot fitted curve
    valid = (y_fit >= 0) & (y_fit < polar_filled.shape[1])
    ax.plot(angles_deg[valid], ranges_m[valid], 'r-', linewidth=3, label='Fitted catenary')

    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title(f'Catenary Fit to Largest Component\na={a:.2f}, h={h:.2f}, v={v:.2f}',
                 fontweight='bold', fontsize=16)
    ax.legend()

    plt.savefig('catenary_fit_test.png', dpi=150, bbox_inches='tight')
    print("Saved: catenary_fit_test.png")
    plt.close()

except Exception as e:
    print(f"Fitting failed: {e}")

print("\nDone!")
