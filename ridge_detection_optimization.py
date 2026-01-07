import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import frangi
from scipy.interpolate import interp1d

# Load the data
npz_file = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

print("Loading data...")
data = np.load(npz_file)
polar_raw = data['polar_db']
r_min = float(data['r_min'])
r_max = float(data['r_max'])

print(f"Data shape: {polar_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Quick gap filling function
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

# Step 1: Raw polar data
print("\n=== Step 1: Raw Polar Data ===")
fig, ax = plt.subplots(figsize=(16, 12))
im = ax.imshow(polar_raw, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 1: Raw Polar Data', fontweight='bold', fontsize=16)
plt.colorbar(im, ax=ax, label='Intensity (dB)')
plt.savefig('opt_step1_raw_polar_data.png', dpi=150, bbox_inches='tight')
print("Saved: opt_step1_raw_polar_data.png")
plt.close()

# Step 1.5: Gap filled data
print("\n=== Step 1.5: Gap Filled Data ===")
polar_filled = radial_gap_fill(polar_raw)
polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

fig, ax = plt.subplots(figsize=(16, 12))
im = ax.imshow(polar_filled, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 1.5: Gap Filled Data', fontweight='bold', fontsize=16)
plt.colorbar(im, ax=ax, label='Intensity (dB)')
plt.savefig('opt_step1.5_gap_filled.png', dpi=150, bbox_inches='tight')
print("Saved: opt_step1.5_gap_filled.png")
plt.close()

# Step 3: Frangi filter with variations around sigma=4
sigma_variations = [3.5, 4.0, 4.5]
frangi_results = []

for i, sigma in enumerate(sigma_variations, start=1):
    print(f"\n=== Step 3.{i}: Frangi Filter (sigma={sigma}) ===")

    frangi_response = frangi(polar_normalized, sigmas=[sigma], black_ridges=False)
    frangi_results.append(frangi_response)

    fig, ax = plt.subplots(figsize=(16, 12))
    im = ax.imshow(frangi_response, aspect='auto', cmap='hot',
                   extent=[0, 360, r_max/1000, r_min/1000])
    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title(f'Step 3.{i}: Frangi Filter (sigma={sigma})', fontweight='bold', fontsize=16)
    plt.colorbar(im, ax=ax, label='Ridge Response')
    plt.savefig(f'opt_step3.{i}_frangi_sigma{sigma}.png', dpi=150, bbox_inches='tight')
    print(f"Saved: opt_step3.{i}_frangi_sigma{sigma}.png")
    plt.close()

# Step 4: Binary mask variations for each Frangi result
# Test different threshold percentiles
threshold_percentiles = [96, 97, 98]

for frangi_idx, (sigma, frangi_response) in enumerate(zip(sigma_variations, frangi_results), start=1):
    print(f"\n=== Binary Masks for Sigma={sigma} ===")

    for thresh_idx, percentile in enumerate(threshold_percentiles, start=1):
        threshold = np.percentile(frangi_response, percentile)
        ridge_mask = frangi_response > threshold
        num_pixels = np.sum(ridge_mask)

        print(f"  Step 4.{frangi_idx}.{thresh_idx}: Threshold={percentile}th percentile, Ridge pixels={num_pixels}")

        fig, ax = plt.subplots(figsize=(16, 12))
        ax.imshow(ridge_mask, aspect='auto', cmap='binary_r',
                  extent=[0, 360, r_max/1000, r_min/1000])
        ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
        ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
        ax.set_title(f'Step 4.{frangi_idx}.{thresh_idx}: Binary Mask (sigma={sigma}, threshold={percentile}th percentile)\n'
                     f'Ridge pixels: {num_pixels}',
                     fontweight='bold', fontsize=16)
        plt.savefig(f'opt_step4.{frangi_idx}.{thresh_idx}_binary_sigma{sigma}_p{percentile}.png',
                   dpi=150, bbox_inches='tight')
        print(f"  Saved: opt_step4.{frangi_idx}.{thresh_idx}_binary_sigma{sigma}_p{percentile}.png")
        plt.close()

print("\n=== Ridge Detection Optimization Complete! ===")
print("\nGenerated images:")
print("  - 1 raw data image")
print("  - 1 gap filled image")
print("  - 3 Frangi filter variations (sigma 3.5, 4.0, 4.5)")
print("  - 9 binary mask variations (3 thresholds × 3 sigma values)")
print("\nTotal: 14 images")
