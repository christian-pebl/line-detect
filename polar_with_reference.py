import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
import cv2

print("="*80)
print("POLAR DATA WITH RADIAL REFERENCE IMAGES")
print("="*80)

# Load SCAN02 (10-20m)
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
png_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113.jpg"

npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
png_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

print("\nLoading data...")
data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min_02 = float(data_02['r_min'])
r_max_02 = float(data_02['r_max'])

data_04 = np.load(npz_scan04)
polar_04_raw = data_04['polar_db']
r_min_04 = float(data_04['r_min'])
r_max_04 = float(data_04['r_max'])

print(f"SCAN02: {polar_02_raw.shape} - Range {r_min_02/1000:.1f}-{r_max_02/1000:.1f}m")
print(f"SCAN04: {polar_04_raw.shape} - Range {r_min_04/1000:.1f}-{r_max_04/1000:.1f}m")

def radial_gap_fill(polar_data):
    """
    Fill gaps using radial interpolation (along range dimension for each angle).
    """
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape

    filled_count = 0
    for angle_idx in range(num_angles):
        row = polar_data[angle_idx, :]

        # Find valid indices
        valid_mask = ~np.isnan(row)
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) < 2:
            if len(valid_indices) == 1:
                filled[angle_idx, :] = row[valid_indices[0]]
            else:
                filled[angle_idx, :] = 0
            continue

        # Interpolate gaps
        valid_values = row[valid_indices]

        # Use linear interpolation
        interp_func = interp1d(valid_indices, valid_values,
                              kind='linear', fill_value='extrapolate')

        # Fill all positions
        all_indices = np.arange(num_ranges)
        filled[angle_idx, :] = interp_func(all_indices)

        # Count filled gaps
        filled_count += np.sum(~valid_mask)

    return filled, filled_count

print("\nApplying radial interpolation gap filling...")
polar_02_filled, filled_02 = radial_gap_fill(polar_02_raw)
print(f"  SCAN02: Filled {filled_02} samples ({100*filled_02/polar_02_raw.size:.1f}%)")

polar_04_filled, filled_04 = radial_gap_fill(polar_04_raw)
print(f"  SCAN04: Filled {filled_04} samples ({100*filled_04/polar_04_raw.size:.1f}%)")

# Load PNG reference images
print("\nLoading PNG reference images...")
img_02 = cv2.imread(png_scan02)
img_02 = cv2.cvtColor(img_02, cv2.COLOR_BGR2RGB)
print(f"  SCAN02 PNG: {img_02.shape}")

img_04 = cv2.imread(png_scan04)
img_04 = cv2.cvtColor(img_04, cv2.COLOR_BGR2RGB)
print(f"  SCAN04 PNG: {img_04.shape}")

# Calculate color scale using percentiles
all_valid_02 = polar_02_raw[~np.isnan(polar_02_raw)]
all_valid_04 = polar_04_raw[~np.isnan(polar_04_raw)]
all_valid = np.concatenate([all_valid_02, all_valid_04])

vmin_contrast = np.percentile(all_valid, 2)
vmax_contrast = np.percentile(all_valid, 98)

print(f"\nColor scale (2-98 percentile): {vmin_contrast:.1f} to {vmax_contrast:.1f} dB")

# Create visualization
print("\nCreating visualization...")

fig = plt.figure(figsize=(36, 24))
gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.3)

# SCAN02 - Gap-filled polar data
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(polar_02_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_02/1000, r_min_02/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=16)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=16)
ax.set_title('SCAN02: Polar Data (Gap-Filled)\nNear-Field (10-20m Range)',
             fontweight='bold', fontsize=20, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)
cbar.ax.tick_params(labelsize=14)
cbar.set_label('Intensity (dB)', fontsize=16, fontweight='bold')

textstr = f'Shape: {polar_02_raw.shape[0]} angles × {polar_02_raw.shape[1]} ranges\n'
textstr += f'Original valid: {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}%\n'
textstr += f'Gaps filled: {100*filled_02/polar_02_raw.size:.1f}%\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85))

# SCAN04 - Gap-filled polar data
ax = fig.add_subplot(gs[0, 1])
im = ax.imshow(polar_04_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_04/1000, r_min_04/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=16)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=16)
ax.set_title('SCAN04: Polar Data (Gap-Filled)\nFar-Field (40-80m Range)',
             fontweight='bold', fontsize=20, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)
cbar.ax.tick_params(labelsize=14)
cbar.set_label('Intensity (dB)', fontsize=16, fontweight='bold')

textstr = f'Shape: {polar_04_raw.shape[0]} angles × {polar_04_raw.shape[1]} ranges\n'
textstr += f'Original valid: {100*np.sum(~np.isnan(polar_04_raw))/polar_04_raw.size:.1f}%\n'
textstr += f'Gaps filled: {100*filled_04/polar_04_raw.size:.1f}%\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85))

# Row 2: PNG/JPG reference images (radial view)
ax = fig.add_subplot(gs[1, 0])
ax.imshow(img_02)
ax.axis('off')
ax.set_title('SCAN02: Radial Reference Image\nOriginal PNG/JPG output',
             fontweight='bold', fontsize=18, pad=15)

ax = fig.add_subplot(gs[1, 1])
ax.imshow(img_04)
ax.axis('off')
ax.set_title('SCAN04: Radial Reference Image\nOriginal PNG/JPG output',
             fontweight='bold', fontsize=18, pad=15)

fig.suptitle('Gap-Filled Polar Data with Radial Reference Images\nTop: Polar coordinates | Bottom: Radial (Cartesian) view',
             fontsize=24, fontweight='bold', y=0.995)

output_path = "polar_with_reference.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nGenerated: {output_path}")
print(f"Polar data with radial reference images below")
