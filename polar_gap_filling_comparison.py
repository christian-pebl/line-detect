import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
from scipy.interpolate import interp1d

print("="*80)
print("POLAR DATA GAP FILLING COMPARISON - SCAN02 vs SCAN04")
print("="*80)

# Load SCAN02 (10-20m)
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

print("\nLoading data...")
data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min_02 = float(data_02['r_min'])
r_max_02 = float(data_02['r_max'])

data_04 = np.load(npz_scan04)
polar_04_raw = data_04['polar_db']
r_min_04 = float(data_04['r_min'])
r_max_04 = float(data_04['r_max'])

print(f"SCAN02 raw shape: {polar_02_raw.shape} - {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}% valid")
print(f"SCAN04 raw shape: {polar_04_raw.shape} - {100*np.sum(~np.isnan(polar_04_raw))/polar_04_raw.size:.1f}% valid")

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
            # Not enough data to interpolate, fill with mean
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

print("\nApplying gap filling...")
print("  SCAN02: Radial interpolation...")
polar_02_filled, filled_02 = radial_gap_fill(polar_02_raw)
print(f"    Filled {filled_02} gap samples ({100*filled_02/polar_02_raw.size:.1f}% of total)")

print("  SCAN04: Radial interpolation...")
polar_04_filled, filled_04 = radial_gap_fill(polar_04_raw)
print(f"    Filled {filled_04} gap samples ({100*filled_04/polar_04_raw.size:.1f}% of total)")

# Calculate common color scale for fair comparison
vmin_global = min(np.nanmin(polar_02_raw), np.nanmin(polar_04_raw))
vmax_global = max(np.nanmax(polar_02_raw), np.nanmax(polar_04_raw))

# Use percentile-based scaling for better contrast
all_valid_02 = polar_02_raw[~np.isnan(polar_02_raw)]
all_valid_04 = polar_04_raw[~np.isnan(polar_04_raw)]
all_valid = np.concatenate([all_valid_02, all_valid_04])

vmin_contrast = np.percentile(all_valid, 2)
vmax_contrast = np.percentile(all_valid, 98)

print(f"\nColor scale:")
print(f"  Global range: {vmin_global:.1f} to {vmax_global:.1f} dB")
print(f"  Contrast range (2-98 percentile): {vmin_contrast:.1f} to {vmax_contrast:.1f} dB")

# Create comparison visualization
print("\nCreating comparison visualization...")

fig = plt.figure(figsize=(36, 20))
gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25, height_ratios=[1, 1, 1])

# Row 1: Raw data with gaps
ax = fig.add_subplot(gs[0, 0])
polar_02_masked = np.ma.masked_invalid(polar_02_raw)
im = ax.imshow(polar_02_masked, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_02/1000, r_min_02/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN02: Raw Data with Gaps (10-20m)\nNaN values shown as black',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

textstr = f'Shape: {polar_02_raw.shape[0]} angles × {polar_02_raw.shape[1]} ranges\n'
textstr += f'Valid: {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}%\n'
textstr += f'Range: {r_min_02/1000:.1f}-{r_max_02/1000:.1f}m'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax = fig.add_subplot(gs[0, 1])
polar_04_masked = np.ma.masked_invalid(polar_04_raw)
im = ax.imshow(polar_04_masked, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_04/1000, r_min_04/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN04: Raw Data with Gaps (40-80m)\nNaN values shown as black',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

textstr = f'Shape: {polar_04_raw.shape[0]} angles × {polar_04_raw.shape[1]} ranges\n'
textstr += f'Valid: {100*np.sum(~np.isnan(polar_04_raw))/polar_04_raw.size:.1f}%\n'
textstr += f'Range: {r_min_04/1000:.1f}-{r_max_04/1000:.1f}m'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# Row 2: Gap-filled data
ax = fig.add_subplot(gs[1, 0])
im = ax.imshow(polar_02_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_02/1000, r_min_02/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN02: Gap-Filled Data (Radial Interpolation)\nAll gaps filled along range direction',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

textstr = f'Filled: {filled_02} samples ({100*filled_02/polar_02_raw.size:.1f}%)\n'
textstr += f'Method: Linear interpolation along range\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

ax = fig.add_subplot(gs[1, 1])
im = ax.imshow(polar_04_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_04/1000, r_min_04/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN04: Gap-Filled Data (Radial Interpolation)\nAll gaps filled along range direction',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

textstr = f'Filled: {filled_04} samples ({100*filled_04/polar_04_raw.size:.1f}%)\n'
textstr += f'Method: Linear interpolation along range\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# Row 3: Difference (filled - raw, showing what was interpolated)
ax = fig.add_subplot(gs[2, 0])
diff_02 = np.zeros_like(polar_02_raw)
diff_02[np.isnan(polar_02_raw)] = polar_02_filled[np.isnan(polar_02_raw)]
im = ax.imshow(diff_02, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max_02/1000, r_min_02/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN02: Interpolated Values Only\nShowing what was filled (gaps in raw data)',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Interpolated Intensity (dB)', pad=0.02)

ax = fig.add_subplot(gs[2, 1])
diff_04 = np.zeros_like(polar_04_raw)
diff_04[np.isnan(polar_04_raw)] = polar_04_filled[np.isnan(polar_04_raw)]
im = ax.imshow(diff_04, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max_04/1000, r_min_04/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('SCAN04: Interpolated Values Only\nShowing what was filled (gaps in raw data)',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Interpolated Intensity (dB)', pad=0.02)

fig.suptitle('Polar Data Gap Filling: SCAN02 (10-20m) vs SCAN04 (40-80m)\nX-axis: Angle (0-360°) | Y-axis: Range (meters)',
             fontsize=22, fontweight='bold', y=0.995)

output_path = "polar_gap_filling_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("\nGenerated image: polar_gap_filling_comparison.png")
print(f"Axes: X = Angle (0-360°), Y = Range (meters)")
print(f"Color scale: {vmin_contrast:.1f} to {vmax_contrast:.1f} dB (2-98 percentile)")
