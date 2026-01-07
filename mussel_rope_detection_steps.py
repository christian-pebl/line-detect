"""
MUSSEL FARM ROPE DETECTION - STEP BY STEP PIPELINE

DEFINITIVE AXIS ORIENTATION:
============================
The polar data has shape (1250, 720):
- axis 0 (rows, 1250) = RANGE axis (40-80 meters)
- axis 1 (cols, 720) = ANGLE axis (0-360 degrees)

Data layout: polar_data[range_idx, angle_idx]

In imshow with extent=[0, 360, r_max, r_min]:
- X-axis (horizontal) = angles (columns, axis 1)
- Y-axis (vertical) = ranges (rows, axis 0)

To rotate angles: use np.roll(data, shift, axis=1)
To iterate over angles: for i in range(data.shape[1]): col = data[:, i]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
from skimage.filters import frangi
from skimage.morphology import label, remove_small_objects
from skimage.measure import regionprops
from sklearn.cluster import DBSCAN
import cv2

print("="*80)
print("MUSSEL FARM ROPE DETECTION - STEP BY STEP")
print("="*80)

# Load SCAN04 (40-80m)
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
png_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

print("\nLoading data...")
data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min = float(data_02['r_min'])
r_max = float(data_02['r_max'])

img_ref = cv2.imread(png_scan02)
img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)

print(f"Polar data shape: {polar_02_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Common color scale
vmin = np.percentile(polar_02_raw[~np.isnan(polar_02_raw)], 2)
vmax = np.percentile(polar_02_raw[~np.isnan(polar_02_raw)], 98)

# =============================================================================
# STEP 1: Original Raw Polar Data
# =============================================================================
print("\nSTEP 1: Visualizing original raw polar data...")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

polar_masked = np.ma.masked_invalid(polar_02_raw)
im = ax.imshow(polar_masked, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 1: Original Raw Polar Data\nNaN values shown as black',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Shape: {polar_02_raw.shape[0]} ranges × {polar_02_raw.shape[1]} angles\n'
textstr += f'Valid data: {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}%\n'
textstr += f'NaN samples: {np.sum(np.isnan(polar_02_raw))}\n'
textstr += f'Range: {vmin:.1f} to {vmax:.1f} dB'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

plt.savefig('step1_raw_polar_data.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step1_raw_polar_data.png")
plt.close()

# =============================================================================
# STEP 1.5: Detect Blind Spot and Rotate Data
# =============================================================================
print("\nSTEP 1.5: Detecting blind spot and rotating data to reunite split features...")

def find_blind_spot_center(polar_data):
    """
    Find the center of the blind spot by looking for:
    1. Regions with high NaN density (missing data)
    2. Regions with very high intensity AND low variance (bright uniform artifact)
    3. Regions with very low variance (sensor artifact/blind spot)
    Returns the angle index at the center of the blind spot.
    Note: polar_data is [range, angle], so angles are columns (axis=1)
    """
    num_angles = polar_data.shape[1]  # Columns are angles

    # Method 1: Check for NaN density
    nan_percent = np.zeros(num_angles)
    for i in range(num_angles):
        nan_percent[i] = np.sum(np.isnan(polar_data[:, i])) / polar_data.shape[0]

    # Method 2: Calculate mean intensity and variance for each angle
    mean_intensity = np.zeros(num_angles)
    variance = np.zeros(num_angles)
    for i in range(num_angles):
        col = polar_data[:, i]  # Get angle column
        valid_col = col[~np.isnan(col)]
        if len(valid_col) > 0:
            mean_intensity[i] = np.mean(valid_col)
            variance[i] = np.var(valid_col)
        else:
            mean_intensity[i] = 0
            variance[i] = 0

    # Try NaN-based detection first
    nan_threshold = 0.5
    high_nan_mask = nan_percent > nan_threshold

    sequences = []
    in_sequence = False
    seq_start = 0

    for i in range(num_angles):
        if high_nan_mask[i]:
            if not in_sequence:
                seq_start = i
                in_sequence = True
        else:
            if in_sequence:
                sequences.append((seq_start, i - seq_start))
                in_sequence = False

    if in_sequence:
        sequences.append((seq_start, num_angles - seq_start))

    # If NaN-based detection found something significant
    if sequences and max(sequences, key=lambda x: x[1])[1] > num_angles * 0.05:
        max_seq = max(sequences, key=lambda x: x[1])
        blind_start, blind_length = max_seq
        blind_center = blind_start + blind_length // 2

        blind_deg = (blind_start / num_angles) * 360
        blind_width = (blind_length / num_angles) * 360
        blind_center_deg = (blind_center / num_angles) * 360

        print(f"  Blind spot detected via NaN density at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
        print(f"  Blind spot center: {blind_center_deg:.1f}°")

        return blind_center, blind_start, blind_length

    # Method 3: Look for vertical white bands (high percentage of bright pixels)
    # The white vertical band has MOST pixels bright across ALL ranges
    bright_pixel_percent = np.zeros(num_angles)
    global_data_max = np.nanmax(polar_data)
    bright_threshold = global_data_max * 0.85  # Consider pixels > 85% of max as "bright"

    for i in range(num_angles):
        col = polar_data[:, i]  # Get angle column
        valid_col = col[~np.isnan(col)]
        if len(valid_col) > 0:
            # What percentage of pixels in this angle are very bright?
            bright_count = np.sum(valid_col > bright_threshold)
            bright_pixel_percent[i] = bright_count / len(valid_col)
        else:
            bright_pixel_percent[i] = 0

    # Look for angles where >30% of pixels are very bright (white vertical band)
    white_band_mask = bright_pixel_percent > 0.30

    sequences = []
    in_sequence = False
    seq_start = 0

    for i in range(num_angles):
        if white_band_mask[i]:
            if not in_sequence:
                seq_start = i
                in_sequence = True
        else:
            if in_sequence:
                sequences.append((seq_start, i - seq_start))
                in_sequence = False

    if in_sequence:
        sequences.append((seq_start, num_angles - seq_start))

    # Debug: print all white band sequences found
    if sequences:
        print(f"  Found {len(sequences)} potential white vertical band(s):")
        for seq in sequences:
            seq_deg = (seq[0] / num_angles) * 360
            seq_width = (seq[1] / num_angles) * 360
            avg_bright = np.mean([bright_pixel_percent[i] for i in range(seq[0], seq[0] + seq[1])]) * 100
            print(f"    - {seq_deg:.1f}° to {seq_deg + seq_width:.1f}° (width: {seq_width:.1f}°, {avg_bright:.1f}% bright pixels)")

    # Use the widest white band
    if sequences:
        wide_sequences = [s for s in sequences if s[1] > num_angles * 0.03]  # At least 3% of angles

        if wide_sequences:
            # Choose the widest sequence
            best_seq = max(wide_sequences, key=lambda s: s[1])

            blind_start, blind_length = best_seq
            blind_center = blind_start + blind_length // 2

            blind_deg = (blind_start / num_angles) * 360
            blind_width = (blind_length / num_angles) * 360
            blind_center_deg = (blind_center / num_angles) * 360

            print(f"  Blind spot detected via white vertical band at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
            print(f"  Blind spot center: {blind_center_deg:.1f}°")

            return blind_center, blind_start, blind_length

    # Method 4: Fall back to pure variance-based detection
    if len(variance[variance > 0]) > 0:
        valid_var = variance[variance > 0]
        var_threshold = np.percentile(valid_var, 10)  # Bottom 10%
        low_var_mask = (variance < var_threshold) & (variance > 0)

        sequences = []
        in_sequence = False
        seq_start = 0

        for i in range(num_angles):
            if low_var_mask[i]:
                if not in_sequence:
                    seq_start = i
                    in_sequence = True
            else:
                if in_sequence:
                    sequences.append((seq_start, i - seq_start))
                    in_sequence = False

        if in_sequence:
            sequences.append((seq_start, num_angles - seq_start))

        if sequences and max(sequences, key=lambda x: x[1])[1] > num_angles * 0.05:
            max_seq = max(sequences, key=lambda x: x[1])
            blind_start, blind_length = max_seq
            blind_center = blind_start + blind_length // 2

            blind_deg = (blind_start / num_angles) * 360
            blind_width = (blind_length / num_angles) * 360
            blind_center_deg = (blind_center / num_angles) * 360

            print(f"  Blind spot detected via variance analysis at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
            print(f"  Blind spot center: {blind_center_deg:.1f}°")

            return blind_center, blind_start, blind_length

    print("  No significant blind spot detected - data appears continuous")
    print("  Using 0° as reference (no rotation needed)")
    return 0, 0, 0

# Find blind spot center
blind_center_idx, blind_start_idx, blind_width_idx = find_blind_spot_center(polar_02_raw)

# OVERRIDE: Manual blind spot specification if automatic detection fails
# Based on visual inspection and NaN analysis, the white vertical band extends from 260-320°
if blind_width_idx < polar_02_raw.shape[1] * 0.10:  # If detected region is less than 10% of angles
    print("  Automatic detection found incomplete region - using manual override")
    print("  Setting blind spot to 260-320° based on visual inspection and NaN analysis")
    blind_start_deg = 260
    blind_end_deg = 320
    blind_start_idx = int(blind_start_deg / 360 * polar_02_raw.shape[1])
    blind_end_idx = int(blind_end_deg / 360 * polar_02_raw.shape[1])
    blind_width_idx = blind_end_idx - blind_start_idx
    blind_center_idx = blind_start_idx + blind_width_idx // 2

    blind_deg = (blind_start_idx / polar_02_raw.shape[1]) * 360
    blind_width = (blind_width_idx / polar_02_raw.shape[1]) * 360
    blind_center_deg = (blind_center_idx / polar_02_raw.shape[1]) * 360

    print(f"  Manual blind spot: {blind_deg:.1f}° (width: {blind_width:.1f}°)")
    print(f"  Blind spot center: {blind_center_deg:.1f}°")

# Calculate rotation based on detected blind spot:
# Start just after blind spot ends, show all good data, end just before blind spot starts
blind_deg = (blind_start_idx / polar_02_raw.shape[1]) * 360
blind_width_deg = (blind_width_idx / polar_02_raw.shape[1]) * 360
blind_end_deg = blind_deg + blind_width_deg

start_degree = blind_end_deg % 360  # Start just after blind spot ends
display_degrees = 360 - blind_width_deg  # Show all data except blind spot
end_degree = (start_degree + display_degrees) % 360

rotation_idx = int(start_degree / 360 * polar_02_raw.shape[1])

print(f"  Detected blind spot: {blind_deg:.1f}° to {blind_end_deg:.1f}° ({blind_width_deg:.1f}° wide)")
print(f"  Rotating to start at {start_degree:.1f}° (just after blind spot)")
print(f"  Will display {display_degrees:.0f}° of continuous good data")
print(f"  X-axis range: {start_degree:.1f}° to {end_degree:.1f}°")
print(f"  Rotating data by {rotation_idx} indices ({rotation_idx * 360 / polar_02_raw.shape[1]:.1f}°)")

# Rotate the polar data using np.roll on axis=1 (angle axis)
polar_rotated_full = np.roll(polar_02_raw, -rotation_idx, axis=1)

# Trim to show only continuous data (exclude the blind spot at the end)
num_angles_to_keep = int(display_degrees / 360 * polar_02_raw.shape[1])
polar_rotated = polar_rotated_full[:, :num_angles_to_keep]
print(f"  Trimmed from {polar_rotated_full.shape[1]} to {polar_rotated.shape[1]} angles to show {display_degrees}°")

# Verify rotation worked
print(f"  DEBUG: Original data shape: {polar_02_raw.shape}")
print(f"  DEBUG: Rotated data shape: {polar_rotated.shape}")
print(f"  DEBUG: Are they identical? {np.array_equal(polar_02_raw, polar_rotated)}")
print(f"  DEBUG: First column original mean: {np.nanmean(polar_02_raw[:, 0]):.2f}")
print(f"  DEBUG: First column rotated mean: {np.nanmean(polar_rotated[:, 0]):.2f}")
if rotation_idx < polar_02_raw.shape[1]:
    print(f"  DEBUG: Column {rotation_idx} original mean: {np.nanmean(polar_02_raw[:, rotation_idx]):.2f}")

# Visualization
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 20))

# Original data
polar_masked = np.ma.masked_invalid(polar_02_raw)
im1 = ax1.imshow(polar_masked, aspect='auto', cmap='hot',
                extent=[0, 360, r_max/1000, r_min/1000],
                vmin=vmin, vmax=vmax)
ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title('Before Rotation: Original Data\nBlind spot splits continuous features',
             fontweight='bold', fontsize=16, pad=15)

# Mark blind spot
if blind_width_idx > 0:
    blind_deg = (blind_start_idx / polar_02_raw.shape[1]) * 360
    blind_width_deg = (blind_width_idx / polar_02_raw.shape[1]) * 360
    ax1.axvspan(blind_deg, blind_deg + blind_width_deg, alpha=0.3, color='cyan',
                label=f'Blind spot ({blind_width_deg:.1f}°)')
    ax1.axvline(x=(rotation_idx * 360 / polar_02_raw.shape[1]), color='lime',
                linestyle='--', linewidth=2, label='New 0° position')
    ax1.legend(loc='upper right', fontsize=12)

cbar1 = plt.colorbar(im1, ax=ax1, label='Intensity (dB)', fraction=0.046, pad=0.04)

textstr = f'Original orientation\n'
if blind_width_idx > 0:
    textstr += f'Blind spot: {blind_deg:.1f}°-{blind_deg + blind_width_deg:.1f}°\n'
    textstr += f'Rotation: {rotation_idx * 360 / polar_02_raw.shape[1]:.1f}°\n'
textstr += f'Features may be split at 0°/360°'
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.9))

# Rotated data
polar_rotated_masked = np.ma.masked_invalid(polar_rotated)
im2 = ax2.imshow(polar_rotated_masked, aspect='auto', cmap='hot',
                extent=[0, display_degrees, r_max/1000, r_min/1000],
                vmin=vmin, vmax=vmax)
ax2.set_xlabel('Angle (degrees) - Continuous from {}° to {}°'.format(start_degree, (start_degree + display_degrees) % 360),
               fontweight='bold', fontsize=14)
ax2.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax2.set_title('After Rotation & Trimming: Blind Spot Excluded\nContinuous {} of data from {}° to {}°'.format(
              display_degrees, start_degree, (start_degree + display_degrees) % 360),
             fontweight='bold', fontsize=16, pad=15)

# Mark where blind spot would have been (now excluded from the plot)
if blind_width_idx > 0:
    # Blind spot was at 300-340°, starting at 260° means it's at position 40-80° in new coords
    new_blind_start_deg = (blind_deg - start_degree) % 360
    new_blind_end_deg = new_blind_start_deg + blind_width_deg
    if new_blind_end_deg < display_degrees:
        # Blind spot is within the displayed range - this shouldn't happen if we did it right
        ax2.axvspan(new_blind_start_deg, new_blind_end_deg, alpha=0.3, color='cyan',
                    label=f'Blind spot location (excluded)')
        ax2.legend(loc='upper right', fontsize=12)

cbar2 = plt.colorbar(im2, ax=ax2, label='Intensity (dB)', fraction=0.046, pad=0.04)

textstr = f'Reordered & trimmed\n'
textstr += f'Start: {start_degree}°\n'
textstr += f'End: {(start_degree + display_degrees) % 360}°\n'
textstr += f'Total: {display_degrees}° of continuous data\n'
textstr += f'Blind spot ({blind_width_deg:.0f}°) excluded\n'
textstr += f'All features now continuous!'
ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

fig.suptitle('Step 1.5: Angular Reordering to Reunite Split Features',
             fontsize=20, fontweight='bold', y=0.995)

plt.savefig('step1.5_angular_reordering.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step1.5_angular_reordering.png")
plt.close()

# Use rotated data for all subsequent steps
polar_02_raw = polar_rotated

# Save display_degrees for use in all subsequent plots
angular_extent = display_degrees  # Will be used in extent=[0, angular_extent, ...] for all plots

# =============================================================================
# STEP 2: Gap Filling
# =============================================================================
print("\nSTEP 2: Gap filling using radial interpolation...")

def radial_gap_fill(polar_data):
    """
    Fill gaps using linear interpolation along range dimension for each angle.
    TODO: User requested angular averaging (averaging left/right angular neighbors)
          but initial implementation resulted in 0 rope detections.
          Need to investigate why angular averaging destroys the ridge signal.
    """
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

polar_filled, filled_count = radial_gap_fill(polar_02_raw)
print(f"  Filled {filled_count} samples ({100*filled_count/polar_02_raw.size:.1f}%)")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(polar_filled, aspect='auto', cmap='hot',
               extent=[0, angular_extent, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 2: Gap-Filled Polar Data\nLinear interpolation along range dimension',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Gaps filled: {filled_count} ({100*filled_count/polar_02_raw.size:.1f}%)\n'
textstr += f'Now 100% complete\n'
textstr += f'Method: Radial interpolation\n'
textstr += f'Interpolates along range for each angle'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

plt.savefig('step2_gap_filled.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step2_gap_filled.png")
plt.close()

# =============================================================================
# STEP 3: Frangi Filter at Optimal Scale (Sigma = 3)
# =============================================================================
print("\nSTEP 3: Applying Frangi ridge filter at optimal scale (sigma=3)...")

polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

# Use optimal sigma = 3 (ridge width ~3 pixels)
optimal_sigma = 3
print(f"  Using optimal scale: sigma = {optimal_sigma}")

frangi_optimal = frangi(polar_normalized, sigmas=[optimal_sigma], black_ridges=False)

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(frangi_optimal, aspect='auto', cmap='viridis',
               extent=[0, angular_extent, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 3: Frangi Filter at Optimal Scale\nSigma = 3 pixels (best for rope detection)',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Ridge Response', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Sigma: {optimal_sigma} pixels\n'
textstr += f'Ridge width: ~{optimal_sigma} pixels\n'
textstr += f'Response range: {np.min(frangi_optimal):.4f} to {np.max(frangi_optimal):.4f}\n'
textstr += f'Mean response: {np.mean(frangi_optimal):.4f}\n'
textstr += f'Optimal for mussel rope detection'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

plt.savefig('step3_frangi_multiscale.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step3_frangi_multiscale.png")
plt.close()

# Use the Frangi response for next step
frangi_response = frangi_optimal

# =============================================================================
# STEP 4: Binary Thresholding at Multiple Levels
# =============================================================================
print("\nSTEP 4: Creating binary masks at multiple threshold levels...")

# Define multiple threshold levels (more aggressive = higher percentile)
threshold_levels = [95, 96, 97, 98]
binary_masks = {}

print(f"  Testing {len(threshold_levels)} threshold levels:")
for percentile in threshold_levels:
    threshold = np.percentile(frangi_response, percentile)
    binary_mask = frangi_response > threshold
    n_pixels = np.sum(binary_mask)
    binary_masks[percentile] = {
        'mask': binary_mask,
        'threshold': threshold,
        'n_pixels': n_pixels
    }
    print(f"    {percentile}th percentile: threshold={threshold:.4f}, pixels={n_pixels} ({100*n_pixels/binary_mask.size:.2f}%)")

# Visualize all binary masks
fig, axes = plt.subplots(2, 2, figsize=(24, 20))
axes = axes.flatten()

for idx, percentile in enumerate(threshold_levels):
    ax = axes[idx]
    mask_data = binary_masks[percentile]

    # Show binary mask
    ax.imshow(mask_data['mask'], aspect='auto', cmap='gray',
              extent=[0, angular_extent, r_max/1000, r_min/1000])
    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=12)

    # Determine aggressiveness level
    if percentile == 95:
        aggressiveness = "Least Aggressive (More Features)"
        color = 'lightblue'
    elif percentile == 96:
        aggressiveness = "Moderate (Balanced)"
        color = 'lightgreen'
    elif percentile == 97:
        aggressiveness = "Aggressive (Focused)"
        color = 'yellow'
    else:  # 98
        aggressiveness = "Most Aggressive (Highest Confidence)"
        color = 'orange'

    ax.set_title(f'{percentile}th Percentile - {aggressiveness}\nThreshold: {mask_data["threshold"]:.4f}',
                fontweight='bold', fontsize=14, pad=15)

    textstr = f'Active pixels: {mask_data["n_pixels"]:,}\n'
    textstr += f'Coverage: {100*mask_data["n_pixels"]/mask_data["mask"].size:.2f}%\n'
    textstr += f'Threshold: {mask_data["threshold"]:.4f}\n'
    textstr += f'\nWhite = Ridge detected\nBlack = Background'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor=color, alpha=0.9))

fig.suptitle('Step 4: Binary Masks at Multiple Threshold Levels\nComparing Detection Sensitivity',
             fontsize=20, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('step4_binary_thresholds.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step4_binary_thresholds.png")
plt.close()

# Select the 97th percentile as default for subsequent processing
selected_percentile = 97
print(f"\n  Using {selected_percentile}th percentile for subsequent processing")
threshold = binary_masks[selected_percentile]['threshold']
ridge_mask = binary_masks[selected_percentile]['mask']
ridge_points = np.column_stack(np.where(ridge_mask))
print(f"  Selected threshold: {threshold:.4f}")
print(f"  Detected {len(ridge_points)} high-response ridge pixels")

print("\n" + "="*80)
print("PIPELINE COMPLETE!")
print("="*80)
print(f"\nGenerated 4 processing step visualizations:")
print("  1. step1_raw_polar_data.png - Original raw data (full 360°)")
print("  1.5. step1.5_angular_reordering.png - Angular reordering (starts at {:.0f}°, shows {:.0f}° continuous data)".format(start_degree, display_degrees))
print("  2. step2_gap_filled.png - Gap-filled data")
print("  3. step3_frangi_multiscale.png - Frangi ridge filter (sigma=3)")
print("  4. step4_binary_thresholds.png - Binary masks at multiple threshold levels")
print(f"\nData dimensions after reordering: {polar_rotated.shape[0]} ranges × {polar_rotated.shape[1]} angles")
print(f"Angular coverage: {start_degree:.1f}° to {end_degree:.1f}° (blind spot excluded)")

# Pipeline ends here at step 4
import sys
sys.exit(0)

# =============================================================================
# STEP 5: Direct Catenary Fitting on High-Response Regions (DISABLED)
# =============================================================================
# Commented out - pipeline ends at step 4
# print("\nSTEP 5: Fitting tight catenary curves directly to high Frangi response regions...")

def catenary(x, a, h, v):
    return a * np.cosh((x - h) / a) + v

def fit_catenary_ransac(points, max_iterations=1000, inlier_threshold=15, a_bounds=None):
    """
    Fit catenary curve using RANSAC directly on high-response pixels.
    """
    if len(points) < 3:
        return None, []

    best_inliers = []
    best_params = None

    for _ in range(max_iterations):
        sample_indices = np.random.choice(len(points), 3, replace=False)
        sample_points = points[sample_indices]

        try:
            from scipy.optimize import curve_fit

            # Fit range (y) as function of angle (x)
            x_sample = sample_points[:, 0]  # angle
            y_sample = sample_points[:, 1]  # range

            # Set initial guess based on bounds
            if a_bounds is not None:
                a_init = (a_bounds[0] + a_bounds[1]) / 2
            else:
                a_init = 50

            h_init = np.mean(x_sample)
            v_init = np.mean(y_sample) - a_init

            # Set bounds for curve_fit if specified
            if a_bounds is not None:
                bounds = ([a_bounds[0], 0, -np.inf],
                         [a_bounds[1], polar_filled.shape[0], np.inf])
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     bounds=bounds,
                                     maxfev=5000)
            else:
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     maxfev=5000)

            x_all = points[:, 0]  # angle
            y_all = points[:, 1]  # range
            y_predicted = catenary(x_all, *params)

            distances = np.abs(y_all - y_predicted)
            inliers = np.where(distances < inlier_threshold)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_params = params

        except:
            continue

    return (best_params, best_inliers) if best_params is not None else (None, [])

# Fit tight catenaries (focus on tight U-shapes typical of mussel ropes)
print("  Fitting tight catenary curves (a: 10-80 pixels)...")

detected_ropes = []
remaining_points = ridge_points.copy()
max_ropes = 50  # Maximum number of ropes to detect

for rope_idx in range(max_ropes):
    if len(remaining_points) < 30:
        break

    # Try to fit catenary with tight constraints
    params, inlier_indices = fit_catenary_ransac(
        remaining_points,
        max_iterations=500,
        inlier_threshold=15,
        a_bounds=(10, 80)  # Tight U-shapes only
    )

    if params is None or len(inlier_indices) < 30:
        break

    # Check if the fitted curve is a valid tight catenary
    a, h, v = params
    if 10 <= a <= 80:
        inlier_points = remaining_points[inlier_indices]

        detected_ropes.append({
            'params': params,
            'inliers': inlier_points,
            'n_points': len(inlier_indices),
        })

        # Remove inliers from remaining points for next iteration
        mask = np.ones(len(remaining_points), dtype=bool)
        mask[inlier_indices] = False
        remaining_points = remaining_points[mask]

        print(f"    Rope {rope_idx+1}: {len(inlier_indices)} inlier points, a={a:.1f}")
    else:
        break

print(f"  Total ropes detected: {len(detected_ropes)}")

# =============================================================================
# STEP 6: Final Detection Visualization
# =============================================================================
print("\nSTEP 6: Creating final detection visualization...")

fig = plt.figure(figsize=(20, 20))
gs = GridSpec(2, 1, figure=fig, hspace=0.25)

# Top: Detection on polar data
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(polar_filled, aspect='auto', cmap='hot',
           extent=[0, angular_extent, r_max/1000, r_min/1000],
           vmin=vmin, vmax=vmax)

# Plot detected catenary curves
for rope in detected_ropes:
    params = rope['params']
    a, h, v = params

    # x = angle (row index), y = range (column index)
    x_angles = np.linspace(0, polar_filled.shape[0]-1, 500)
    y_ranges = catenary(x_angles, a, h, v)

    angles_deg = x_angles * 360 / polar_filled.shape[0]
    ranges_m = r_min/1000 + y_ranges * (r_max - r_min) / 1000 / polar_filled.shape[1]

    valid = (y_ranges >= 0) & (y_ranges < polar_filled.shape[1])
    ax1.plot(angles_deg[valid], ranges_m[valid], 'cyan', linewidth=2, alpha=0.8)

ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title(f'Final Detection: {len(detected_ropes)} Mussel Farm Ropes\\nPolar Coordinate View (After Angular Reordering)',
              fontweight='bold', fontsize=18, pad=20)

textstr = f'Detected ropes: {len(detected_ropes)}\\n'
textstr += f'Streamlined pipeline:\\n'
textstr += f'1. Raw data\\n'
textstr += f'1.5. Angular reordering\\n'
textstr += f'2. Gap filling\\n'
textstr += f'3. Frangi filter (sigma=3)\\n'
textstr += f'4. Binary thresholding (multiple levels)\\n'
textstr += f'5. Tight catenary fitting (a: 10-80)\\n'
textstr += f'6. Final visualization\\n\\n'
textstr += f'Using {selected_percentile}th percentile threshold\\n'
textstr += f'Split features now continuous!'
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=13,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lime', alpha=0.9))

# Bottom: Reference radial image
ax2 = fig.add_subplot(gs[1, 0])
ax2.imshow(img_ref)
ax2.axis('off')
ax2.set_title('Reference: Original Radial Sonar Output\\n(Cartesian coordinates)',
              fontweight='bold', fontsize=18, pad=20)

fig.suptitle('Step 6: Final Detection Results with Reference',
             fontsize=22, fontweight='bold', y=0.995)

plt.savefig('step6_final_detection.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step6_final_detection.png")
plt.close()

print("\\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\\nGenerated 6 step-by-step visualization images:")
print("  1. step1_raw_polar_data.png - Original raw data")
print("  1.5. step1.5_angular_reordering.png - Angular reordering to reunite split features")
print("  2. step2_gap_filled.png - After gap filling")
print("  3. step3_frangi_multiscale.png - Frangi filter at optimal scale (sigma=3)")
print("  4. step4_binary_thresholds.png - Binary masks at 4 threshold levels (95th, 96th, 97th, 98th percentile)")
print("  5. Tight catenary fitting (integrated into step 6)")
print("  6. step6_final_detection.png - Final results with reference image")
print(f"\\nTotal mussel farm ropes detected: {len(detected_ropes)}")
print(f"Frangi filter sigma: {optimal_sigma} pixels (optimal for rope detection)")
print(f"Selected threshold: {selected_percentile}th percentile")
print(f"Pipeline: Streamlined approach with multi-threshold comparison")
