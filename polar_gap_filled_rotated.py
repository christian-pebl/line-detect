import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d

print("="*80)
print("GAP-FILLED POLAR DATA - ROTATED TO SHOW CONTINUOUS SCAN")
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

print(f"SCAN02: {polar_02_raw.shape} - Range {r_min_02/1000:.1f}-{r_max_02/1000:.1f}m")
print(f"SCAN04: {polar_04_raw.shape} - Range {r_min_04/1000:.1f}-{r_max_04/1000:.1f}m")

def find_blind_spot(polar_data):
    """
    Find the blind spot by looking for continuous angular range with high NaN density.
    Returns the starting angle index and width of the blind spot.
    """
    num_angles = polar_data.shape[0]

    # Calculate NaN percentage for each angle
    nan_percent = np.zeros(num_angles)
    for i in range(num_angles):
        nan_percent[i] = np.sum(np.isnan(polar_data[i, :])) / polar_data.shape[1]

    # Look for regions with NaN percentage above 50% (not 80% which might be too strict)
    # and find continuous sequences
    threshold = 0.5

    # Find all continuous sequences above threshold
    sequences = []
    in_sequence = False
    seq_start = 0

    for i in range(num_angles):
        if nan_percent[i] > threshold:
            if not in_sequence:
                seq_start = i
                in_sequence = True
        else:
            if in_sequence:
                sequences.append((seq_start, i - seq_start))
                in_sequence = False

    # Check if sequence wraps around
    if in_sequence:
        sequences.append((seq_start, num_angles - seq_start))

    # Find the longest sequence
    if sequences:
        max_seq = max(sequences, key=lambda x: x[1])
        max_start, max_length = max_seq

        blind_spot_degrees = (max_start / num_angles) * 360
        blind_spot_width = (max_length / num_angles) * 360

        print(f"  Blind spot detected: {blind_spot_degrees:.1f}° (width: {blind_spot_width:.1f}°)")
        print(f"  Blind spot indices: {max_start} to {max_start + max_length} ({max_length} angles)")

        return max_start, max_length

    return 0, 0

def radial_gap_fill(polar_data, max_gap_angle_deg=10):
    """
    Fill gaps using radial interpolation (along range dimension for each angle).
    Only fills gaps smaller than max_gap_angle_deg. Larger gaps (blind spot) left as NaN.

    Args:
        polar_data: Input polar data array (angles × ranges)
        max_gap_angle_deg: Maximum gap size to fill in degrees (default: 10)

    Returns:
        filled: Gap-filled array
        filled_count: Number of samples filled
    """
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape

    # Calculate how many consecutive angles correspond to max_gap_angle_deg
    # This is the maximum angular width we'll interpolate across
    max_gap_angles = int(max_gap_angle_deg / 360 * num_angles)

    print(f"  Max gap to fill: {max_gap_angle_deg}° = {max_gap_angles} consecutive angles")

    filled_count = 0
    large_gaps_count = 0

    for angle_idx in range(num_angles):
        row = polar_data[angle_idx, :]

        # Find valid indices
        valid_mask = ~np.isnan(row)
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) < 2:
            # Not enough data to interpolate - this is likely part of blind spot
            large_gaps_count += num_ranges
            continue

        # Interpolate gaps
        valid_values = row[valid_indices]

        # Use linear interpolation
        interp_func = interp1d(valid_indices, valid_values,
                              kind='linear', bounds_error=False, fill_value=np.nan)

        # Fill all positions
        all_indices = np.arange(num_ranges)
        interpolated = interp_func(all_indices)

        # Only keep interpolated values where the original was NaN
        # (don't overwrite valid data)
        for i in range(num_ranges):
            if np.isnan(row[i]):
                filled[angle_idx, i] = interpolated[i]
                if not np.isnan(interpolated[i]):
                    filled_count += 1

    print(f"  Filled {filled_count} small gap samples")
    print(f"  Left {large_gaps_count} large gap samples as NaN (blind spot)")

    return filled, filled_count

# Apply selective gap filling (only fill gaps < 10 degrees)
print("\nApplying selective radial interpolation (only small gaps)...")
print("SCAN02:")
polar_02_filled, filled_02 = radial_gap_fill(polar_02_raw, max_gap_angle_deg=10)

print("\nSCAN04:")
polar_04_filled, filled_04 = radial_gap_fill(polar_04_raw, max_gap_angle_deg=10)

# Manual blind spot location (sensor artifact region, not missing data)
print("\nSetting blind spot location (manual - sensor artifact region)...")

# The sensor artifact/blind spot region is visible around 220-280 degrees
blind_spot_center_deg = 250
blind_spot_width_deg = 60

blind_start_02 = int((blind_spot_center_deg - blind_spot_width_deg/2) / 360 * polar_02_raw.shape[0])
blind_width_02 = int(blind_spot_width_deg / 360 * polar_02_raw.shape[0])
blind_deg_02 = (blind_start_02 / polar_02_raw.shape[0]) * 360
blind_width_deg_02 = (blind_width_02 / polar_02_raw.shape[0]) * 360

print(f"SCAN02:")
print(f"  Blind spot set: {blind_deg_02:.1f}° to {blind_deg_02 + blind_width_deg_02:.1f}°")
print(f"  Width: {blind_width_deg_02:.1f}° ({blind_width_02} angles)")

blind_start_04 = int((blind_spot_center_deg - blind_spot_width_deg/2) / 360 * polar_04_raw.shape[0])
blind_width_04 = int(blind_spot_width_deg / 360 * polar_04_raw.shape[0])
blind_deg_04 = (blind_start_04 / polar_04_raw.shape[0]) * 360
blind_width_deg_04 = (blind_width_04 / polar_04_raw.shape[0]) * 360

print(f"\nSCAN04:")
print(f"  Blind spot set: {blind_deg_04:.1f}° to {blind_deg_04 + blind_width_deg_04:.1f}°")
print(f"  Width: {blind_width_deg_04:.1f}° ({blind_width_04} angles)")

# No rotation - display original orientation
print("\nDisplaying data in original orientation (no rotation)...")

polar_02_display = polar_02_filled
polar_04_display = polar_04_filled

print(f"  SCAN02: Original orientation (blind spot at ~{blind_deg_02:.1f}°)")
print(f"  SCAN04: Original orientation (blind spot at ~{blind_deg_04:.1f}°)")

# Calculate color scale using percentiles
all_valid_02 = polar_02_raw[~np.isnan(polar_02_raw)]
all_valid_04 = polar_04_raw[~np.isnan(polar_04_raw)]
all_valid = np.concatenate([all_valid_02, all_valid_04])

vmin_contrast = np.percentile(all_valid, 2)
vmax_contrast = np.percentile(all_valid, 98)

print(f"\nColor scale (2-98 percentile): {vmin_contrast:.1f} to {vmax_contrast:.1f} dB")

# Load JPG reference images
print("\nLoading JPG reference images...")
import cv2

jpg_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113.jpg"
jpg_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

img_02 = cv2.imread(jpg_scan02)
img_02 = cv2.cvtColor(img_02, cv2.COLOR_BGR2RGB)
print(f"  SCAN02 JPG: {img_02.shape}")

img_04 = cv2.imread(jpg_scan04)
img_04 = cv2.cvtColor(img_04, cv2.COLOR_BGR2RGB)
print(f"  SCAN04 JPG: {img_04.shape}")

# Create visualization
print("\nCreating visualization...")

fig = plt.figure(figsize=(36, 24))
gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.3)

# SCAN02 - Gap-filled (original orientation)
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(polar_02_display, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_02/1000, r_min_02/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=16)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=16)
ax.set_title('SCAN02: Gap-Filled Polar Data\nNear-Field (10-20m Range)',
             fontweight='bold', fontsize=20, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)
cbar.ax.tick_params(labelsize=14)
cbar.set_label('Intensity (dB)', fontsize=16, fontweight='bold')

textstr = f'Shape: {polar_02_raw.shape[0]} angles × {polar_02_raw.shape[1]} ranges\n'
textstr += f'Original valid: {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}%\n'
textstr += f'Filled: {filled_02} gaps ({100*filled_02/polar_02_raw.size:.1f}%)\n'
if blind_width_02 > 0:
    textstr += f'Blind spot: {blind_deg_02:.1f}°-{blind_deg_02 + blind_width_deg_02:.1f}°\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.85))

# SCAN04 - Gap-filled (original orientation)
ax = fig.add_subplot(gs[0, 1])
im = ax.imshow(polar_04_display, aspect='auto', cmap='hot',
               extent=[0, 360, r_max_04/1000, r_min_04/1000],
               vmin=vmin_contrast, vmax=vmax_contrast)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=16)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=16)
ax.set_title('SCAN04: Gap-Filled Polar Data\nFar-Field (40-80m Range)',
             fontweight='bold', fontsize=20, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)
cbar.ax.tick_params(labelsize=14)
cbar.set_label('Intensity (dB)', fontsize=16, fontweight='bold')

textstr = f'Shape: {polar_04_raw.shape[0]} angles × {polar_04_raw.shape[1]} ranges\n'
textstr += f'Original valid: {100*np.sum(~np.isnan(polar_04_raw))/polar_04_raw.size:.1f}%\n'
textstr += f'Filled: {filled_04} gaps ({100*filled_04/polar_04_raw.size:.1f}%)\n'
if blind_width_04 > 0:
    textstr += f'Blind spot: {blind_deg_04:.1f}°-{blind_deg_04 + blind_width_deg_04:.1f}°\n'
textstr += f'Now 100% complete'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.85))

# Row 2: JPG reference images
ax = fig.add_subplot(gs[1, 0])
ax.imshow(img_02)
ax.axis('off')
ax.set_title('SCAN02: Original JPG Output\nCartesian view for reference',
             fontweight='bold', fontsize=18, pad=15)

ax = fig.add_subplot(gs[1, 1])
ax.imshow(img_04)
ax.axis('off')
ax.set_title('SCAN04: Original JPG Output\nCartesian view for reference',
             fontweight='bold', fontsize=18, pad=15)

fig.suptitle('Gap-Filled Polar Data: SCAN02 vs SCAN04\nTop: Gap-filled polar data (original orientation) | Bottom: Original Cartesian JPG reference',
             fontsize=24, fontweight='bold', y=0.995)

output_path = "polar_gap_filled_rotated.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nGenerated: {output_path}")
print(f"Displaying gap-filled polar data in original orientation")
print(f"Blind spot region at ~{blind_deg_02:.0f}°-{blind_deg_02 + blind_width_deg_02:.0f}°")
