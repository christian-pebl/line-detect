import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Load data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']

data_04 = np.load(npz_scan04)
polar_04_raw = data_04['polar_db']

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

# Apply gap filling
print("Filling gaps...")
polar_02_filled = radial_gap_fill(polar_02_raw)
polar_04_filled = radial_gap_fill(polar_04_raw)

# Calculate variance across range for each angle (after gap filling)
# Low variance = heavily interpolated (blind spot)
variance_02 = np.zeros(polar_02_raw.shape[0])
variance_04 = np.zeros(polar_04_raw.shape[0])

for i in range(polar_02_raw.shape[0]):
    variance_02[i] = np.var(polar_02_filled[i, :])

for i in range(polar_04_raw.shape[0]):
    variance_04[i] = np.var(polar_04_filled[i, :])

# Plot variance distribution
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

angles_02 = np.arange(polar_02_raw.shape[0]) * 360 / polar_02_raw.shape[0]
angles_04 = np.arange(polar_04_raw.shape[0]) * 360 / polar_04_raw.shape[0]

ax1.plot(angles_02, variance_02, 'b-', linewidth=2)
ax1.set_xlabel('Angle (degrees)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Variance across range', fontsize=14, fontweight='bold')
ax1.set_title('SCAN02: Intensity Variance per Angle (low variance = blind spot)', fontsize=16, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 360)

# Mark regions with low variance
threshold_02 = np.percentile(variance_02, 10)  # Bottom 10%
low_var_mask = variance_02 < threshold_02
ax1.axhline(y=threshold_02, color='r', linestyle='--', label=f'10th percentile: {threshold_02:.1f}')
ax1.fill_between(angles_02, 0, np.max(variance_02), where=low_var_mask, alpha=0.3, color='red', label='Low variance regions')

# Find longest continuous low-variance region
min_idx_02 = np.argmin(variance_02)
min_angle_02 = min_idx_02 * 360 / polar_02_raw.shape[0]
ax1.axvline(x=min_angle_02, color='g', linestyle=':', linewidth=2)
ax1.text(min_angle_02, variance_02[min_idx_02], f'Min: {min_angle_02:.1f}°', fontsize=12)
ax1.legend()

ax2.plot(angles_04, variance_04, 'r-', linewidth=2)
ax2.set_xlabel('Angle (degrees)', fontsize=14, fontweight='bold')
ax2.set_ylabel('Variance across range', fontsize=14, fontweight='bold')
ax2.set_title('SCAN04: Intensity Variance per Angle (low variance = blind spot)', fontsize=16, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 360)

threshold_04 = np.percentile(variance_04, 10)
low_var_mask = variance_04 < threshold_04
ax2.axhline(y=threshold_04, color='r', linestyle='--', label=f'10th percentile: {threshold_04:.1f}')
ax2.fill_between(angles_04, 0, np.max(variance_04), where=low_var_mask, alpha=0.3, color='red', label='Low variance regions')

min_idx_04 = np.argmin(variance_04)
min_angle_04 = min_idx_04 * 360 / polar_04_raw.shape[0]
ax2.axvline(x=min_angle_04, color='g', linestyle=':', linewidth=2)
ax2.text(min_angle_04, variance_04[min_idx_04], f'Min: {min_angle_04:.1f}°', fontsize=12)
ax2.legend()

plt.tight_layout()
plt.savefig('blind_spot_variance_debug.png', dpi=150, bbox_inches='tight')
print(f"Saved: blind_spot_variance_debug.png")

print(f"\nSCAN02:")
print(f"  Min variance: {variance_02[min_idx_02]:.2f} at angle {min_angle_02:.1f}°")
print(f"  Max variance: {np.max(variance_02):.2f} at angle {np.argmax(variance_02) * 360 / polar_02_raw.shape[0]:.1f}°")
print(f"  Mean variance: {np.mean(variance_02):.2f}")

print(f"\nSCAN04:")
print(f"  Min variance: {variance_04[min_idx_04]:.2f} at angle {min_angle_04:.1f}°")
print(f"  Max variance: {np.max(variance_04):.2f} at angle {np.argmax(variance_04) * 360 / polar_04_raw.shape[0]:.1f}°")
print(f"  Mean variance: {np.mean(variance_04):.2f}")

# Find continuous low-variance region
print(f"\nLooking for continuous low-variance regions...")

def find_longest_low_variance_region(variance, threshold):
    low_var = variance < threshold
    sequences = []
    in_seq = False
    seq_start = 0

    for i in range(len(variance)):
        if low_var[i]:
            if not in_seq:
                seq_start = i
                in_seq = True
        else:
            if in_seq:
                sequences.append((seq_start, i - seq_start))
                in_seq = False

    if in_seq:
        sequences.append((seq_start, len(variance) - seq_start))

    if sequences:
        return max(sequences, key=lambda x: x[1])
    return (0, 0)

start_02, length_02 = find_longest_low_variance_region(variance_02, threshold_02)
print(f"SCAN02: Longest low-variance region: {start_02 * 360 / polar_02_raw.shape[0]:.1f}° to {(start_02 + length_02) * 360 / polar_02_raw.shape[0]:.1f}° (width: {length_02 * 360 / polar_02_raw.shape[0]:.1f}°)")

start_04, length_04 = find_longest_low_variance_region(variance_04, threshold_04)
print(f"SCAN04: Longest low-variance region: {start_04 * 360 / polar_04_raw.shape[0]:.1f}° to {(start_04 + length_04) * 360 / polar_04_raw.shape[0]:.1f}° (width: {length_04 * 360 / polar_04_raw.shape[0]:.1f}°)")
