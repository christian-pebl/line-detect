import numpy as np
import matplotlib.pyplot as plt

# Load data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']

data_04 = np.load(npz_scan04)
polar_04_raw = data_04['polar_db']

# Calculate NaN percentage for each angle
nan_percent_02 = np.zeros(polar_02_raw.shape[0])
for i in range(polar_02_raw.shape[0]):
    nan_percent_02[i] = np.sum(np.isnan(polar_02_raw[i, :])) / polar_02_raw.shape[1]

nan_percent_04 = np.zeros(polar_04_raw.shape[0])
for i in range(polar_04_raw.shape[0]):
    nan_percent_04[i] = np.sum(np.isnan(polar_04_raw[i, :])) / polar_04_raw.shape[1]

# Plot the NaN distribution
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

angles_02 = np.arange(polar_02_raw.shape[0]) * 360 / polar_02_raw.shape[0]
angles_04 = np.arange(polar_04_raw.shape[0]) * 360 / polar_04_raw.shape[0]

ax1.plot(angles_02, nan_percent_02 * 100, 'b-', linewidth=2)
ax1.axhline(y=50, color='r', linestyle='--', label='50% threshold')
ax1.set_xlabel('Angle (degrees)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Gap Density (%)', fontsize=14, fontweight='bold')
ax1.set_title('SCAN02: Gap Density per Angle', fontsize=16, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim(0, 360)
ax1.set_ylim(0, 100)

# Mark the peak
max_idx_02 = np.argmax(nan_percent_02)
max_angle_02 = max_idx_02 * 360 / polar_02_raw.shape[0]
ax1.axvline(x=max_angle_02, color='g', linestyle=':', linewidth=2, label=f'Peak at {max_angle_02:.1f}°')
ax1.text(max_angle_02, nan_percent_02[max_idx_02] * 100,
         f'{nan_percent_02[max_idx_02]*100:.1f}%', fontsize=12)

ax2.plot(angles_04, nan_percent_04 * 100, 'r-', linewidth=2)
ax2.axhline(y=50, color='r', linestyle='--', label='50% threshold')
ax2.set_xlabel('Angle (degrees)', fontsize=14, fontweight='bold')
ax2.set_ylabel('Gap Density (%)', fontsize=14, fontweight='bold')
ax2.set_title('SCAN04: Gap Density per Angle', fontsize=16, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_xlim(0, 360)
ax2.set_ylim(0, 100)

max_idx_04 = np.argmax(nan_percent_04)
max_angle_04 = max_idx_04 * 360 / polar_04_raw.shape[0]
ax2.axvline(x=max_angle_04, color='g', linestyle=':', linewidth=2, label=f'Peak at {max_angle_04:.1f}°')
ax2.text(max_angle_04, nan_percent_04[max_idx_04] * 100,
         f'{nan_percent_04[max_idx_04]*100:.1f}%', fontsize=12)

plt.tight_layout()
plt.savefig('blind_spot_detection_debug.png', dpi=150, bbox_inches='tight')
print(f"Saved: blind_spot_detection_debug.png")

print(f"\nSCAN02:")
print(f"  Max gap density: {nan_percent_02[max_idx_02]*100:.1f}% at angle {max_angle_02:.1f}°")
print(f"  Mean gap density: {np.mean(nan_percent_02)*100:.1f}%")
print(f"  Angles with >80% gaps: {np.sum(nan_percent_02 > 0.8)}")
print(f"  Angles with >50% gaps: {np.sum(nan_percent_02 > 0.5)}")

print(f"\nSCAN04:")
print(f"  Max gap density: {nan_percent_04[max_idx_04]*100:.1f}% at angle {max_angle_04:.1f}°")
print(f"  Mean gap density: {np.mean(nan_percent_04)*100:.1f}%")
print(f"  Angles with >80% gaps: {np.sum(nan_percent_04 > 0.8)}")
print(f"  Angles with >50% gaps: {np.sum(nan_percent_04 > 0.5)}")
