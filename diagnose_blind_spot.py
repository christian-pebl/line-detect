import numpy as np
import matplotlib.pyplot as plt

# Load the data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']

print(f"Data shape: {polar_02_raw.shape}")
print(f"Shape[0] (ranges): {polar_02_raw.shape[0]}")
print(f"Shape[1] (angles): {polar_02_raw.shape[1]}")

# Calculate mean intensity for each angle
num_angles = polar_02_raw.shape[1]
mean_per_angle = np.zeros(num_angles)
nan_percent = np.zeros(num_angles)

for i in range(num_angles):
    col = polar_02_raw[:, i]
    valid = col[~np.isnan(col)]
    if len(valid) > 0:
        mean_per_angle[i] = np.mean(valid)
    else:
        mean_per_angle[i] = 0
    nan_percent[i] = np.sum(np.isnan(col)) / len(col)

# Convert index to degrees
angle_degrees = np.arange(num_angles) / num_angles * 360

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

# Plot 1: Mean intensity per angle
ax1.plot(angle_degrees, mean_per_angle, linewidth=1)
ax1.set_xlabel('Angle (degrees)', fontweight='bold')
ax1.set_ylabel('Mean Intensity', fontweight='bold')
ax1.set_title('Mean Intensity per Angle Column', fontweight='bold', fontsize=14)
ax1.axvspan(260, 285, alpha=0.3, color='red', label='Expected blind spot (260-285°)')
ax1.axvline(x=283, color='lime', linestyle='--', linewidth=2, label='Rotation start (283°)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: NaN percentage per angle
ax2.plot(angle_degrees, nan_percent * 100, linewidth=1)
ax2.set_xlabel('Angle (degrees)', fontweight='bold')
ax2.set_ylabel('NaN Percentage (%)', fontweight='bold')
ax2.set_title('NaN Percentage per Angle Column', fontweight='bold', fontsize=14)
ax2.axvspan(260, 285, alpha=0.3, color='red', label='Expected blind spot (260-285°)')
ax2.axvline(x=283, color='lime', linestyle='--', linewidth=2, label='Rotation start (283°)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('diagnose_blind_spot.png', dpi=150, bbox_inches='tight')
print("\nSaved: diagnose_blind_spot.png")

# Print statistics around the blind spot region
print("\nStatistics around blind spot region:")
for deg in [250, 260, 270, 280, 283, 285, 290, 300]:
    idx = int(deg / 360 * num_angles)
    print(f"  {deg}° (idx {idx}): mean={mean_per_angle[idx]:.2f}, NaN%={nan_percent[idx]*100:.1f}%")
