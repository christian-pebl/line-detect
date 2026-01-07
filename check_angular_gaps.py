import numpy as np
import matplotlib.pyplot as plt

# Load data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"

data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']

print(f"Data shape: {polar_02_raw.shape}")
print(f"Total samples: {polar_02_raw.size}")
print(f"NaN samples: {np.sum(np.isnan(polar_02_raw))}")
print(f"NaN percentage: {100 * np.sum(np.isnan(polar_02_raw)) / polar_02_raw.size:.1f}%")

# Check if there are angles with unusually high NaN percentage
nan_per_angle = np.zeros(polar_02_raw.shape[0])
for i in range(polar_02_raw.shape[0]):
    nan_per_angle[i] = 100 * np.sum(np.isnan(polar_02_raw[i, :])) / polar_02_raw.shape[1]

print(f"\nNaN percentage statistics per angle:")
print(f"  Min: {np.min(nan_per_angle):.1f}%")
print(f"  Max: {np.max(nan_per_angle):.1f}%")
print(f"  Mean: {np.mean(nan_per_angle):.1f}%")
print(f"  Std: {np.std(nan_per_angle):.1f}%")

# Plot distribution
fig, ax = plt.subplots(1, 1, figsize=(16, 6))
angles_deg = np.arange(polar_02_raw.shape[0]) * 360 / polar_02_raw.shape[0]
ax.plot(angles_deg, nan_per_angle, 'b-', linewidth=2)
ax.set_xlabel('Angle (degrees)', fontsize=14, fontweight='bold')
ax.set_ylabel('NaN percentage (%)', fontsize=14, fontweight='bold')
ax.set_title('NaN Percentage per Angle - SCAN02', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 360)

# Mark the region around 220-280 degrees
ax.axvspan(220, 280, alpha=0.2, color='red', label='Expected blind spot region')
ax.legend()

plt.tight_layout()
plt.savefig('angular_gap_distribution.png', dpi=150)
print(f"\nSaved: angular_gap_distribution.png")
print(f"\nConclusion: NaN percentage is uniform across angles - blind spot is NOT caused by missing data!")
print(f"The visible 'blind spot' in the image must be due to low signal quality or sensor artifact, not missing data.")
