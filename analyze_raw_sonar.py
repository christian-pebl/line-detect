import numpy as np
import json
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

print("="*80)
print("RAW SONAR DATA ANALYSIS")
print("="*80)

# Load files
npz_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
meta_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_meta.json"
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

with open(meta_path, 'r') as f:
    metadata = json.load(f)

data = np.load(npz_path)

print("\nLOADED DATA:")
print(f"  polar_db: {data['polar_db'].shape} (angles x range_samples)")
print(f"  r_min: {data['r_min']} mm ({data['r_min']/1000:.1f} m)")
print(f"  r_max: {data['r_max']} mm ({data['r_max']/1000:.1f} m)")

# Extract data
polar_db = data['polar_db']
r_min = float(data['r_min'])
r_max = float(data['r_max'])

num_angles = polar_db.shape[0]
num_range_samples = polar_db.shape[1]

print(f"\nPOLAR DATA STRUCTURE:")
print(f"  Number of angles (pings): {num_angles}")
print(f"  Samples per ping: {num_range_samples}")
print(f"  Angular resolution: {360.0 / num_angles:.3f} degrees/ping")
print(f"  Range covered: {r_min/1000:.1f}m to {r_max/1000:.1f}m")
print(f"  Range resolution: {(r_max - r_min) / num_range_samples:.2f} mm/sample")

# Analyze intensity values (in dB)
valid_mask = ~np.isnan(polar_db)
valid_values = polar_db[valid_mask]

print(f"\nINTENSITY VALUES (dB):")
print(f"  Valid samples: {np.sum(valid_mask)} ({100*np.sum(valid_mask)/polar_db.size:.1f}%)")
print(f"  NaN samples: {np.sum(~valid_mask)} ({100*np.sum(~valid_mask)/polar_db.size:.1f}%)")
print(f"  Min (valid): {np.min(valid_values):.2f} dB")
print(f"  Max (valid): {np.max(valid_values):.2f} dB")
print(f"  Mean (valid): {np.mean(valid_values):.2f} dB")
print(f"  Std (valid): {np.std(valid_values):.2f} dB")

# Percentiles
percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
print(f"\n  Percentiles:")
for p in percentiles:
    val = np.percentile(valid_values, p)
    print(f"    {p:3d}%: {val:6.2f} dB")

# Check for gaps (consecutive NaNs)
print(f"\nGAP ANALYSIS:")
gaps_per_ping = []
for angle_idx in range(num_angles):
    ping_data = polar_db[angle_idx, :]
    is_nan = np.isnan(ping_data)
    num_nan = np.sum(is_nan)
    gaps_per_ping.append(num_nan)

print(f"  Pings with no gaps: {np.sum(np.array(gaps_per_ping) == 0)}")
print(f"  Pings with gaps: {np.sum(np.array(gaps_per_ping) > 0)}")
print(f"  Max gaps in single ping: {np.max(gaps_per_ping)} samples")
print(f"  Mean gaps per ping: {np.mean(gaps_per_ping):.1f} samples")

print("\n" + "="*80)
print("KEY FINDINGS:")
print("="*80)
print("\n1. DATA FORMAT:")
print("   - Polar coordinates: (angle, range) -> intensity")
print("   - Intensity in decibels (dB scale)")
print("   - NaN values indicate no return or invalid data")
print("\n2. COVERAGE:")
print(f"   - Full 360-degree scan ({num_angles} pings)")
print(f"   - Range: 40-80 meters (annular region)")
print(f"   - ~{100*np.sum(valid_mask)/polar_db.size:.0f}% valid data")
print("\n3. INTENSITY RANGE:")
print(f"   - Dynamic range: {np.max(valid_values) - np.min(valid_values):.1f} dB")
print(f"   - Strong returns: >{np.percentile(valid_values, 95):.1f} dB (top 5%)")
print(f"   - Weak returns: <{np.percentile(valid_values, 5):.1f} dB (bottom 5%)")
print("\n4. ADVANTAGES OF RAW DATA:")
print("   - Work in native polar coordinates (no unwrap distortion)")
print("   - Precise angle/range for each measurement")
print("   - Original dB values (not compressed to 8-bit image)")
print("   - Can filter by angle sectors directly")
print("   - NaN markers show actual data gaps")

# Create visualization
print("\n" + "="*80)
print("Creating visualizations...")
print("="*80)

fig = plt.figure(figsize=(24, 18))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

# 1. Raw polar data (linear dB)
ax = fig.add_subplot(gs[0, 0])
# Replace NaN with minimum for display
polar_display = polar_db.copy()
polar_display[np.isnan(polar_display)] = np.min(valid_values)
im = ax.imshow(polar_display, aspect='auto', cmap='hot',
               extent=[0, num_range_samples, num_angles, 0])
ax.set_xlabel('Range Sample Index', fontweight='bold')
ax.set_ylabel('Angle Index (ping number)', fontweight='bold')
ax.set_title('Raw Polar Data (dB)\nEach row = one ping', fontweight='bold', fontsize=11)
plt.colorbar(im, ax=ax, label='Intensity (dB)')

# 2. Polar data with NaNs highlighted
ax = fig.add_subplot(gs[0, 1])
polar_masked = np.ma.masked_invalid(polar_db)
im = ax.imshow(polar_masked, aspect='auto', cmap='hot',
               extent=[0, num_range_samples, num_angles, 0])
ax.set_xlabel('Range Sample Index', fontweight='bold')
ax.set_ylabel('Angle Index (ping number)', fontweight='bold')
ax.set_title('Raw Polar Data (NaN = black)\nGaps visible as black regions', fontweight='bold', fontsize=11)
plt.colorbar(im, ax=ax, label='Intensity (dB)')

# 3. Histogram of intensities
ax = fig.add_subplot(gs[0, 2])
ax.hist(valid_values, bins=100, alpha=0.7, edgecolor='black')
ax.axvline(np.mean(valid_values), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(valid_values):.1f} dB')
ax.axvline(np.percentile(valid_values, 95), color='g', linestyle='--', linewidth=2, label=f'95th: {np.percentile(valid_values, 95):.1f} dB')
ax.set_xlabel('Intensity (dB)', fontweight='bold')
ax.set_ylabel('Count', fontweight='bold')
ax.set_title('Intensity Distribution', fontweight='bold', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)

# 4. Single ping example
ax = fig.add_subplot(gs[1, 0])
ping_idx = num_angles // 4  # 90 degrees
ping_data = polar_db[ping_idx, :]
range_meters = np.linspace(r_min/1000, r_max/1000, num_range_samples)
ax.plot(range_meters, ping_data, 'b-', linewidth=1)
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Intensity (dB)', fontweight='bold')
ax.set_title(f'Single Ping Profile (angle index {ping_idx})\nShows intensity vs range', fontweight='bold', fontsize=11)
ax.grid(True, alpha=0.3)

# 5. Gaps per ping
ax = fig.add_subplot(gs[1, 1])
angle_indices = np.arange(num_angles)
ax.plot(angle_indices, gaps_per_ping, 'b-', linewidth=1)
ax.set_xlabel('Angle Index (ping number)', fontweight='bold')
ax.set_ylabel('Number of NaN samples', fontweight='bold')
ax.set_title('Data Gaps per Ping\nHigher = more missing data', fontweight='bold', fontsize=11)
ax.grid(True, alpha=0.3)

# 6. Mean intensity per ping
ax = fig.add_subplot(gs[1, 2])
mean_per_ping = np.nanmean(polar_db, axis=1)
ax.plot(angle_indices, mean_per_ping, 'g-', linewidth=1)
ax.set_xlabel('Angle Index (ping number)', fontweight='bold')
ax.set_ylabel('Mean Intensity (dB)', fontweight='bold')
ax.set_title('Mean Intensity per Ping\nVariation around scan', fontweight='bold', fontsize=11)
ax.grid(True, alpha=0.3)

# 7. Mean intensity per range bin
ax = fig.add_subplot(gs[2, 0])
mean_per_range = np.nanmean(polar_db, axis=0)
ax.plot(range_meters, mean_per_range, 'r-', linewidth=1)
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Mean Intensity (dB)', fontweight='bold')
ax.set_title('Mean Intensity vs Range\nAveraged across all angles', fontweight='bold', fontsize=11)
ax.grid(True, alpha=0.3)

# 8. Standard deviation per range bin
ax = fig.add_subplot(gs[2, 1])
std_per_range = np.nanstd(polar_db, axis=0)
ax.plot(range_meters, std_per_range, 'm-', linewidth=1)
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Std Dev of Intensity (dB)', fontweight='bold')
ax.set_title('Intensity Variation vs Range\nHigher = more variability', fontweight='bold', fontsize=11)
ax.grid(True, alpha=0.3)

# 9. 2D histogram: range vs intensity
ax = fig.add_subplot(gs[2, 2])
# Sample data for efficiency
sample_indices = np.random.choice(len(valid_values), min(50000, len(valid_values)), replace=False)
sampled_intensities = valid_values[sample_indices]

# Get corresponding ranges
valid_coords = np.argwhere(valid_mask)
sampled_coords = valid_coords[sample_indices]
sampled_ranges = (sampled_coords[:, 1] / num_range_samples) * (r_max - r_min) / 1000 + r_min / 1000

ax.hexbin(sampled_ranges, sampled_intensities, gridsize=50, cmap='viridis', mincnt=1)
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Intensity (dB)', fontweight='bold')
ax.set_title('Range vs Intensity Distribution\nDensity plot', fontweight='bold', fontsize=11)

fig.suptitle('Raw Sonar Data Analysis: Polar Coordinates (dB scale)',
             fontsize=16, fontweight='bold', y=0.995)

output_path = "raw_sonar_analysis.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("\nThis raw polar data can now be used for:")
print("  1. Ridge detection directly in polar coordinates")
print("  2. Filtering radial artifacts (constant angle lines)")
print("  3. Filtering ring artifacts (constant range circles)")
print("  4. Custom intensity mapping and contrast enhancement")
print("  5. Extracting precise angle/range of detected features")
print("  6. Machine learning on original high-dynamic-range data")
