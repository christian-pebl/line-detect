import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json

print("="*80)
print("RAW POLAR DATA COMPARISON - SCAN02 vs SCAN04")
print("="*80)

# Load SCAN02 (10-20m)
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
meta_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_meta.json"

# Load SCAN04 (40-80m)
npz_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
meta_scan04 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_meta.json"

print("\nLoading SCAN02...")
with open(meta_scan02, 'r') as f:
    metadata_02 = json.load(f)
data_02 = np.load(npz_scan02)
polar_02 = data_02['polar_db']
r_min_02 = float(data_02['r_min'])
r_max_02 = float(data_02['r_max'])

print(f"  SCAN02: {polar_02.shape}")
print(f"  Range: {r_min_02/1000:.1f}m to {r_max_02/1000:.1f}m")

print("\nLoading SCAN04...")
with open(meta_scan04, 'r') as f:
    metadata_04 = json.load(f)
data_04 = np.load(npz_scan04)
polar_04 = data_04['polar_db']
r_min_04 = float(data_04['r_min'])
r_max_04 = float(data_04['r_max'])

print(f"  SCAN04: {polar_04.shape}")
print(f"  Range: {r_min_04/1000:.1f}m to {r_max_04/1000:.1f}m")

# Statistics
print("\nSCAN02 Statistics:")
valid_02 = ~np.isnan(polar_02)
print(f"  Valid data: {100*np.sum(valid_02)/polar_02.size:.1f}%")
print(f"  Min: {np.nanmin(polar_02):.1f} dB")
print(f"  Max: {np.nanmax(polar_02):.1f} dB")
print(f"  Mean: {np.nanmean(polar_02):.1f} dB")
print(f"  Dynamic range: {np.nanmax(polar_02) - np.nanmin(polar_02):.1f} dB")

print("\nSCAN04 Statistics:")
valid_04 = ~np.isnan(polar_04)
print(f"  Valid data: {100*np.sum(valid_04)/polar_04.size:.1f}%")
print(f"  Min: {np.nanmin(polar_04):.1f} dB")
print(f"  Max: {np.nanmax(polar_04):.1f} dB")
print(f"  Mean: {np.nanmean(polar_04):.1f} dB")
print(f"  Dynamic range: {np.nanmax(polar_04) - np.nanmin(polar_04):.1f} dB")

# Create visualization
print("\nCreating side-by-side comparison...")

fig = plt.figure(figsize=(32, 16))
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.2)

# SCAN02 - Raw polar data (TRANSPOSED to show angles vertically)
ax = fig.add_subplot(gs[0, 0])
# Transpose: we want (angles, ranges) not (ranges, angles)
polar_02_transposed = polar_02.T
polar_02_display = polar_02_transposed.copy()
polar_02_display[np.isnan(polar_02_display)] = np.nanmin(polar_02)
im = ax.imshow(polar_02_display, aspect='auto', cmap='hot',
               extent=[r_min_02/1000, r_max_02/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_ylabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_title('SCAN02: Raw Polar Data (10-20m Range)\nNear-Field Scan',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

# Add text annotations
textstr = f'Shape: {polar_02.shape[0]} angles × {polar_02.shape[1]} ranges\n'
textstr += f'Valid: {100*np.sum(valid_02)/polar_02.size:.1f}%\n'
textstr += f'Range: {np.nanmin(polar_02):.1f} to {np.nanmax(polar_02):.1f} dB\n'
textstr += f'Mean: {np.nanmean(polar_02):.1f} dB'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# SCAN04 - Raw polar data (TRANSPOSED to show angles vertically)
ax = fig.add_subplot(gs[0, 1])
# Transpose: we want (angles, ranges) not (ranges, angles)
polar_04_transposed = polar_04.T
polar_04_display = polar_04_transposed.copy()
polar_04_display[np.isnan(polar_04_display)] = np.nanmin(polar_04)
im = ax.imshow(polar_04_display, aspect='auto', cmap='hot',
               extent=[r_min_04/1000, r_max_04/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_ylabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_title('SCAN04: Raw Polar Data (40-80m Range)\nFar-Field Scan',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

# Add text annotations
textstr = f'Shape: {polar_04.shape[0]} angles × {polar_04.shape[1]} ranges\n'
textstr += f'Valid: {100*np.sum(valid_04)/polar_04.size:.1f}%\n'
textstr += f'Range: {np.nanmin(polar_04):.1f} to {np.nanmax(polar_04):.1f} dB\n'
textstr += f'Mean: {np.nanmean(polar_04):.1f} dB'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# SCAN02 - With NaN shown (TRANSPOSED)
ax = fig.add_subplot(gs[1, 0])
polar_02_masked = np.ma.masked_invalid(polar_02_transposed)
im = ax.imshow(polar_02_masked, aspect='auto', cmap='hot',
               extent=[r_min_02/1000, r_max_02/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_ylabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_title('SCAN02: With Data Gaps Visible (NaN = Black)',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

# Calculate gap statistics
gaps_per_ping_02 = []
for angle_idx in range(polar_02.shape[0]):
    ping_data = polar_02[angle_idx, :]
    num_nan = np.sum(np.isnan(ping_data))
    gaps_per_ping_02.append(num_nan)

textstr = f'Pings with no gaps: {np.sum(np.array(gaps_per_ping_02) == 0)}\n'
textstr += f'Pings with gaps: {np.sum(np.array(gaps_per_ping_02) > 0)}\n'
textstr += f'Mean gaps/ping: {np.mean(gaps_per_ping_02):.1f} samples'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# SCAN04 - With NaN shown (TRANSPOSED)
ax = fig.add_subplot(gs[1, 1])
polar_04_masked = np.ma.masked_invalid(polar_04_transposed)
im = ax.imshow(polar_04_masked, aspect='auto', cmap='hot',
               extent=[r_min_04/1000, r_max_04/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_ylabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_title('SCAN04: With Data Gaps Visible (NaN = Black)',
             fontweight='bold', fontsize=16, pad=20)
plt.colorbar(im, ax=ax, label='Intensity (dB)', pad=0.02)

# Calculate gap statistics
gaps_per_ping_04 = []
for angle_idx in range(polar_04.shape[0]):
    ping_data = polar_04[angle_idx, :]
    num_nan = np.sum(np.isnan(ping_data))
    gaps_per_ping_04.append(num_nan)

textstr = f'Pings with no gaps: {np.sum(np.array(gaps_per_ping_04) == 0)}\n'
textstr += f'Pings with gaps: {np.sum(np.array(gaps_per_ping_04) > 0)}\n'
textstr += f'Mean gaps/ping: {np.mean(gaps_per_ping_04):.1f} samples'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

fig.suptitle('Raw Polar Data Comparison: SCAN02 (Near-Field) vs SCAN04 (Far-Field)',
             fontsize=20, fontweight='bold', y=0.98)

output_path = "polar_data_scan02_vs_scan04.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Create intensity profile comparison
print("\nCreating intensity profile comparison...")

fig = plt.figure(figsize=(32, 12))
gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

# Mean intensity per range bin
ax = fig.add_subplot(gs[0, 0])
mean_per_range_02 = np.nanmean(polar_02, axis=0)
mean_per_range_04 = np.nanmean(polar_04, axis=0)
range_02 = np.linspace(r_min_02/1000, r_max_02/1000, len(mean_per_range_02))
range_04 = np.linspace(r_min_04/1000, r_max_04/1000, len(mean_per_range_04))
ax.plot(range_02, mean_per_range_02, 'b-', linewidth=2, label='SCAN02 (10-20m)')
ax.plot(range_04, mean_per_range_04, 'r-', linewidth=2, label='SCAN04 (40-80m)')
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=12)
ax.set_ylabel('Mean Intensity (dB)', fontweight='bold', fontsize=12)
ax.set_title('Mean Intensity vs Range\n(Averaged across all angles)', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Std dev per range bin
ax = fig.add_subplot(gs[0, 1])
std_per_range_02 = np.nanstd(polar_02, axis=0)
std_per_range_04 = np.nanstd(polar_04, axis=0)
ax.plot(range_02, std_per_range_02, 'b-', linewidth=2, label='SCAN02 (10-20m)')
ax.plot(range_04, std_per_range_04, 'r-', linewidth=2, label='SCAN04 (40-80m)')
ax.set_xlabel('Range (meters)', fontweight='bold', fontsize=12)
ax.set_ylabel('Std Dev of Intensity (dB)', fontweight='bold', fontsize=12)
ax.set_title('Intensity Variation vs Range\n(Higher = more variability)', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Intensity histograms
ax = fig.add_subplot(gs[0, 2])
valid_vals_02 = polar_02[~np.isnan(polar_02)]
valid_vals_04 = polar_04[~np.isnan(polar_04)]
ax.hist(valid_vals_02, bins=50, alpha=0.6, color='blue', label='SCAN02', edgecolor='black')
ax.hist(valid_vals_04, bins=50, alpha=0.6, color='red', label='SCAN04', edgecolor='black')
ax.set_xlabel('Intensity (dB)', fontweight='bold', fontsize=12)
ax.set_ylabel('Count', fontweight='bold', fontsize=12)
ax.set_title('Intensity Distribution Comparison', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Mean intensity per angle
ax = fig.add_subplot(gs[1, 0])
mean_per_angle_02 = np.nanmean(polar_02, axis=1)
mean_per_angle_04 = np.nanmean(polar_04, axis=1)
angles_02 = np.linspace(0, 360, len(mean_per_angle_02))
angles_04 = np.linspace(0, 360, len(mean_per_angle_04))
ax.plot(angles_02, mean_per_angle_02, 'b-', linewidth=1, label='SCAN02', alpha=0.7)
ax.plot(angles_04, mean_per_angle_04, 'r-', linewidth=1, label='SCAN04', alpha=0.7)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=12)
ax.set_ylabel('Mean Intensity (dB)', fontweight='bold', fontsize=12)
ax.set_title('Mean Intensity per Angle\n(Around 360° scan)', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Gap analysis
ax = fig.add_subplot(gs[1, 1])
ax.plot(angles_02, gaps_per_ping_02, 'b-', linewidth=1, label='SCAN02', alpha=0.7)
ax.plot(angles_04, gaps_per_ping_04, 'r-', linewidth=1, label='SCAN04', alpha=0.7)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=12)
ax.set_ylabel('Number of NaN samples', fontweight='bold', fontsize=12)
ax.set_title('Data Gaps per Ping\n(Missing data distribution)', fontweight='bold', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Comparison table
ax = fig.add_subplot(gs[1, 2])
ax.axis('off')

table_data = [
    ['Metric', 'SCAN02 (10-20m)', 'SCAN04 (40-80m)'],
    ['', '', ''],
    ['Polar shape', f'{polar_02.shape[0]} × {polar_02.shape[1]}', f'{polar_04.shape[0]} × {polar_04.shape[1]}'],
    ['Valid data', f'{100*np.sum(valid_02)/polar_02.size:.1f}%', f'{100*np.sum(valid_04)/polar_04.size:.1f}%'],
    ['Min intensity', f'{np.nanmin(polar_02):.1f} dB', f'{np.nanmin(polar_04):.1f} dB'],
    ['Max intensity', f'{np.nanmax(polar_02):.1f} dB', f'{np.nanmax(polar_04):.1f} dB'],
    ['Mean intensity', f'{np.nanmean(polar_02):.1f} dB', f'{np.nanmean(polar_04):.1f} dB'],
    ['Std Dev', f'{np.nanstd(polar_02):.1f} dB', f'{np.nanstd(polar_04):.1f} dB'],
    ['Dynamic range', f'{np.nanmax(polar_02) - np.nanmin(polar_02):.1f} dB', f'{np.nanmax(polar_04) - np.nanmin(polar_04):.1f} dB'],
    ['', '', ''],
    ['Range covered', f'{r_max_02/1000 - r_min_02/1000:.0f}m', f'{r_max_04/1000 - r_min_04/1000:.0f}m'],
    ['Samples/ping', f'{polar_02.shape[1]}', f'{polar_04.shape[1]}'],
    ['Range resolution', f'{(r_max_02-r_min_02)/polar_02.shape[1]:.1f} mm', f'{(r_max_04-r_min_04)/polar_04.shape[1]:.1f} mm'],
]

table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                colWidths=[0.35, 0.325, 0.325])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style header row
for i in range(3):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style data rows
for i in range(1, len(table_data)):
    for j in range(3):
        if table_data[i][0] == '':
            table[(i, j)].set_facecolor('#E7E6E6')
        else:
            table[(i, j)].set_facecolor('#F2F2F2' if i % 2 == 0 else 'white')

ax.set_title('Comparison Table', fontweight='bold', fontsize=14, pad=20)

fig.suptitle('Polar Data Analysis: SCAN02 vs SCAN04',
             fontsize=20, fontweight='bold', y=0.98)

output_path = "polar_data_scan02_vs_scan04_analysis.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("\nGenerated 2 comparison images:")
print("  1. polar_data_scan02_vs_scan04.png - Side-by-side raw polar data")
print("  2. polar_data_scan02_vs_scan04_analysis.png - Statistical analysis")
print("\nKey differences:")
print(f"  SCAN02: {100*np.sum(valid_02)/polar_02.size:.1f}% valid data, {np.nanmean(polar_02):.1f} dB mean")
print(f"  SCAN04: {100*np.sum(valid_04)/polar_04.size:.1f}% valid data, {np.nanmean(polar_04):.1f} dB mean")
print(f"  SCAN02 has {np.mean(gaps_per_ping_02):.0f} gaps/ping vs SCAN04's {np.mean(gaps_per_ping_04):.0f}")
