import numpy as np
import matplotlib.pyplot as plt

# Load the actual data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min = float(data_02['r_min'])
r_max = float(data_02['r_max'])

print(f"Data shape: {polar_02_raw.shape}")
print(f"Shape[0] (rows): {polar_02_raw.shape[0]}")
print(f"Shape[1] (cols): {polar_02_raw.shape[1]}")

# Test: put a distinctive marker at specific positions
test_data = polar_02_raw.copy()

# Mark row 0 (first row) with maximum value
test_data[0, :] = 100

# Mark column 0 (first column) with another marker
test_data[:, 0] = 50

# Mark a small square at row 100, col 100
test_data[100:110, 100:110] = 75

# Plot with the SAME extent as used in the pipeline
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

# Plot 1: As currently done in the pipeline
extent1 = [0, 360, r_max/1000, r_min/1000]
im1 = ax1.imshow(test_data, aspect='auto', cmap='hot', extent=extent1, vmin=0, vmax=100)
ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title('Current Pipeline Setup\nRow 0=100 (cyan), Col 0=50 (yellow), Square at [100:110, 100:110]=75', fontsize=12)
plt.colorbar(im1, ax=ax1)

# Add annotations
ax1.text(10, 42, 'If this line is\nVERTICAL:\nRow 0 = ANGLE axis',
         bbox=dict(boxstyle='round', facecolor='cyan', alpha=0.8), fontsize=10)
ax1.text(10, 78, 'If this line is\nHORIZONTAL:\nCol 0 = ANGLE axis',
         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8), fontsize=10)

# Plot 2: Transposed
extent2 = [0, 360, r_max/1000, r_min/1000]
im2 = ax2.imshow(test_data.T, aspect='auto', cmap='hot', extent=extent2, vmin=0, vmax=100)
ax2.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax2.set_title('TRANSPOSED data\nRow 0=100 (cyan), Col 0=50 (yellow), Square at [100:110, 100:110]=75', fontsize=12)
plt.colorbar(im2, ax=ax2)

ax2.text(10, 42, 'If this line is\nVERTICAL:\nRow 0 = ANGLE axis',
         bbox=dict(boxstyle='round', facecolor='cyan', alpha=0.8), fontsize=10)
ax2.text(10, 78, 'If this line is\nHORIZONTAL:\nCol 0 = ANGLE axis',
         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8), fontsize=10)

plt.savefig('axis_orientation_test.png', dpi=150, bbox_inches='tight')
print("\nSaved: axis_orientation_test.png")
print("\nInterpretation:")
print("- If the cyan (row 0=100) line is VERTICAL, then row axis = angle axis")
print("- If the cyan (row 0=100) line is HORIZONTAL, then row axis = range axis")
print("- If the yellow (col 0=50) line is VERTICAL, then col axis = angle axis")
print("- If the yellow (col 0=50) line is HORIZONTAL, then col axis = range axis")
