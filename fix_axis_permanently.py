"""
Permanently determine which axis is which in the polar data.
This will create a definitive reference.
"""
import numpy as np
import matplotlib.pyplot as plt

# Load the actual data
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"

data_02 = np.load(npz_scan02)
polar_data = data_02['polar_db']
r_min = float(data_02['r_min'])
r_max = float(data_02['r_max'])

print("="*80)
print("DEFINITIVE AXIS ORIENTATION TEST")
print("="*80)
print(f"\nData shape: {polar_data.shape}")
print(f"  shape[0] = {polar_data.shape[0]}")
print(f"  shape[1] = {polar_data.shape[1]}")
print(f"\nRange: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# The blind spot is a VERTICAL band around 260-320 degrees
# If we can identify which axis contains this vertical band, we know the orientation

# Method: Calculate variance along each axis
# The axis WITH the vertical band will have LOW variance (uniform white)
# The axis ACROSS the vertical band will have HIGH variance (changes from good data to white)

# Test 1: Calculate variance along axis 0 (collapsing rows)
var_along_axis0 = np.nanvar(polar_data, axis=0)  # Results in shape (720,)
print(f"\nVariance along axis 0 (collapsing rows): shape = {var_along_axis0.shape}")

# Test 2: Calculate variance along axis 1 (collapsing columns)
var_along_axis1 = np.nanvar(polar_data, axis=1)  # Results in shape (1250,)
print(f"Variance along axis 1 (collapsing cols): shape = {var_along_axis1.shape}")

# The ANGLE axis should have a dip in variance where the blind spot is
# Let's check which one has the characteristic blind spot signature

# Convert indices to degrees for both cases
degrees_if_axis0_is_angle = np.arange(polar_data.shape[0]) / polar_data.shape[0] * 360
degrees_if_axis1_is_angle = np.arange(polar_data.shape[1]) / polar_data.shape[1] * 360

# Plot both interpretations
fig, axes = plt.subplots(3, 1, figsize=(16, 16))

# Original image
ax = axes[0]
im = ax.imshow(polar_data, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=np.nanpercentile(polar_data, 2),
               vmax=np.nanpercentile(polar_data, 98))
ax.set_xlabel('X-axis (extent says: 0-360)', fontweight='bold', fontsize=12)
ax.set_ylabel('Y-axis (extent says: range)', fontweight='bold', fontsize=12)
ax.set_title('Original Image - Blind spot visible as VERTICAL white band around 260-320°',
             fontweight='bold', fontsize=14)
ax.axvspan(260, 320, alpha=0.2, color='cyan', label='Expected blind spot location')
ax.legend()
plt.colorbar(im, ax=ax)

# Hypothesis 1: axis 0 (rows, 1250) = angle
ax = axes[1]
ax.plot(degrees_if_axis0_is_angle, var_along_axis1, linewidth=1)
ax.set_xlabel('Angle (degrees) - IF axis 0 is angle axis', fontweight='bold', fontsize=12)
ax.set_ylabel('Variance across ranges', fontweight='bold', fontsize=12)
ax.set_title('HYPOTHESIS 1: axis 0 (1250) = ANGLE axis (should show dip at 260-320°)',
             fontweight='bold', fontsize=14)
ax.axvspan(260, 320, alpha=0.2, color='cyan', label='Expected blind spot')
ax.legend()
ax.grid(True, alpha=0.3)

# Hypothesis 2: axis 1 (cols, 720) = angle
ax = axes[2]
ax.plot(degrees_if_axis1_is_angle, var_along_axis0, linewidth=1)
ax.set_xlabel('Angle (degrees) - IF axis 1 is angle axis', fontweight='bold', fontsize=12)
ax.set_ylabel('Variance across ranges', fontweight='bold', fontsize=12)
ax.set_title('HYPOTHESIS 2: axis 1 (720) = ANGLE axis (should show dip at 260-320°)',
             fontweight='bold', fontsize=14)
ax.axvspan(260, 320, alpha=0.2, color='cyan', label='Expected blind spot')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('axis_orientation_DEFINITIVE.png', dpi=150, bbox_inches='tight')
print("\nSaved: axis_orientation_DEFINITIVE.png")

# Determine which hypothesis matches the blind spot location
blind_region_axis0 = np.mean(var_along_axis1[int(260/360*len(var_along_axis1)):int(320/360*len(var_along_axis1))])
blind_region_axis1 = np.mean(var_along_axis0[int(260/360*len(var_along_axis0)):int(320/360*len(var_along_axis0))])

normal_region_axis0 = np.mean(var_along_axis1[int(100/360*len(var_along_axis1)):int(200/360*len(var_along_axis1))])
normal_region_axis1 = np.mean(var_along_axis0[int(100/360*len(var_along_axis0)):int(200/360*len(var_along_axis0))])

print("\n" + "="*80)
print("ANALYSIS:")
print("="*80)
print(f"\nHypothesis 1 (axis 0 = angle):")
print(f"  Variance in blind spot region (260-320°): {blind_region_axis0:.2f}")
print(f"  Variance in normal region (100-200°): {normal_region_axis0:.2f}")
print(f"  Ratio: {blind_region_axis0/normal_region_axis0:.3f}")

print(f"\nHypothesis 2 (axis 1 = angle):")
print(f"  Variance in blind spot region (260-320°): {blind_region_axis1:.2f}")
print(f"  Variance in normal region (100-200°): {normal_region_axis1:.2f}")
print(f"  Ratio: {blind_region_axis1/normal_region_axis1:.3f}")

print("\n" + "="*80)
print("CONCLUSION:")
print("="*80)
if blind_region_axis0 / normal_region_axis0 < blind_region_axis1 / normal_region_axis1:
    print("✓ AXIS 0 (1250) = ANGLE AXIS")
    print("✓ AXIS 1 (720) = RANGE AXIS")
    print(f"✓ Data layout: polar_data[angle_idx, range_idx]")
    print(f"✓ To rotate angles: use axis=0")
else:
    print("✓ AXIS 1 (720) = ANGLE AXIS")
    print("✓ AXIS 0 (1250) = RANGE AXIS")
    print(f"✓ Data layout: polar_data[range_idx, angle_idx]")
    print(f"✓ To rotate angles: use axis=1")
print("="*80)
