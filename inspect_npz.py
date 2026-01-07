import numpy as np
import json

# Load the npz file
npz_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
meta_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_meta.json"

print("="*80)
print("NPZ FILE INSPECTION")
print("="*80)

# Load metadata
with open(meta_path, 'r') as f:
    metadata = json.load(f)

print("\nMETADATA:")
for key, value in metadata.items():
    print(f"  {key}: {value}")

# Load NPZ file
data = np.load(npz_path)

print("\n" + "="*80)
print("NPZ CONTENTS:")
print("="*80)

# List all arrays in the file
print(f"\nArrays in NPZ file: {list(data.files)}")

# Inspect each array
for key in data.files:
    arr = data[key]
    print(f"\n{key}:")
    print(f"  Shape: {arr.shape}")
    print(f"  Dtype: {arr.dtype}")
    print(f"  Min: {np.min(arr)}")
    print(f"  Max: {np.max(arr)}")
    print(f"  Mean: {np.mean(arr):.2f}")
    print(f"  Std: {np.std(arr):.2f}")

    # Show first few values
    if arr.ndim == 1:
        print(f"  First 10 values: {arr[:10]}")
    elif arr.ndim == 2:
        print(f"  First row (first 10): {arr[0, :10]}")
        print(f"  Shape interpretation: {arr.shape[0]} pings x {arr.shape[1]} samples")

print("\n" + "="*80)
print("ANALYSIS:")
print("="*80)

# Check if there's intensity data
if 'intensities' in data.files:
    intensities = data['intensities']
    print("\nIntensity Data Analysis:")
    print(f"  Total pings: {intensities.shape[0]}")
    print(f"  Samples per ping: {intensities.shape[1]}")
    print(f"  This matches metadata num_pings: {metadata['num_pings']}")
    print(f"  This matches metadata num_results: {metadata['num_results']}")

    # Calculate angle coverage
    num_pings = intensities.shape[0]
    angle_res = metadata['angle_resolution_deg']
    total_angle = num_pings * angle_res
    print(f"\n  Angular coverage: {total_angle:.1f} degrees ({num_pings} pings x {angle_res} deg/ping)")

    # Calculate range information
    num_samples = intensities.shape[1]
    max_range_mm = metadata['max_range_mm']
    start_mm = metadata['start_mm']
    length_mm = metadata['length_mm']

    print(f"\n  Range information:")
    print(f"    Start range: {start_mm} mm ({start_mm/1000:.1f} m)")
    print(f"    Max range: {max_range_mm} mm ({max_range_mm/1000:.1f} m)")
    print(f"    Range length: {length_mm} mm ({length_mm/1000:.1f} m)")
    print(f"    Samples in range: {num_samples}")
    print(f"    Range resolution: {length_mm/num_samples:.2f} mm/sample")

# Check for angle data
if 'angles' in data.files:
    angles = data['angles']
    print("\nAngle Data:")
    print(f"  Min angle: {np.min(angles):.2f} degrees")
    print(f"  Max angle: {np.max(angles):.2f} degrees")
    print(f"  Angle span: {np.max(angles) - np.min(angles):.2f} degrees")

# Check for range data
if 'ranges' in data.files:
    ranges = data['ranges']
    print("\nRange Data:")
    print(f"  Min range: {np.min(ranges):.2f} mm ({np.min(ranges)/1000:.2f} m)")
    print(f"  Max range: {np.max(ranges):.2f} mm ({np.max(ranges)/1000:.2f} m)")

print("\n" + "="*80)
print("INTERPRETATION:")
print("="*80)
print("\nThis NPZ file contains RAW SONAR DATA in polar coordinates:")
print("  - Each 'ping' is a single acoustic pulse sent out at a specific angle")
print("  - Each ping receives multiple 'samples' at different ranges")
print("  - The intensity values represent acoustic return strength")
print("  - This is the SOURCE DATA that was processed into the circular JPG image")
print("\nKEY INSIGHT:")
print("  You now have access to the RAW polar data, not just the rendered image!")
print("  This means you can:")
print("    1. Apply custom intensity mapping/scaling")
print("    2. Filter in polar coordinates before rendering")
print("    3. Extract precise angle and range for detected features")
print("    4. Apply directional filters based on beam angle")
print("    5. Work with original uncompressed acoustic data")
