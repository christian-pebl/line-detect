import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("RADIAL INTERPOLATION + CLAHE COMPARISON")
print("="*80)

h, w = img_original.shape
center_y, center_x = h // 2, w // 2

# Step 1: Apply Radial Angular Interpolation
print("\n[1/3] Applying radial angular interpolation to fill gaps...")
threshold = 15
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

radial_interp = img_original.copy()
max_radius = int(np.sqrt(center_x**2 + center_y**2))

for radius in range(0, max_radius, 1):
    radius_mask = (r >= radius - 0.5) & (r < radius + 0.5)
    if not np.any(radius_mask):
        continue
    angles = theta[radius_mask].flatten()
    values = img_original[radius_mask].flatten()
    dark_spots = values < threshold
    if not np.any(dark_spots):
        continue
    good_angles = angles[~dark_spots]
    good_values = values[~dark_spots]
    if len(good_angles) < 3:
        continue
    # Wrap-around interpolation for circular continuity
    extended_angles = np.concatenate([good_angles - 2*np.pi, good_angles, good_angles + 2*np.pi])
    extended_values = np.tile(good_values, 3)
    sort_idx = np.argsort(extended_angles)
    extended_angles = extended_angles[sort_idx]
    extended_values = extended_values[sort_idx]
    interpolated = np.interp(angles, extended_angles, extended_values)
    values[dark_spots] = interpolated[dark_spots]
    radial_interp[radius_mask] = values.reshape(radius_mask[radius_mask].shape)

print(f"   Radial interpolation complete")

# Step 2: Apply CLAHE with various parameters
print("\n[2/3] Applying CLAHE with different parameters...")

clahe_results = {}

# Different clipLimit values (controls contrast limiting)
# Higher clipLimit = more contrast enhancement
clip_limits = [1.0, 2.0, 3.0, 4.0, 6.0]

# Different tile grid sizes (controls locality of enhancement)
# Smaller tiles = more local adaptation, larger tiles = more global
tile_sizes = [(4, 4), (8, 8), (16, 16), (32, 32)]

# Generate combinations
for clip_limit in clip_limits:
    for tile_size in tile_sizes:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        result = clahe.apply(radial_interp)
        label = f"CLAHE (clip={clip_limit}, tiles={tile_size[0]}x{tile_size[1]})"
        clahe_results[label] = result
        print(f"   {label}")

print(f"\n   Generated {len(clahe_results)} CLAHE variations")

# Step 3: Create comprehensive visualization
print("\n[3/3] Creating visualizations...")

# Prepare all images for display
all_images = [
    ('Original', img_original),
    ('Radial Interpolation', radial_interp)
]

# Add CLAHE results
for label, img in clahe_results.items():
    all_images.append((label, img))

# Create main comparison figure
n_images = len(all_images)
n_cols = 5
n_rows = int(np.ceil(n_images / n_cols))

fig = plt.figure(figsize=(25, n_rows * 5))
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)

for idx, (label, img) in enumerate(all_images):
    row = idx // n_cols
    col = idx % n_cols

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(img, cmap='gray', aspect='equal')
    ax.set_title(label, fontsize=10, fontweight='bold', pad=10)
    ax.axis('off')

fig.suptitle('Radial Interpolation + CLAHE: Parameter Comparison',
             fontsize=18, fontweight='bold', y=0.995)

output_path = "radial_interp_clahe_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Create a focused comparison with recommended parameters
print("\nCreating focused comparison with recommended settings...")

recommended = [
    ('Original', img_original),
    ('Radial Interpolation Only', radial_interp),
    ('+ CLAHE (clip=2.0, 8x8)', cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(radial_interp)),
    ('+ CLAHE (clip=3.0, 8x8)', cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(radial_interp)),
    ('+ CLAHE (clip=4.0, 8x8)', cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(radial_interp)),
    ('+ CLAHE (clip=3.0, 16x16)', cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16)).apply(radial_interp)),
    ('+ CLAHE (clip=3.0, 4x4)', cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(radial_interp)),
    ('+ CLAHE (clip=6.0, 8x8)', cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8)).apply(radial_interp)),
]

fig = plt.figure(figsize=(20, 10))
n_cols = 4
n_rows = 2
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.25, wspace=0.15)

for idx, (label, img) in enumerate(recommended):
    row = idx // n_cols
    col = idx % n_cols

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(img, cmap='gray', aspect='equal')
    ax.set_title(label, fontsize=11, fontweight='bold', pad=10)
    ax.axis('off')

fig.suptitle('Radial Interpolation + CLAHE: Recommended Settings',
             fontsize=16, fontweight='bold', y=0.98)

output_path = "radial_interp_clahe_recommended.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Create detail crops showing bottom-right region (where shellfish farm is)
print("\nCreating detail crops of shellfish farm region (bottom-right)...")

# Define ROI in bottom-right sector (280-340 degrees)
# Convert to image coordinates
roi_angles = np.deg2rad([280, 340])
roi_radius_min = 600
roi_radius_max = 1100

# Create ROI mask
roi_mask = np.zeros_like(img_original, dtype=bool)
for i in range(h):
    for j in range(w):
        angle = np.arctan2(i - center_y, j - center_x)
        radius = np.sqrt((j - center_x)**2 + (i - center_y)**2)

        # Handle angle wrapping for 280-340 degree range
        angle_deg = np.rad2deg(angle)
        if angle_deg < 0:
            angle_deg += 360

        if (280 <= angle_deg <= 340) and (roi_radius_min <= radius <= roi_radius_max):
            roi_mask[i, j] = True

# Get bounding box of ROI
rows, cols = np.where(roi_mask)
roi_y_min, roi_y_max = rows.min(), rows.max()
roi_x_min, roi_x_max = cols.min(), cols.max()

# Crop images to ROI
crops = [
    ('Original\n(Bottom-Right Detail)', img_original[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
    ('Radial Interp\n(Bottom-Right Detail)', radial_interp[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
    ('+ CLAHE (2.0, 8x8)\n(Bottom-Right Detail)',
     cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(radial_interp)[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
    ('+ CLAHE (3.0, 8x8)\n(Bottom-Right Detail)',
     cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(radial_interp)[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
    ('+ CLAHE (4.0, 8x8)\n(Bottom-Right Detail)',
     cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(radial_interp)[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
    ('+ CLAHE (6.0, 8x8)\n(Bottom-Right Detail)',
     cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8)).apply(radial_interp)[roi_y_min:roi_y_max, roi_x_min:roi_x_max]),
]

fig = plt.figure(figsize=(24, 8))
gs = GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.15)

for idx, (label, crop) in enumerate(crops):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(crop, cmap='gray', aspect='equal')
    ax.set_title(label, fontsize=12, fontweight='bold', pad=10)
    ax.axis('off')

fig.suptitle('Shellfish Farm Detail (Bottom-Right Sector, 280-340°)',
             fontsize=16, fontweight='bold', y=0.98)

output_path = "radial_interp_clahe_detail.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"Generated 3 comparison images:")
print(f"  1. radial_interp_clahe_comparison.png - All {len(clahe_results)+2} combinations")
print(f"  2. radial_interp_clahe_recommended.png - 8 recommended settings")
print(f"  3. radial_interp_clahe_detail.png - Detail crops of shellfish farm region")
print(f"\nCLAHE Parameters explored:")
print(f"  - Clip Limits: {clip_limits}")
print(f"  - Tile Sizes: {tile_sizes}")
print(f"\nNote: CLAHE adapts contrast locally, handling brightness variation")
print(f"      from near-field (center) to far-field (edges)")
