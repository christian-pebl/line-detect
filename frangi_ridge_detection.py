import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from skimage.filters import frangi, meijering, sato

print("="*80)
print("FRANGI RIDGE DETECTION - Multi-Scale Vesselness Filtering")
print("="*80)

# Load images
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Apply radial interpolation first
print("\n[1/3] Applying radial angular interpolation...")
h, w = img_original.shape
center_y, center_x = h // 2, w // 2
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
    extended_angles = np.concatenate([good_angles - 2*np.pi, good_angles, good_angles + 2*np.pi])
    extended_values = np.tile(good_values, 3)
    sort_idx = np.argsort(extended_angles)
    extended_angles = extended_angles[sort_idx]
    extended_values = extended_values[sort_idx]
    interpolated = np.interp(angles, extended_angles, extended_values)
    values[dark_spots] = interpolated[dark_spots]
    radial_interp[radius_mask] = values.reshape(radius_mask[radius_mask].shape)

print("   Radial interpolation complete")

# Apply CLAHE for better contrast
print("\n[2/3] Applying CLAHE for enhanced contrast...")
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
img_enhanced = clahe.apply(radial_interp)
print("   CLAHE complete")

# Apply Frangi filter at multiple scales
print("\n[3/3] Applying Frangi vesselness filter...")

# Normalize to 0-1 range for Frangi filter
img_norm = img_enhanced.astype(float) / 255.0

# Scale range - testing sigma values from 1 to 16 pixels
# Smaller sigma = thinner ridges, larger sigma = thicker ridges
sigmas = np.arange(1, 17, 2)  # [1, 3, 5, 7, 9, 11, 13, 15]
print(f"   Testing scales: {sigmas}")

# Apply Frangi filter
frangi_response = frangi(img_norm, sigmas=sigmas, black_ridges=False)
print("   Frangi filter complete")

# Apply Meijering filter for comparison
print("   Applying Meijering filter...")
meijering_response = meijering(img_norm, sigmas=sigmas, black_ridges=False)
print("   Meijering filter complete")

# Apply Sato filter for comparison
print("   Applying Sato filter...")
sato_response = sato(img_norm, sigmas=sigmas, black_ridges=False)
print("   Sato filter complete")

# Create threshold versions at different confidence levels
confidence_levels = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
print(f"\n   Creating thresholded versions at confidence levels: {confidence_levels}")

frangi_thresholded = {}
for level in confidence_levels:
    binary = (frangi_response > level).astype(np.uint8) * 255
    frangi_thresholded[level] = binary
    pixel_count = np.sum(binary > 0)
    print(f"      Threshold {level:.2f}: {pixel_count} ridge pixels")

# Create comprehensive visualization
print("\n[4/4] Creating visualizations...")

# Figure 1: Multi-scale ridge detection comparison
fig = plt.figure(figsize=(25, 15))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)

# Row 1: Original processing steps
ax = fig.add_subplot(gs[0, 0])
ax.imshow(img_original, cmap='gray')
ax.set_title('Original Image', fontsize=12, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[0, 1])
ax.imshow(radial_interp, cmap='gray')
ax.set_title('Radial Interpolation', fontsize=12, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[0, 2])
ax.imshow(img_enhanced, cmap='gray')
ax.set_title('+ CLAHE (clip=3.0)', fontsize=12, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[0, 3])
ax.imshow(frangi_response, cmap='hot')
ax.set_title('Frangi Ridge Response', fontsize=12, fontweight='bold')
ax.axis('off')

# Row 2: Filter comparison
ax = fig.add_subplot(gs[1, 0])
ax.imshow(frangi_response, cmap='hot')
ax.set_title('Frangi Filter\n(Multi-scale vesselness)', fontsize=11, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[1, 1])
ax.imshow(meijering_response, cmap='hot')
ax.set_title('Meijering Filter\n(Neurite detection)', fontsize=11, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[1, 2])
ax.imshow(sato_response, cmap='hot')
ax.set_title('Sato Filter\n(Tubular structures)', fontsize=11, fontweight='bold')
ax.axis('off')

# Show difference
ax = fig.add_subplot(gs[1, 3])
diff = np.abs(frangi_response - meijering_response)
ax.imshow(diff, cmap='viridis')
ax.set_title('Frangi - Meijering\n(Difference)', fontsize=11, fontweight='bold')
ax.axis('off')

# Row 3: Overlays on original
ax = fig.add_subplot(gs[2, 0])
overlay = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2RGB)
ridge_mask = (frangi_response > 0.1).astype(np.uint8)
overlay[ridge_mask > 0] = [255, 0, 0]
ax.imshow(overlay)
ax.set_title('Frangi Overlay (threshold=0.10)\nRed = Ridge Pixels', fontsize=11, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[2, 1])
overlay = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2RGB)
ridge_mask = (meijering_response > 0.1).astype(np.uint8)
overlay[ridge_mask > 0] = [0, 255, 0]
ax.imshow(overlay)
ax.set_title('Meijering Overlay (threshold=0.10)\nGreen = Ridge Pixels', fontsize=11, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[2, 2])
overlay = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2RGB)
ridge_mask = (sato_response > 0.1).astype(np.uint8)
overlay[ridge_mask > 0] = [0, 0, 255]
ax.imshow(overlay)
ax.set_title('Sato Overlay (threshold=0.10)\nBlue = Ridge Pixels', fontsize=11, fontweight='bold')
ax.axis('off')

ax = fig.add_subplot(gs[2, 3])
overlay = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2RGB)
frangi_mask = (frangi_response > 0.1).astype(np.uint8)
meijering_mask = (meijering_response > 0.1).astype(np.uint8)
sato_mask = (sato_response > 0.1).astype(np.uint8)
overlay[frangi_mask > 0] = [255, 0, 0]
overlay[meijering_mask > 0] = [0, 255, 0]
overlay[sato_mask > 0] = [0, 0, 255]
ax.imshow(overlay)
ax.set_title('Combined Overlay\nR=Frangi, G=Meijering, B=Sato', fontsize=11, fontweight='bold')
ax.axis('off')

fig.suptitle('Multi-Scale Ridge Detection: Filter Comparison', fontsize=18, fontweight='bold', y=0.98)
output_path = "frangi_ridge_filter_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Figure 2: Confidence level comparison
fig = plt.figure(figsize=(28, 16))
gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.2)

for idx, level in enumerate(confidence_levels):
    row = idx // 4
    col = idx % 4

    ax = fig.add_subplot(gs[row, col])

    # Create overlay
    overlay = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2RGB)
    ridge_mask = (frangi_response > level).astype(np.uint8)
    overlay[ridge_mask > 0] = [255, 255, 0]  # Yellow

    ax.imshow(overlay)
    pixel_count = np.sum(ridge_mask > 0)
    ax.set_title(f'Confidence Threshold = {level:.2f}\n{pixel_count} ridge pixels',
                 fontsize=11, fontweight='bold')
    ax.axis('off')

# Add original for reference
ax = fig.add_subplot(gs[3, 3])
ax.imshow(img_enhanced, cmap='gray')
ax.set_title('Original (CLAHE Enhanced)', fontsize=11, fontweight='bold')
ax.axis('off')

fig.suptitle('Frangi Ridge Detection: Confidence Threshold Comparison',
             fontsize=18, fontweight='bold', y=0.98)
output_path = "frangi_confidence_levels.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Figure 3: Detail crops of bottom-right region
print("\nCreating detail crops of shellfish farm region...")

# ROI in bottom-right (280-340 degrees, radius 600-1100)
roi_mask = np.zeros_like(img_original, dtype=bool)
for i in range(h):
    for j in range(w):
        angle = np.arctan2(i - center_y, j - center_x)
        radius = np.sqrt((j - center_x)**2 + (i - center_y)**2)
        angle_deg = np.rad2deg(angle)
        if angle_deg < 0:
            angle_deg += 360
        if (280 <= angle_deg <= 340) and (600 <= radius <= 1100):
            roi_mask[i, j] = True

rows, cols = np.where(roi_mask)
roi_y_min, roi_y_max = rows.min(), rows.max()
roi_x_min, roi_x_max = cols.min(), cols.max()

# Create detail figure
fig = plt.figure(figsize=(24, 18))
gs = GridSpec(4, 3, figure=fig, hspace=0.3, wspace=0.2)

detail_levels = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

for idx, level in enumerate(detail_levels):
    row = idx // 3
    col = idx % 3

    ax = fig.add_subplot(gs[row, col])

    # Crop to ROI
    img_crop = img_enhanced[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
    frangi_crop = frangi_response[roi_y_min:roi_y_max, roi_x_min:roi_x_max]

    # Create overlay
    overlay = cv2.cvtColor(img_crop, cv2.COLOR_GRAY2RGB)
    ridge_mask = (frangi_crop > level).astype(np.uint8)
    overlay[ridge_mask > 0] = [255, 255, 0]

    ax.imshow(overlay)
    pixel_count = np.sum(ridge_mask > 0)
    ax.set_title(f'Threshold = {level:.2f}\n{pixel_count} pixels',
                 fontsize=10, fontweight='bold')
    ax.axis('off')

# Add original crop
ax = fig.add_subplot(gs[3, 2])
img_crop = img_enhanced[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
ax.imshow(img_crop, cmap='gray')
ax.set_title('Original Crop\n(Bottom-Right Sector)', fontsize=10, fontweight='bold')
ax.axis('off')

fig.suptitle('Frangi Ridge Detection: Bottom-Right Detail (280-340°, r=600-1100)',
             fontsize=16, fontweight='bold', y=0.98)
output_path = "frangi_detail_confidence.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("Generated 3 visualization files:")
print("  1. frangi_ridge_filter_comparison.png - Filter comparison (Frangi/Meijering/Sato)")
print("  2. frangi_confidence_levels.png - Full image at 7 confidence levels")
print("  3. frangi_detail_confidence.png - Detail crops at 11 confidence levels")
print("\nFrangi Filter successfully detected ridge-like structures")
print("Next step: Ridge tracing with dynamic programming")
