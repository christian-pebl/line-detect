import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata, RBFInterpolator
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load the image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("Creating mask for black streaks...")
# Create mask for black/dark areas (these are the gaps we want to fill)
# Threshold to identify very dark pixels
threshold = 15  # Adjust this to capture the black streaks
mask = (img < threshold).astype(np.uint8) * 255

# Clean up the mask - remove very small regions
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

print(f"Mask covers {np.sum(mask > 0) / mask.size * 100:.2f}% of image")

# Dictionary to store all processed images
processed_images = {}

# ===== METHOD 1: TELEA INPAINTING =====
print("Applying Telea inpainting...")
processed_images['Telea Inpainting\n(radius=3)'] = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

# ===== METHOD 2: NAVIER-STOKES INPAINTING =====
print("Applying Navier-Stokes inpainting...")
processed_images['Navier-Stokes\nInpainting (r=3)'] = cv2.inpaint(img, mask, 3, cv2.INPAINT_NS)

# ===== METHOD 3: LARGER RADIUS TELEA =====
print("Applying larger radius Telea...")
processed_images['Telea Inpainting\n(radius=7)'] = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)

# ===== METHOD 4: LARGER RADIUS NS =====
print("Applying larger radius NS...")
processed_images['Navier-Stokes\nInpainting (r=7)'] = cv2.inpaint(img, mask, 7, cv2.INPAINT_NS)

# ===== METHOD 5: MORPHOLOGICAL CLOSING =====
print("Applying morphological closing...")
kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
processed_images['Morphological\nClosing (k=15)'] = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel_large)

# ===== METHOD 6: RADIAL INTERPOLATION =====
print("Applying radial interpolation...")
h, w = img.shape
center_y, center_x = h // 2, w // 2

# Convert to polar coordinates
y, x = np.ogrid[:h, :w]
x = x - center_x
y = y - center_y
r = np.sqrt(x*x + y*y)
theta = np.arctan2(y, x)

# For each radius, interpolate along the angular direction
radial_interp = img.copy()
max_radius = int(np.sqrt(center_x**2 + center_y**2))

for radius in range(0, max_radius, 1):
    # Get pixels at this radius
    radius_mask = (r >= radius - 0.5) & (r < radius + 0.5)
    if not np.any(radius_mask):
        continue

    # Get the angles and values at this radius
    angles = theta[radius_mask].flatten()
    values = img[radius_mask].flatten()

    # Only interpolate if we have dark spots
    dark_spots = values < threshold
    if not np.any(dark_spots):
        continue

    # Keep only non-dark values for interpolation
    good_angles = angles[~dark_spots]
    good_values = values[~dark_spots]

    if len(good_angles) < 3:  # Not enough data to interpolate
        continue

    # Interpolate to fill all angles at this radius
    # Handle wrap-around at -pi/pi
    angles_interp = angles

    # Use circular interpolation
    # Duplicate data at boundaries for continuity
    extended_angles = np.concatenate([good_angles - 2*np.pi, good_angles, good_angles + 2*np.pi])
    extended_values = np.tile(good_values, 3)

    # Sort by angle
    sort_idx = np.argsort(extended_angles)
    extended_angles = extended_angles[sort_idx]
    extended_values = extended_values[sort_idx]

    # Interpolate
    interpolated = np.interp(angles_interp, extended_angles, extended_values)

    # Update only the dark spots
    values[dark_spots] = interpolated[dark_spots]
    radial_interp[radius_mask] = values.reshape(radius_mask[radius_mask].shape)

processed_images['Radial Angular\nInterpolation'] = radial_interp

# ===== METHOD 7: GAUSSIAN BLUR INPAINTING =====
print("Applying Gaussian blur inpainting...")
# Blur the image heavily
blurred = cv2.GaussianBlur(img, (21, 21), 0)
# Blend based on mask
gaussian_inpaint = np.where(mask > 0, blurred, img)
processed_images['Gaussian Blur\nFilling'] = gaussian_inpaint.astype(np.uint8)

# ===== METHOD 8: MEDIAN FILLING =====
print("Applying median filling...")
median_filtered = cv2.medianBlur(img, 11)
median_inpaint = np.where(mask > 0, median_filtered, img)
processed_images['Median Filter\nFilling'] = median_inpaint.astype(np.uint8)

# ===== METHOD 9: BILATERAL FILLING =====
print("Applying bilateral filling...")
bilateral = cv2.bilateralFilter(img, 15, 80, 80)
bilateral_inpaint = np.where(mask > 0, bilateral, img)
processed_images['Bilateral Filter\nFilling'] = bilateral_inpaint.astype(np.uint8)

# ===== METHOD 10: ITERATIVE INPAINTING =====
print("Applying iterative inpainting...")
iterative = img.copy().astype(float)
temp_mask = mask.copy()
for iteration in range(5):
    # Dilate the known region slightly
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    known = (temp_mask == 0).astype(np.uint8) * 255
    dilated_known = cv2.dilate(known, kernel_small)

    # Get newly covered pixels
    new_pixels = (dilated_known > 0) & (temp_mask > 0)

    if not np.any(new_pixels):
        break

    # For each new pixel, average its neighbors
    blurred = cv2.GaussianBlur(iterative.astype(np.uint8), (5, 5), 0)
    iterative[new_pixels] = blurred[new_pixels]

    # Update mask
    temp_mask[new_pixels] = 0

processed_images['Iterative Diffusion\n(5 iterations)'] = iterative.astype(np.uint8)

# ===== METHOD 11: SECTOR-WISE INTERPOLATION =====
print("Applying sector-wise interpolation...")
sector_interp = img.copy()
n_sectors = 360
for sector_idx in range(n_sectors):
    angle_start = -np.pi + sector_idx * (2 * np.pi / n_sectors)
    angle_end = -np.pi + (sector_idx + 1) * (2 * np.pi / n_sectors)

    sector_mask = (theta >= angle_start) & (theta < angle_end)
    if not np.any(sector_mask):
        continue

    # Get radii and values in this sector
    radii = r[sector_mask].flatten()
    values = img[sector_mask].flatten()

    # Check for dark spots
    dark_spots = values < threshold
    if not np.any(dark_spots):
        continue

    good_radii = radii[~dark_spots]
    good_values = values[~dark_spots]

    if len(good_radii) < 2:
        continue

    # Interpolate along radius
    interpolated = np.interp(radii, good_radii, good_values)
    values[dark_spots] = interpolated[dark_spots]
    sector_interp[sector_mask] = values.reshape(sector_mask[sector_mask].shape)

processed_images['Sector-Wise Radial\nInterpolation'] = sector_interp

# ===== METHOD 12: HYBRID (Inpainting + CLAHE) =====
print("Applying hybrid method...")
hybrid = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
hybrid = clahe.apply(hybrid)
processed_images['Telea + CLAHE\nEnhancement'] = hybrid

# ===== CREATE COMBINED VISUALIZATION =====
print("Creating visualization grid...")

# Add original image and mask
all_images = [
    ('Original\nImage', img),
    ('Detected Mask\n(areas to fill)', mask)
] + list(processed_images.items())

# Calculate grid size
n_images = len(all_images)
n_cols = 4
n_rows = int(np.ceil(n_images / n_cols))

# Create figure with subplots
fig = plt.figure(figsize=(20, n_rows * 5))
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)

for idx, (label, image) in enumerate(all_images):
    row = idx // n_cols
    col = idx % n_cols

    ax = fig.add_subplot(gs[row, col])

    # Use appropriate colormap
    if 'Mask' in label:
        ax.imshow(image, cmap='Reds', aspect='equal')
    else:
        ax.imshow(image, cmap='gray', aspect='equal')

    ax.set_title(label, fontsize=13, fontweight='bold', pad=10)
    ax.axis('off')

# Add overall title
fig.suptitle('Inpainting Methods for Filling Black Streaks - scan02_40-80m',
             fontsize=18, fontweight='bold', y=0.995)

# Save the figure
output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\inpainting_comparison_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved output to: {output_path}")

# Also create a high-resolution version
output_path_hires = output_path.replace('.png', '_hires.png')
plt.savefig(output_path_hires, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved high-res output to: {output_path_hires}")

plt.close()

# Save the mask for reference
mask_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\detected_mask.png"
cv2.imwrite(mask_path, mask)
print(f"Saved mask to: {mask_path}")

print("\nProcessing complete!")
print(f"Total inpainting methods: {len(processed_images)}")
