import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("INPAINTING + MORPHOLOGY COMBINATIONS")
print("="*80)

h, w = img_original.shape
center_y, center_x = h // 2, w // 2

# Create mask for inpainting
threshold = 15
mask = (img_original < threshold).astype(np.uint8) * 255
kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)

# Create radial interpolation
print("Creating radial angular interpolation...")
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

# Inpainting methods
print("Applying inpainting methods...")
inpainted_images = {
    'Telea (r=7)': cv2.inpaint(img_original, mask, 7, cv2.INPAINT_TELEA),
    'Navier-Stokes (r=7)': cv2.inpaint(img_original, mask, 7, cv2.INPAINT_NS),
    'Morph Closing (k=15)': cv2.morphologyEx(img_original, cv2.MORPH_CLOSE,
                                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
    'Radial Interpolation': radial_interp
}

# Morphological operations to apply
print("Defining morphological operations...")

def apply_morphology(image, operation, kernel_size=15):
    """Apply morphological operation to image."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    if operation == 'gradient':
        return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
    elif operation == 'tophat':
        return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    elif operation == 'closing':
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    elif operation == 'opening':
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    elif operation == 'tophat+closing':
        tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        return cv2.morphologyEx(tophat, cv2.MORPH_CLOSE, kernel)
    elif operation == 'gradient+closing':
        gradient = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
        return cv2.morphologyEx(gradient, cv2.MORPH_CLOSE, kernel)
    elif operation == 'closing+gradient':
        closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        return cv2.morphologyEx(closed, cv2.MORPH_GRADIENT, kernel)
    elif operation == 'tophat+gradient':
        tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        return cv2.morphologyEx(tophat, cv2.MORPH_GRADIENT, kernel)
    elif operation == 'enhanced (tophat+orig)':
        tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        return cv2.add(image, tophat)
    else:
        return image

# Morphological operations to test
morph_operations = [
    'none',
    'gradient',
    'tophat',
    'closing',
    'tophat+closing',
    'gradient+closing',
    'closing+gradient',
    'tophat+gradient',
    'enhanced (tophat+orig)'
]

# Different kernel sizes to test
kernel_sizes = [7, 15, 25]

print(f"Generating combinations...")
print(f"  {len(inpainted_images)} inpainting methods")
print(f"  {len(morph_operations)} morphological operations")
print(f"  {len(kernel_sizes)} kernel sizes")
print(f"  Total combinations: {len(inpainted_images) * len(morph_operations) * len(kernel_sizes)}")

# Store all results
all_results = []

for inpaint_name, inpainted in inpainted_images.items():
    for morph_op in morph_operations:
        for kernel_size in kernel_sizes:
            if morph_op == 'none':
                result = inpainted
                label = f"{inpaint_name}\n(no morph)"
            else:
                result = apply_morphology(inpainted, morph_op, kernel_size)
                label = f"{inpaint_name}\n{morph_op} (k={kernel_size})"

            all_results.append({
                'image': result,
                'label': label,
                'inpaint': inpaint_name,
                'morph': morph_op,
                'kernel': kernel_size
            })

print(f"Generated {len(all_results)} total combinations")

# Create comprehensive visualization
print("\nCreating visualization...")

# Strategy: Create separate figures for each inpainting method
for inpaint_name in inpainted_images.keys():
    # Filter results for this inpainting method
    filtered_results = [r for r in all_results if r['inpaint'] == inpaint_name]

    # Calculate grid size
    n_images = len(filtered_results)
    n_cols = 6
    n_rows = int(np.ceil(n_images / n_cols))

    fig = plt.figure(figsize=(30, n_rows * 5))
    gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)

    for idx, result in enumerate(filtered_results):
        row = idx // n_cols
        col = idx % n_cols

        ax = fig.add_subplot(gs[row, col])
        ax.imshow(result['image'], cmap='gray', aspect='equal')
        ax.set_title(result['label'], fontsize=10, fontweight='bold', pad=10)
        ax.axis('off')

    # Clean filename
    filename = inpaint_name.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')

    fig.suptitle(f'{inpaint_name} + Morphological Operations',
                 fontsize=18, fontweight='bold', y=0.995)

    output_path = f"inpainting_morph_{filename}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {output_path}")
    plt.close()

# Create a master comparison showing best combinations
print("\nCreating master comparison...")

# Select key combinations to showcase
key_combinations = [
    # Original + inpainting only
    ('Telea (r=7)', 'none', 7),
    ('Navier-Stokes (r=7)', 'none', 7),
    ('Radial Interpolation', 'none', 7),

    # Gradient
    ('Telea (r=7)', 'gradient', 15),
    ('Radial Interpolation', 'gradient', 15),

    # Top-hat
    ('Telea (r=7)', 'tophat', 15),
    ('Radial Interpolation', 'tophat', 15),

    # Combinations
    ('Telea (r=7)', 'tophat+closing', 15),
    ('Radial Interpolation', 'tophat+closing', 15),
    ('Telea (r=7)', 'gradient+closing', 15),
    ('Radial Interpolation', 'gradient+closing', 15),
    ('Telea (r=7)', 'enhanced (tophat+orig)', 15),
    ('Radial Interpolation', 'enhanced (tophat+orig)', 15),

    # Different kernel sizes
    ('Radial Interpolation', 'gradient', 7),
    ('Radial Interpolation', 'gradient', 25),
]

fig = plt.figure(figsize=(30, 20))
n_cols = 5
n_rows = int(np.ceil(len(key_combinations) / n_cols))
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)

for idx, (inpaint, morph, kernel) in enumerate(key_combinations):
    # Find matching result
    matching = [r for r in all_results
                if r['inpaint'] == inpaint
                and r['morph'] == morph
                and r['kernel'] == kernel]

    if not matching:
        continue

    result = matching[0]

    row = idx // n_cols
    col = idx % n_cols

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(result['image'], cmap='gray', aspect='equal')
    ax.set_title(result['label'], fontsize=11, fontweight='bold', pad=10)
    ax.axis('off')

fig.suptitle('Inpainting + Morphology: Key Combinations',
             fontsize=20, fontweight='bold', y=0.995)

output_path = "inpainting_morph_master_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved master comparison: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"Generated {len(inpainted_images)} individual comparison sheets")
print(f"Generated 1 master comparison")
print(f"Total images created: {len(all_results)}")
