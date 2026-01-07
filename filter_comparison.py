import cv2
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load the image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Dictionary to store all processed images
processed_images = {}

# ===== POINT 3: CONTRAST ENHANCEMENT =====
print("Applying contrast enhancement filters...")

# 3.1 CLAHE (Contrast Limited Adaptive Histogram Equalization)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
processed_images['CLAHE\n(clipLimit=3.0)'] = clahe.apply(img)

# 3.2 Adaptive Histogram Equalization (standard)
processed_images['Adaptive Histogram\nEqualization'] = cv2.equalizeHist(img)

# 3.3 Gamma Correction (brighten)
gamma = 1.5
gamma_corrected = np.power(img / 255.0, 1.0 / gamma) * 255.0
processed_images['Gamma Correction\n(γ=1.5)'] = gamma_corrected.astype(np.uint8)

# 3.4 Gamma Correction (darken)
gamma = 0.7
gamma_dark = np.power(img / 255.0, 1.0 / gamma) * 255.0
processed_images['Gamma Correction\n(γ=0.7)'] = gamma_dark.astype(np.uint8)

# ===== POINT 4: NOISE AND ARTIFACT REDUCTION =====
print("Applying noise and artifact reduction filters...")

# 4.1 Median Filtering
processed_images['Median Filter\n(kernel=5)'] = cv2.medianBlur(img, 5)

# 4.2 Bilateral Filtering
processed_images['Bilateral Filter\n(d=9, σ=75)'] = cv2.bilateralFilter(img, 9, 75, 75)

# 4.3 Gaussian Blur
processed_images['Gaussian Blur\n(kernel=5)'] = cv2.GaussianBlur(img, (5, 5), 0)

# 4.4 Non-local Means Denoising
processed_images['Non-Local Means\nDenoising'] = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

# 4.5 Radial Artifact Suppression (simplified - using morphological opening)
# Create a circular kernel
kernel_size = 3
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
radial_suppressed = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
processed_images['Radial Artifact\nSuppression'] = radial_suppressed

# 4.6 Wiener-like filtering using Gaussian + Laplacian
gaussian = cv2.GaussianBlur(img, (5, 5), 1.0)
laplacian = cv2.Laplacian(gaussian, cv2.CV_64F)
wiener_like = gaussian - 0.3 * laplacian
wiener_like = np.clip(wiener_like, 0, 255).astype(np.uint8)
processed_images['Edge-Preserving\nSmoothing'] = wiener_like

# ===== POINT 5: MORPHOLOGICAL PROCESSING =====
print("Applying morphological processing filters...")

# 5.1 Top-hat Transform (white)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
processed_images['White Top-Hat\n(kernel=15)'] = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)

# 5.2 Black-hat Transform
processed_images['Black Top-Hat\n(kernel=15)'] = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)

# 5.3 Morphological Gradient
processed_images['Morphological\nGradient'] = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)

# 5.4 Opening (erosion followed by dilation)
processed_images['Morphological\nOpening'] = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

# 5.5 Closing (dilation followed by erosion)
processed_images['Morphological\nClosing'] = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

# 5.6 Directional morphology (line detection)
# Create a line kernel oriented diagonally (for detecting linear structures)
line_kernel = np.zeros((15, 15), dtype=np.uint8)
line_kernel[7, :] = 1  # Horizontal line
morph_line = cv2.morphologyEx(img, cv2.MORPH_OPEN, line_kernel)
processed_images['Horizontal Line\nDetection'] = morph_line

# 5.7 Enhanced Top-hat + Original
tophat_enhanced = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
enhanced_combo = cv2.add(img, tophat_enhanced)
processed_images['Original +\nTop-Hat'] = enhanced_combo

# ===== CREATE COMBINED VISUALIZATION =====
print("Creating visualization grid...")

# Add original image
all_images = [('Original\nImage', img)] + list(processed_images.items())

# Calculate grid size
n_images = len(all_images)
n_cols = 5
n_rows = int(np.ceil(n_images / n_cols))

# Create figure with subplots
fig = plt.figure(figsize=(25, n_rows * 5))
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)

for idx, (label, image) in enumerate(all_images):
    row = idx // n_cols
    col = idx % n_cols

    ax = fig.add_subplot(gs[row, col])
    ax.imshow(image, cmap='gray', aspect='equal')
    ax.set_title(label, fontsize=14, fontweight='bold', pad=10)
    ax.axis('off')

# Add overall title
fig.suptitle('Acoustic Scan Image Processing Comparison - scan02_40-80m',
             fontsize=20, fontweight='bold', y=0.995)

# Save the figure
output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\filter_comparison_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved output to: {output_path}")

# Also create a high-resolution version
output_path_hires = output_path.replace('.png', '_hires.png')
plt.savefig(output_path_hires, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved high-res output to: {output_path_hires}")

plt.close()

print("\nProcessing complete!")
print(f"Total filters applied: {len(processed_images)}")
