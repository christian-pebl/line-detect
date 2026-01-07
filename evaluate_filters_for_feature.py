import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Define ROI mask (bottom right region)
h, w = img.shape
center_y, center_x = h // 2, w // 2
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)
theta_deg = (np.degrees(theta) + 180) % 360

# Define ROI
roi_angle_start = 280
roi_angle_end = 340
roi_radius_min = 100
roi_radius_max = int(np.max(r))

roi_mask = ((theta_deg >= roi_angle_start) | (theta_deg <= (roi_angle_end - 360))) & \
           (r >= roi_radius_min) & (r <= roi_radius_max)

print("="*80)
print("FILTER EVALUATION FOR LINEAR FEATURE ENHANCEMENT")
print("="*80)

# Dictionary to store all processed images and their scores
filter_results = {}

def evaluate_filter(name, image):
    """Evaluate how well a filter enhances the linear feature."""
    # Extract ROI
    roi_pixels = image[roi_mask]

    # Metric 1: Edge density (using Canny)
    edges = cv2.Canny(image, 50, 150)
    edge_density = np.sum(edges[roi_mask]) / (np.sum(roi_mask) * 255)

    # Metric 2: Contrast in ROI (std dev)
    contrast = np.std(roi_pixels)

    # Metric 3: SNR approximation (mean / std in ROI)
    snr = np.mean(roi_pixels) / (np.std(roi_pixels) + 1e-6)

    # Metric 4: Line detection count
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=5)
    line_count = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            mid_x, mid_y = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if 0 <= mid_y < h and 0 <= mid_x < w and roi_mask[mid_y, mid_x]:
                line_count += 1

    # Metric 5: Dynamic range in ROI
    dynamic_range = np.max(roi_pixels) - np.min(roi_pixels)

    # Metric 6: Gradient magnitude
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx**2 + sobely**2)
    avg_gradient = np.mean(gradient_mag[roi_mask])

    # Composite score (weighted combination)
    score = (
        edge_density * 100 +
        contrast * 0.5 +
        line_count * 0.1 +
        dynamic_range * 0.01 +
        avg_gradient * 0.05
    )

    return {
        'edge_density': edge_density,
        'contrast': contrast,
        'snr': snr,
        'line_count': line_count,
        'dynamic_range': dynamic_range,
        'avg_gradient': avg_gradient,
        'composite_score': score
    }

# ===== RECREATE ALL FILTERS FROM PREVIOUS RUNS =====
print("\nRecreating and evaluating all filters...")

filters_to_test = {}

# CONTRAST ENHANCEMENT FILTERS
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
filters_to_test['CLAHE'] = clahe.apply(img)

filters_to_test['Adaptive Histogram Eq'] = cv2.equalizeHist(img)

gamma = 1.5
filters_to_test['Gamma 1.5'] = np.uint8(np.power(img / 255.0, 1.0 / gamma) * 255.0)

gamma = 0.7
filters_to_test['Gamma 0.7'] = np.uint8(np.power(img / 255.0, 1.0 / gamma) * 255.0)

# NOISE REDUCTION FILTERS
filters_to_test['Median Filter'] = cv2.medianBlur(img, 5)
filters_to_test['Bilateral Filter'] = cv2.bilateralFilter(img, 9, 75, 75)
filters_to_test['Gaussian Blur'] = cv2.GaussianBlur(img, (5, 5), 0)
filters_to_test['Non-Local Means'] = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

# MORPHOLOGICAL FILTERS
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
filters_to_test['White Top-Hat'] = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
filters_to_test['Black Top-Hat'] = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
filters_to_test['Morph Gradient'] = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)
filters_to_test['Morph Opening'] = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
filters_to_test['Morph Closing'] = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

tophat_enhanced = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
filters_to_test['Original + Top-Hat'] = cv2.add(img, tophat_enhanced)

# EDGE ENHANCEMENT FILTERS
filters_to_test['Canny Edges'] = cv2.Canny(img, 50, 150)

sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel_mag = np.sqrt(sobelx**2 + sobely**2)
filters_to_test['Sobel Magnitude'] = np.uint8(np.clip(sobel_mag, 0, 255))

laplacian = cv2.Laplacian(img, cv2.CV_64F)
filters_to_test['Laplacian'] = np.uint8(np.clip(np.abs(laplacian), 0, 255))

# SHARPENING
kernel_sharpen = np.array([[-1,-1,-1],
                           [-1, 9,-1],
                           [-1,-1,-1]])
filters_to_test['Sharpening'] = cv2.filter2D(img, -1, kernel_sharpen)

# UNSHARP MASK
gaussian = cv2.GaussianBlur(img, (5, 5), 1.0)
filters_to_test['Unsharp Mask'] = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)

# HIGH-PASS FILTER
lowpass = cv2.GaussianBlur(img, (21, 21), 0)
filters_to_test['High-Pass Filter'] = cv2.subtract(img, lowpass)

# INPAINTING (if there are gaps, fill them first)
threshold = 15
mask = (img < threshold).astype(np.uint8) * 255
kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small)
filters_to_test['Telea Inpaint'] = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)

# Add original for baseline
filters_to_test['Original'] = img

# ===== EVALUATE ALL FILTERS =====
print(f"\nEvaluating {len(filters_to_test)} filters...")

results = []
for name, filtered_img in filters_to_test.items():
    metrics = evaluate_filter(name, filtered_img)
    metrics['name'] = name
    metrics['image'] = filtered_img
    results.append(metrics)

# Sort by composite score
results.sort(key=lambda x: x['composite_score'], reverse=True)

# ===== PRINT RESULTS =====
print("\n" + "="*80)
print("RANKING: Best Filters for Linear Feature Enhancement")
print("="*80)
print(f"{'Rank':<5} {'Filter Name':<25} {'Score':<10} {'Edge%':<10} {'Lines':<8} {'Contrast':<10}")
print("-"*80)

for i, result in enumerate(results[:15], 1):  # Top 15
    print(f"{i:<5} {result['name']:<25} {result['composite_score']:<10.2f} "
          f"{result['edge_density']*100:<10.2f} {result['line_count']:<8} "
          f"{result['contrast']:<10.2f}")

# ===== DETAILED METRICS TABLE =====
print("\n" + "="*80)
print("DETAILED METRICS FOR TOP 10 FILTERS")
print("="*80)

for i, result in enumerate(results[:10], 1):
    print(f"\n{i}. {result['name']}")
    print(f"   Composite Score:  {result['composite_score']:.2f}")
    print(f"   Edge Density:     {result['edge_density']*100:.2f}%")
    print(f"   Contrast (std):   {result['contrast']:.2f}")
    print(f"   Line Count:       {result['line_count']}")
    print(f"   Dynamic Range:    {result['dynamic_range']}")
    print(f"   Avg Gradient:     {result['avg_gradient']:.2f}")
    print(f"   SNR:              {result['snr']:.2f}")

# ===== CREATE VISUAL COMPARISON =====
print("\n" + "="*80)
print("Creating visual comparison of top filters...")
print("="*80)

top_n = 12
fig = plt.figure(figsize=(20, 15))
gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.25)

for i in range(min(top_n, len(results))):
    row = i // 4
    col = i % 4

    ax = fig.add_subplot(gs[row, col])

    # Highlight ROI
    display_img = results[i]['image'].copy()
    if len(display_img.shape) == 2:  # Grayscale
        # Create RGB version with ROI overlay
        display_rgb = cv2.cvtColor(display_img, cv2.COLOR_GRAY2RGB)
        display_rgb[roi_mask, 0] = np.clip(display_rgb[roi_mask, 0] * 1.2, 0, 255)  # Boost red in ROI
        ax.imshow(display_rgb)
    else:
        ax.imshow(display_img)

    title = f"{i+1}. {results[i]['name']}\nScore: {results[i]['composite_score']:.1f}"
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.axis('off')

fig.suptitle('Top Filters for Linear Feature Enhancement (Bottom Right ROI)',
             fontsize=16, fontweight='bold', y=0.995)

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\filter_ranking_for_feature.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved comparison to: {output_path}")

plt.close()

print("\n" + "="*80)
print("EVALUATION COMPLETE")
print("="*80)
