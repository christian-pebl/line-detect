import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*70)
print("IMAGE ANALYSIS: Linear Feature in Bottom Right")
print("="*70)

# Get image properties
h, w = img.shape
center_y, center_x = h // 2, w // 2

print(f"\nImage dimensions: {w} x {h}")
print(f"Center point: ({center_x}, {center_y})")

# Define the region of interest (bottom right - approximately 4-5 o'clock position)
# In a circular image, bottom right is roughly 225-315 degrees
print("\n" + "="*70)
print("STEP 1: LOCATING LINEAR FEATURE")
print("="*70)

# Convert to polar coordinates for angular analysis
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)  # Range: -pi to pi

# Convert theta to degrees for easier interpretation (0 = right, 90 = down, 180 = left, 270 = up)
theta_deg = (np.degrees(theta) + 180) % 360

# Bottom right region: approximately 280-340 degrees (or -80 to -20 from perspective)
roi_angle_start = 280
roi_angle_end = 340
roi_radius_min = 100
roi_radius_max = int(np.max(r))

roi_mask = ((theta_deg >= roi_angle_start) | (theta_deg <= (roi_angle_end - 360))) & \
           (r >= roi_radius_min) & (r <= roi_radius_max)

# Also create a tighter ROI for the actual feature
feature_roi_mask = ((theta_deg >= 300) | (theta_deg <= 330)) & \
                   (r >= 200) & (r <= roi_radius_max)

print(f"ROI angular range: {roi_angle_start}° to {roi_angle_end}°")
print(f"ROI radial range: {roi_radius_min} to {roi_radius_max} pixels")
print(f"ROI covers {np.sum(roi_mask) / roi_mask.size * 100:.2f}% of image")

# Extract ROI statistics
roi_pixels = img[roi_mask]
print(f"\nROI Statistics:")
print(f"  Mean intensity: {np.mean(roi_pixels):.2f}")
print(f"  Std deviation: {np.std(roi_pixels):.2f}")
print(f"  Min intensity: {np.min(roi_pixels)}")
print(f"  Max intensity: {np.max(roi_pixels)}")
print(f"  Dynamic range: {np.max(roi_pixels) - np.min(roi_pixels)}")

# Compare with rest of image
non_roi_pixels = img[~roi_mask]
print(f"\nNon-ROI Statistics (for comparison):")
print(f"  Mean intensity: {np.mean(non_roi_pixels):.2f}")
print(f"  Std deviation: {np.std(non_roi_pixels):.2f}")

# ===== EDGE DETECTION ANALYSIS =====
print("\n" + "="*70)
print("STEP 2: EDGE DETECTION ANALYSIS")
print("="*70)

# Apply edge detection to identify linear structures
edges_canny = cv2.Canny(img, 50, 150)
edges_sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
edges_sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
edges_sobel_mag = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
edges_sobel_mag = np.uint8(np.clip(edges_sobel_mag, 0, 255))

# Count edge pixels in ROI
roi_edges = np.sum(edges_canny[roi_mask]) / 255
total_edges = np.sum(edges_canny) / 255
print(f"Edge pixels in ROI: {roi_edges:.0f}")
print(f"Edge density in ROI: {roi_edges / np.sum(roi_mask) * 100:.3f}%")
print(f"Edge density overall: {total_edges / img.size * 100:.3f}%")

# Hough Line Detection
lines = cv2.HoughLinesP(edges_canny, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
if lines is not None:
    print(f"\nHough Transform detected {len(lines)} line segments")

    # Count lines in ROI
    lines_in_roi = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # Check if line midpoint is in ROI
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        if roi_mask[int(mid_y), int(mid_x)]:
            lines_in_roi += 1

    print(f"Lines in bottom-right ROI: {lines_in_roi}")
else:
    print("\nNo lines detected by Hough Transform")

# ===== DIRECTIONAL ANALYSIS =====
print("\n" + "="*70)
print("STEP 3: DIRECTIONAL STRUCTURE ANALYSIS")
print("="*70)

# Analyze gradient orientation in ROI
angles_sobel = np.arctan2(edges_sobel_y, edges_sobel_x)
roi_angles = angles_sobel[roi_mask]

print(f"Gradient orientations in ROI (degrees):")
print(f"  Dominant orientation: {np.degrees(np.median(roi_angles)):.1f}°")

# ===== RADIAL PATTERN ANALYSIS =====
print("\n" + "="*70)
print("STEP 4: RADIAL PATTERN ANALYSIS")
print("="*70)

# Analyze intensity along radial lines in the ROI
radial_profiles = []
test_angles = np.linspace(300, 330, 10)  # Sample angles in bottom-right

for angle in test_angles:
    angle_rad = np.radians(angle)
    mask = np.abs(theta_deg - angle) < 2  # 2-degree wide slice
    mask = mask & (r > roi_radius_min)

    if np.sum(mask) > 0:
        radii = r[mask].flatten()
        intensities = img[mask].flatten()

        # Sort by radius
        sort_idx = np.argsort(radii)
        radii = radii[sort_idx]
        intensities = intensities[sort_idx]

        radial_profiles.append((angle, radii, intensities))

print(f"Analyzed {len(radial_profiles)} radial profiles in ROI")

# Calculate variance along radial profiles (high variance = structured features)
variances = []
for angle, radii, intensities in radial_profiles:
    if len(intensities) > 10:
        # Use gradient to detect sharp transitions
        gradient = np.abs(np.diff(intensities))
        variances.append((angle, np.mean(gradient)))

if variances:
    variances.sort(key=lambda x: x[1], reverse=True)
    print(f"\nAngles with highest structural variation:")
    for i, (angle, var) in enumerate(variances[:3]):
        print(f"  {i+1}. {angle:.1f}° - gradient variance: {var:.2f}")

# ===== CREATE VISUALIZATION =====
print("\n" + "="*70)
print("CREATING VISUALIZATION")
print("="*70)

fig = plt.figure(figsize=(20, 12))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)

# 1. Original with ROI highlighted
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img, cmap='gray')
# Draw ROI sector
roi_overlay = np.zeros_like(img)
roi_overlay[roi_mask] = 255
ax1.imshow(roi_overlay, cmap='Reds', alpha=0.3)
ax1.set_title('Original + ROI\n(Bottom Right Sector)', fontweight='bold')
ax1.axis('off')

# 2. Zoomed ROI
ax2 = fig.add_subplot(gs[0, 1])
roi_display = img.copy()
roi_display[~roi_mask] = roi_display[~roi_mask] // 3  # Dim non-ROI
ax2.imshow(roi_display, cmap='gray')
ax2.set_title('ROI Highlighted\n(Dimmed Background)', fontweight='bold')
ax2.axis('off')

# 3. Edge detection (Canny)
ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(edges_canny, cmap='gray')
ax3.set_title('Canny Edge Detection', fontweight='bold')
ax3.axis('off')

# 4. Sobel magnitude
ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(edges_sobel_mag, cmap='hot')
ax4.set_title('Sobel Gradient Magnitude', fontweight='bold')
ax4.axis('off')

# 5. Hough lines
ax5 = fig.add_subplot(gs[1, 0])
img_lines = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        if roi_mask[int(mid_y), int(mid_x)]:
            cv2.line(img_lines, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            cv2.line(img_lines, (x1, y1), (x2, y2), (255, 0, 0), 1)
ax5.imshow(cv2.cvtColor(img_lines, cv2.COLOR_BGR2RGB))
ax5.set_title('Hough Line Detection\n(Green=ROI, Blue=Other)', fontweight='bold')
ax5.axis('off')

# 6. Intensity histogram comparison
ax6 = fig.add_subplot(gs[1, 1])
ax6.hist(roi_pixels, bins=50, alpha=0.7, label='ROI', color='red', density=True)
ax6.hist(non_roi_pixels, bins=50, alpha=0.5, label='Non-ROI', color='blue', density=True)
ax6.set_xlabel('Intensity')
ax6.set_ylabel('Density')
ax6.set_title('Intensity Distribution', fontweight='bold')
ax6.legend()
ax6.grid(alpha=0.3)

# 7. Radial profiles
ax7 = fig.add_subplot(gs[1, 2])
for i, (angle, radii, intensities) in enumerate(radial_profiles[:5]):
    ax7.plot(radii, intensities, alpha=0.7, label=f'{angle:.0f}°')
ax7.set_xlabel('Radius (pixels)')
ax7.set_ylabel('Intensity')
ax7.set_title('Radial Intensity Profiles\n(Sample Angles in ROI)', fontweight='bold')
ax7.legend(fontsize=8)
ax7.grid(alpha=0.3)

# 8. Gradient orientation
ax8 = fig.add_subplot(gs[1, 3])
gradient_viz = np.zeros_like(img)
gradient_viz[roi_mask] = edges_sobel_mag[roi_mask]
ax8.imshow(gradient_viz, cmap='hot')
ax8.set_title('Gradient Magnitude\n(ROI Only)', fontweight='bold')
ax8.axis('off')

# 9-12. Show different enhancement techniques on ROI
# CLAHE
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
img_clahe = clahe.apply(img)
ax9 = fig.add_subplot(gs[2, 0])
roi_clahe = img_clahe.copy()
roi_clahe[~roi_mask] = roi_clahe[~roi_mask] // 3
ax9.imshow(roi_clahe, cmap='gray')
ax9.set_title('CLAHE on ROI', fontweight='bold')
ax9.axis('off')

# Top-hat
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
img_tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
ax10 = fig.add_subplot(gs[2, 1])
roi_tophat = img_tophat.copy()
roi_tophat[~roi_mask] = 0
ax10.imshow(roi_tophat, cmap='gray')
ax10.set_title('Top-Hat on ROI', fontweight='bold')
ax10.axis('off')

# Bilateral filter
img_bilateral = cv2.bilateralFilter(img, 9, 75, 75)
ax11 = fig.add_subplot(gs[2, 2])
roi_bilateral = img_bilateral.copy()
roi_bilateral[~roi_mask] = roi_bilateral[~roi_mask] // 3
ax11.imshow(roi_bilateral, cmap='gray')
ax11.set_title('Bilateral Filter on ROI', fontweight='bold')
ax11.axis('off')

# Directional enhancement (horizontal)
kernel_h = np.array([[-1, -1, -1],
                      [ 2,  2,  2],
                      [-1, -1, -1]])
img_dir = cv2.filter2D(img, -1, kernel_h)
ax12 = fig.add_subplot(gs[2, 3])
roi_dir = img_dir.copy()
roi_dir[~roi_mask] = np.mean(roi_dir[~roi_mask])
ax12.imshow(roi_dir, cmap='gray')
ax12.set_title('Directional Enhancement\non ROI', fontweight='bold')
ax12.axis('off')

fig.suptitle('Linear Feature Analysis - Bottom Right Region',
             fontsize=18, fontweight='bold', y=0.995)

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\linear_feature_analysis.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved analysis to: {output_path}")

plt.close()

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
