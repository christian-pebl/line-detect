import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.filters import frangi
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
from scipy.interpolate import splprep, splev
import json

print("="*80)
print("POLAR RIDGE DETECTION - Working with Raw Sonar Data")
print("="*80)

# Load raw data
npz_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
meta_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_meta.json"
jpg_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

with open(meta_path, 'r') as f:
    metadata = json.load(f)

data = np.load(npz_path)
polar_db = data['polar_db']  # (1250 angles, 720 ranges)
r_min = float(data['r_min'])
r_max = float(data['r_max'])

# Load reference JPG
img_jpg = cv2.imread(jpg_path, cv2.IMREAD_GRAYSCALE)

print(f"\n[1/7] Loaded polar data: {polar_db.shape}")
print(f"   Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")
print(f"   Also loaded reference JPG: {img_jpg.shape}")

# Step 1: Preprocess - fill NaNs and normalize
print("\n[2/7] Preprocessing polar data...")

# Replace NaN with local interpolation
polar_filled = polar_db.copy()
for angle_idx in range(polar_db.shape[0]):
    ping = polar_db[angle_idx, :]
    nan_mask = np.isnan(ping)
    if np.any(nan_mask) and not np.all(nan_mask):
        # Interpolate NaN values
        valid_indices = np.where(~nan_mask)[0]
        valid_values = ping[~nan_mask]
        if len(valid_indices) > 1:
            nan_indices = np.where(nan_mask)[0]
            interpolated = np.interp(nan_indices, valid_indices, valid_values)
            polar_filled[angle_idx, nan_indices] = interpolated

# Fill remaining NaNs with median
remaining_nans = np.isnan(polar_filled)
if np.any(remaining_nans):
    median_val = np.nanmedian(polar_db)
    polar_filled[remaining_nans] = median_val

print(f"   Filled {np.sum(np.isnan(polar_db))} NaN values")

# Normalize to 0-1 range
valid_mask = ~np.isnan(polar_db)
p5 = np.percentile(polar_db[valid_mask], 5)
p95 = np.percentile(polar_db[valid_mask], 95)

polar_norm = np.clip((polar_filled - p5) / (p95 - p5), 0, 1)
print(f"   Normalized using 5th-95th percentile: {p5:.1f} to {p95:.1f} dB")

# Step 2: Apply CLAHE in polar space
print("\n[3/7] Applying adaptive contrast enhancement...")

# Convert to uint8 for CLAHE
polar_uint8 = (polar_norm * 255).astype(np.uint8)

# Apply CLAHE (treat polar image as regular image)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
polar_clahe = clahe.apply(polar_uint8)
polar_clahe_norm = polar_clahe.astype(float) / 255.0

print(f"   CLAHE applied with 16x16 tiles")

# Step 3: Apply Frangi filter in polar space
print("\n[4/7] Applying Frangi ridge detection in polar coordinates...")

# In polar space, shellfish lines appear as diagonal streaks
# Vertical = radial artifacts (constant angle)
# Horizontal = ring artifacts (constant range)
# Diagonal = real features crossing angle and range

sigmas = [1, 2, 4, 6, 8]  # Multi-scale
frangi_polar = frangi(polar_clahe_norm, sigmas=sigmas, black_ridges=False)

print(f"   Frangi filter applied with scales: {sigmas}")
print(f"   Response range: {np.min(frangi_polar):.4f} to {np.max(frangi_polar):.4f}")

# Step 4: Filter artifacts
print("\n[5/7] Filtering radial and ring artifacts...")

def detect_artifact_orientation(binary_skeleton):
    """
    Detect if skeleton is primarily vertical (radial) or horizontal (ring).
    Returns: ('vertical', score) or ('horizontal', score) or ('diagonal', score)
    """
    # Label connected components
    labeled = label(binary_skeleton)
    regions = regionprops(labeled)

    orientations = []

    for region in regions:
        if region.area < 10:
            continue

        # Get orientation from region properties
        # Orientation is angle of major axis (-pi/2 to pi/2)
        orientation = region.orientation

        # Convert to 0-180 degrees
        angle_deg = np.abs(np.rad2deg(orientation))

        # Classify:
        # 0-30 or 150-180 = horizontal (ring artifact)
        # 60-120 = vertical (radial artifact)
        # 30-60 or 120-150 = diagonal (real feature)

        if angle_deg < 30 or angle_deg > 150:
            orientations.append(('horizontal', region.area))
        elif 60 <= angle_deg <= 120:
            orientations.append(('vertical', region.area))
        else:
            orientations.append(('diagonal', region.area))

    return orientations

# Test different confidence thresholds
confidence_levels = [0.05, 0.10, 0.15, 0.20]

all_detections = {}

for conf in confidence_levels:
    # Threshold
    binary = frangi_polar > conf
    skeleton = skeletonize(binary)

    # Classify orientations
    orientations = detect_artifact_orientation(skeleton)

    # Count by type
    vertical_area = sum(area for orient, area in orientations if orient == 'vertical')
    horizontal_area = sum(area for orient, area in orientations if orient == 'horizontal')
    diagonal_area = sum(area for orient, area in orientations if orient == 'diagonal')

    total_area = vertical_area + horizontal_area + diagonal_area

    if total_area > 0:
        print(f"   Conf {conf}: Vertical={100*vertical_area/total_area:.1f}%, Horizontal={100*horizontal_area/total_area:.1f}%, Diagonal={100*diagonal_area/total_area:.1f}%")

    # Filter to keep only diagonal (real features)
    filtered_skeleton = np.zeros_like(skeleton)
    labeled = label(skeleton)
    regions = regionprops(labeled)

    for region in regions:
        if region.area < 10:
            continue
        orientation = region.orientation
        angle_deg = np.abs(np.rad2deg(orientation))

        # Keep diagonal features (30-60 or 120-150 degrees)
        if (30 <= angle_deg <= 60) or (120 <= angle_deg <= 150):
            coords = region.coords
            filtered_skeleton[coords[:, 0], coords[:, 1]] = 1

    all_detections[conf] = {
        'binary': binary,
        'skeleton': skeleton,
        'filtered_skeleton': filtered_skeleton,
        'diagonal_pixels': np.sum(filtered_skeleton)
    }

    print(f"      Kept {np.sum(filtered_skeleton)} diagonal ridge pixels")

# Step 5: Convert polar detections to Cartesian for visualization
print("\n[6/7] Converting to Cartesian coordinates for visualization...")

def polar_to_cartesian(polar_image, r_min, r_max, output_size=1600):
    """Convert polar image to Cartesian circular image."""
    h_polar, w_polar = polar_image.shape

    # Create output image
    output = np.zeros((output_size, output_size))
    center = output_size // 2

    # For each pixel in output
    for i in range(output_size):
        for j in range(output_size):
            # Calculate polar coordinates
            x = j - center
            y = i - center
            r = np.sqrt(x*x + y*y)
            theta = np.arctan2(y, x)

            # Convert to polar indices
            r_mm = r * (r_max - r_min) / center + r_min
            if r_mm < r_min or r_mm > r_max:
                continue

            # Normalize radius to polar image range
            r_idx = int((r_mm - r_min) / (r_max - r_min) * (w_polar - 1))

            # Normalize angle to polar image range (0 to h_polar)
            theta_norm = (theta + np.pi) / (2 * np.pi)  # 0 to 1
            angle_idx = int(theta_norm * (h_polar - 1))

            # Sample from polar image
            if 0 <= angle_idx < h_polar and 0 <= r_idx < w_polar:
                output[i, j] = polar_image[angle_idx, r_idx]

    return output

# Convert enhanced polar image to Cartesian
cart_original = polar_to_cartesian(polar_norm, r_min, r_max)
cart_clahe = polar_to_cartesian(polar_clahe_norm, r_min, r_max)
cart_frangi = polar_to_cartesian(frangi_polar, r_min, r_max)

print(f"   Converted to {cart_original.shape[0]}x{cart_original.shape[1]} circular images")

# Step 6: Create visualizations
print("\n[7/7] Creating visualizations...")

# Figure 1: Processing pipeline comparison (POLAR view)
fig = plt.figure(figsize=(32, 18))
gs = GridSpec(3, 4, figure=fig, hspace=0.25, wspace=0.25)

# Row 1: Polar processing steps
ax = fig.add_subplot(gs[0, 0])
polar_display = polar_norm.copy()
ax.imshow(polar_display, aspect='auto', cmap='gray', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Angle (degrees)', fontweight='bold')
ax.set_title('1. Raw Polar Data\n(Normalized)', fontweight='bold', fontsize=11)

ax = fig.add_subplot(gs[0, 1])
ax.imshow(polar_clahe_norm, aspect='auto', cmap='gray', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Angle (degrees)', fontweight='bold')
ax.set_title('2. Polar CLAHE\n(Adaptive Contrast)', fontweight='bold', fontsize=11)

ax = fig.add_subplot(gs[0, 2])
ax.imshow(frangi_polar, aspect='auto', cmap='hot', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Angle (degrees)', fontweight='bold')
ax.set_title('3. Frangi Ridge Response\n(Diagonal = Features)', fontweight='bold', fontsize=11)

ax = fig.add_subplot(gs[0, 3])
# Show filtered skeleton at conf=0.10
overlay = np.stack([polar_clahe_norm]*3, axis=-1)
filtered = all_detections[0.10]['filtered_skeleton']
overlay[filtered > 0] = [1, 1, 0]  # Yellow
ax.imshow(overlay, aspect='auto', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (meters)', fontweight='bold')
ax.set_ylabel('Angle (degrees)', fontweight='bold')
ax.set_title('4. Detected Features\n(Yellow = Diagonal ridges)', fontweight='bold', fontsize=11)

# Row 2: Cartesian circular views
ax = fig.add_subplot(gs[1, 0])
ax.imshow(cart_original, cmap='gray')
ax.set_title('Cartesian: Original', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[1, 1])
ax.imshow(cart_clahe, cmap='gray')
ax.set_title('Cartesian: CLAHE', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[1, 2])
ax.imshow(cart_frangi, cmap='hot')
ax.set_title('Cartesian: Frangi Response', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[1, 3])
cart_filtered = polar_to_cartesian(all_detections[0.10]['filtered_skeleton'].astype(float), r_min, r_max)
overlay_cart = np.stack([cart_clahe]*3, axis=-1)
overlay_cart[cart_filtered > 0.5] = [1, 1, 0]
ax.imshow(overlay_cart)
ax.set_title('Cartesian: Detected Features', fontweight='bold', fontsize=11)
ax.axis('off')

# Row 3: Reference JPG comparison
ax = fig.add_subplot(gs[2, 0])
ax.imshow(img_jpg, cmap='gray')
ax.set_title('REFERENCE: Original JPG\n(Rendered from raw data)', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[2, 1])
# Overlay detected features on JPG
overlay_jpg = cv2.cvtColor(img_jpg, cv2.COLOR_GRAY2RGB)
# Resize cart_filtered to match JPG size
cart_filtered_resized = cv2.resize(cart_filtered.astype(np.uint8),
                                   (img_jpg.shape[1], img_jpg.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
overlay_jpg[cart_filtered_resized > 0] = [255, 255, 0]
ax.imshow(overlay_jpg)
ax.set_title('JPG + Polar Detections\n(Yellow = features from polar)', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[2, 2])
# Side by side: Cartesian from raw vs JPG
diff = cv2.absdiff(cart_clahe, img_jpg.astype(float)/255.0)
ax.imshow(diff, cmap='hot')
ax.set_title('Difference: Raw Processing - JPG\n(Hot = differences)', fontweight='bold', fontsize=11)
ax.axis('off')

ax = fig.add_subplot(gs[2, 3])
# Text comparison
ax.text(0.1, 0.9, 'RAW NPZ DATA:', fontsize=14, fontweight='bold', transform=ax.transAxes)
ax.text(0.1, 0.75, '• 104.5 dB dynamic range', fontsize=11, transform=ax.transAxes)
ax.text(0.1, 0.65, '• Native polar coordinates', fontsize=11, transform=ax.transAxes)
ax.text(0.1, 0.55, '• 1250 angles x 720 ranges', fontsize=11, transform=ax.transAxes)
ax.text(0.1, 0.45, '• 0.288° angular precision', fontsize=11, transform=ax.transAxes)
ax.text(0.1, 0.35, '• 5.5 cm range precision', fontsize=11, transform=ax.transAxes)

ax.text(0.1, 0.2, 'RENDERED JPG:', fontsize=14, fontweight='bold', transform=ax.transAxes)
ax.text(0.1, 0.05, '• ~48 dB equivalent range', fontsize=11, transform=ax.transAxes)
ax.text(0.1, -0.05, '• 8-bit compression', fontsize=11, transform=ax.transAxes)
ax.text(0.1, -0.15, '• Cartesian interpolation', fontsize=11, transform=ax.transAxes)
ax.axis('off')

fig.suptitle('Polar Ridge Detection Pipeline: Raw NPZ vs Rendered JPG',
             fontsize=16, fontweight='bold', y=0.99)
output_path = "polar_ridge_pipeline.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# Figure 2: Confidence level comparison
fig = plt.figure(figsize=(32, 24))
gs = GridSpec(3, 4, figure=fig, hspace=0.25, wspace=0.25)

for idx, conf in enumerate(confidence_levels):
    # Polar view
    row = 0
    col = idx

    ax = fig.add_subplot(gs[row, col])
    overlay = np.stack([polar_clahe_norm]*3, axis=-1)
    filtered = all_detections[conf]['filtered_skeleton']
    overlay[filtered > 0] = [0, 1, 1]  # Cyan
    ax.imshow(overlay, aspect='auto', extent=[r_min/1000, r_max/1000, 360, 0])
    ax.set_xlabel('Range (m)', fontweight='bold')
    ax.set_ylabel('Angle (deg)', fontweight='bold')
    ax.set_title(f'Polar: Conf={conf}\n{all_detections[conf]["diagonal_pixels"]} pixels',
                 fontweight='bold', fontsize=10)

    # Cartesian view
    row = 1

    ax = fig.add_subplot(gs[row, col])
    cart_filtered = polar_to_cartesian(filtered.astype(float), r_min, r_max)
    overlay_cart = np.stack([cart_clahe]*3, axis=-1)
    overlay_cart[cart_filtered > 0.5] = [0, 1, 1]
    ax.imshow(overlay_cart)
    ax.set_title(f'Cartesian: Conf={conf}', fontweight='bold', fontsize=10)
    ax.axis('off')

    # JPG reference overlay
    row = 2

    ax = fig.add_subplot(gs[row, col])
    overlay_jpg = cv2.cvtColor(img_jpg, cv2.COLOR_GRAY2RGB)
    cart_filtered_resized = cv2.resize(cart_filtered.astype(np.uint8),
                                       (img_jpg.shape[1], img_jpg.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
    overlay_jpg[cart_filtered_resized > 0] = [0, 255, 255]
    ax.imshow(overlay_jpg)
    ax.set_title(f'JPG Reference: Conf={conf}\n(Cyan = polar detections)', fontweight='bold', fontsize=10)
    ax.axis('off')

fig.suptitle('Polar Ridge Detection: Confidence Levels (Top=Polar, Mid=Cartesian, Bottom=JPG Reference)',
             fontsize=16, fontweight='bold', y=0.99)
output_path = "polar_ridge_confidence_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

# Figure 3: Artifact filtering demonstration
fig = plt.figure(figsize=(32, 18))
gs = GridSpec(3, 3, figure=fig, hspace=0.25, wspace=0.25)

conf = 0.10

# All ridges
ax = fig.add_subplot(gs[0, 0])
overlay = np.stack([polar_clahe_norm]*3, axis=-1)
skeleton = all_detections[conf]['skeleton']
overlay[skeleton > 0] = [1, 1, 0]
ax.imshow(overlay, aspect='auto', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (m)', fontweight='bold')
ax.set_ylabel('Angle (deg)', fontweight='bold')
ax.set_title('All Ridges (Yellow)\nVertical=Radial, Horizontal=Rings, Diagonal=Features',
             fontweight='bold', fontsize=10)

# Filtered (diagonal only)
ax = fig.add_subplot(gs[0, 1])
overlay = np.stack([polar_clahe_norm]*3, axis=-1)
filtered = all_detections[conf]['filtered_skeleton']
overlay[filtered > 0] = [0, 1, 1]
ax.imshow(overlay, aspect='auto', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (m)', fontweight='bold')
ax.set_ylabel('Angle (deg)', fontweight='bold')
ax.set_title('Filtered: Diagonal Only (Cyan)\nArtifacts removed',
             fontweight='bold', fontsize=10)

# Removed artifacts
ax = fig.add_subplot(gs[0, 2])
overlay = np.stack([polar_clahe_norm]*3, axis=-1)
artifacts = skeleton.astype(int) - filtered.astype(int)
artifacts = (artifacts > 0).astype(int)
overlay[artifacts > 0] = [1, 0, 0]
ax.imshow(overlay, aspect='auto', extent=[r_min/1000, r_max/1000, 360, 0])
ax.set_xlabel('Range (m)', fontweight='bold')
ax.set_ylabel('Angle (deg)', fontweight='bold')
ax.set_title('Removed Artifacts (Red)\nRadial + Ring patterns',
             fontweight='bold', fontsize=10)

# Cartesian views
ax = fig.add_subplot(gs[1, 0])
cart_all = polar_to_cartesian(skeleton.astype(float), r_min, r_max)
overlay_cart = np.stack([cart_clahe]*3, axis=-1)
overlay_cart[cart_all > 0.5] = [1, 1, 0]
ax.imshow(overlay_cart)
ax.set_title('Cartesian: All Ridges', fontweight='bold', fontsize=10)
ax.axis('off')

ax = fig.add_subplot(gs[1, 1])
cart_filtered = polar_to_cartesian(filtered.astype(float), r_min, r_max)
overlay_cart = np.stack([cart_clahe]*3, axis=-1)
overlay_cart[cart_filtered > 0.5] = [0, 1, 1]
ax.imshow(overlay_cart)
ax.set_title('Cartesian: Filtered Features', fontweight='bold', fontsize=10)
ax.axis('off')

ax = fig.add_subplot(gs[1, 2])
cart_artifacts = polar_to_cartesian(artifacts.astype(float), r_min, r_max)
overlay_cart = np.stack([cart_clahe]*3, axis=-1)
overlay_cart[cart_artifacts > 0.5] = [1, 0, 0]
ax.imshow(overlay_cart)
ax.set_title('Cartesian: Removed Artifacts', fontweight='bold', fontsize=10)
ax.axis('off')

# Row 3: JPG reference comparisons
ax = fig.add_subplot(gs[2, 0])
cart_all = polar_to_cartesian(skeleton.astype(float), r_min, r_max)
cart_all_resized = cv2.resize(cart_all.astype(np.uint8),
                              (img_jpg.shape[1], img_jpg.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
overlay_jpg = cv2.cvtColor(img_jpg, cv2.COLOR_GRAY2RGB)
overlay_jpg[cart_all_resized > 0] = [255, 255, 0]
ax.imshow(overlay_jpg)
ax.set_title('JPG: All Ridges (Yellow)', fontweight='bold', fontsize=10)
ax.axis('off')

ax = fig.add_subplot(gs[2, 1])
cart_filtered_resized = cv2.resize(cart_filtered.astype(np.uint8),
                                   (img_jpg.shape[1], img_jpg.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
overlay_jpg = cv2.cvtColor(img_jpg, cv2.COLOR_GRAY2RGB)
overlay_jpg[cart_filtered_resized > 0] = [0, 255, 255]
ax.imshow(overlay_jpg)
ax.set_title('JPG: Filtered Features (Cyan)', fontweight='bold', fontsize=10)
ax.axis('off')

ax = fig.add_subplot(gs[2, 2])
cart_artifacts_resized = cv2.resize(cart_artifacts.astype(np.uint8),
                                    (img_jpg.shape[1], img_jpg.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
overlay_jpg = cv2.cvtColor(img_jpg, cv2.COLOR_GRAY2RGB)
overlay_jpg[cart_artifacts_resized > 0] = [255, 0, 0]
ax.imshow(overlay_jpg)
ax.set_title('JPG: Removed Artifacts (Red)', fontweight='bold', fontsize=10)
ax.axis('off')

fig.suptitle(f'Artifact Filtering (Conf={conf}) - Top=Polar, Mid=Cartesian, Bottom=JPG Reference',
             fontsize=16, fontweight='bold', y=0.99)
output_path = "polar_ridge_artifact_filtering.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("\nGenerated 3 visualization files:")
print("  1. polar_ridge_pipeline.png - Processing pipeline (polar + Cartesian)")
print("  2. polar_ridge_confidence_comparison.png - 4 confidence levels")
print("  3. polar_ridge_artifact_filtering.png - Artifact filtering demonstration")
print("\nKEY INSIGHT:")
print("  Working in POLAR space makes artifacts easy to detect:")
print("    - Radial artifacts = VERTICAL lines (constant angle)")
print("    - Ring artifacts = HORIZONTAL lines (constant range)")
print("    - Real features = DIAGONAL lines (varying angle and range)")
print("\nThese images will auto-appear in your browser viewer!")
