import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.morphology import skeletonize
from sklearn.cluster import DBSCAN
from scipy.interpolate import splprep, splev, UnivariateSpline
from scipy.spatial.distance import cdist

# Load images
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("ARC DETECTION WITH CURVE FITTING")
print("="*80)

h, w = img_original.shape
center_y, center_x = h // 2, w // 2

# Create radial interpolation
print("\nCreating radial interpolation...")
y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

threshold_black = 15
radial_interp = img_original.copy()
max_radius = int(np.sqrt(center_x**2 + center_y**2))

for radius in range(0, max_radius, 1):
    radius_mask = (r >= radius - 0.5) & (r < radius + 0.5)
    if not np.any(radius_mask):
        continue
    angles = theta[radius_mask].flatten()
    values = img_original[radius_mask].flatten()
    dark_spots = values < threshold_black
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

img_radial_interp = radial_interp

def detect_and_fit_curves(image, image_name, percentile=98, cluster_eps=40, min_cluster_size=100):
    """
    Detect ridge fragments and fit smooth curves through clustered points.

    Steps:
    1. Detect bright ridges (fragments)
    2. Extract all pixel coordinates from fragments
    3. Cluster nearby pixels using DBSCAN
    4. Fit smooth curves through each cluster
    5. Filter radial curves
    """

    print(f"\n{'='*80}")
    print(f"Processing: {image_name}")
    print('='*80)

    # Step 1: Detect ridge fragments
    print("Step 1: Detecting ridge fragments...")
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)

    threshold_value = np.percentile(enhanced, percentile)
    print(f"  Threshold: {threshold_value:.1f} ({percentile}th percentile)")

    binary = (enhanced > threshold_value).astype(np.uint8) * 255

    # Morphological closing
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=3)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Skeletonize
    skeleton = skeletonize(binary > 0)
    skeleton_img = (skeleton * 255).astype(np.uint8)

    # Step 2: Extract all skeleton pixels
    print("Step 2: Extracting skeleton pixels...")
    skeleton_points = np.column_stack(np.where(skeleton > 0))
    # Convert to (x, y) format
    skeleton_points = skeleton_points[:, [1, 0]]  # swap to x, y
    print(f"  Total skeleton pixels: {len(skeleton_points)}")

    if len(skeleton_points) < 10:
        print("  Not enough skeleton points!")
        return [], [], enhanced, binary, skeleton_img

    # Step 3: Cluster skeleton points
    print(f"Step 3: Clustering pixels (eps={cluster_eps})...")
    clustering = DBSCAN(eps=cluster_eps, min_samples=min_cluster_size).fit(skeleton_points)
    labels = clustering.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    print(f"  Clusters found: {n_clusters}")
    print(f"  Noise points: {n_noise}")

    # Step 4: Fit curves to each cluster
    print("Step 4: Fitting curves to clusters...")
    fitted_curves = []

    for cluster_id in range(n_clusters):
        cluster_mask = labels == cluster_id
        cluster_points = skeleton_points[cluster_mask]

        if len(cluster_points) < 50:
            continue

        # Sort points by proximity to form a continuous path
        # Start from an arbitrary point and build path
        sorted_points = [cluster_points[0]]
        remaining = list(cluster_points[1:])

        while remaining and len(sorted_points) < len(cluster_points):
            current = sorted_points[-1]
            # Find nearest point
            distances = [np.linalg.norm(current - p) for p in remaining]
            nearest_idx = np.argmin(distances)

            # If nearest point is too far, the cluster is disconnected
            if distances[nearest_idx] > cluster_eps * 2:
                break

            sorted_points.append(remaining[nearest_idx])
            remaining.pop(nearest_idx)

        sorted_points = np.array(sorted_points)

        if len(sorted_points) < 50:
            continue

        # Fit spline curve
        try:
            # Parametric spline fitting
            tck, u = splprep([sorted_points[:, 0], sorted_points[:, 1]], s=50, k=3)

            # Evaluate spline at fine resolution
            u_fine = np.linspace(0, 1, 500)
            x_fitted, y_fitted = splev(u_fine, tck)

            curve_points = np.column_stack([x_fitted, y_fitted])

            # Calculate total arc length
            arc_length = np.sum(np.linalg.norm(np.diff(curve_points, axis=0), axis=1))

            fitted_curves.append({
                'points': curve_points,
                'arc_length': arc_length,
                'cluster_id': cluster_id,
                'n_points': len(sorted_points)
            })

        except Exception as e:
            print(f"  Failed to fit curve to cluster {cluster_id}: {e}")
            continue

    print(f"  Successfully fitted {len(fitted_curves)} curves")

    # Step 5: Filter curves
    print("Step 5: Filtering curves...")
    filtered_curves = []

    for curve in fitted_curves:
        points = curve['points']
        arc_length = curve['arc_length']

        # Filter by length
        if arc_length < 200:
            continue

        # Check if curve is radial
        # Sample points along the curve
        num_samples = min(30, len(points))
        sample_indices = np.linspace(0, len(points)-1, num_samples, dtype=int)
        sampled_points = points[sample_indices]

        # Calculate angles from center
        angles_from_center = np.arctan2(
            sampled_points[:, 1] - center_y,
            sampled_points[:, 0] - center_x
        )

        # Calculate curve directions
        directions = []
        for i in range(1, len(sampled_points)-1):
            p_prev = sampled_points[i-1]
            p_next = sampled_points[i+1]
            direction = np.arctan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
            directions.append(direction)

        if len(directions) > 0:
            directions = np.array(directions)
            radial_dirs = angles_from_center[1:-1]

            angle_diffs = np.abs(directions - radial_dirs)
            angle_diffs = np.minimum(angle_diffs, 2*np.pi - angle_diffs)
            angle_diffs_deg = np.degrees(angle_diffs)

            radial_alignment = np.sum(angle_diffs_deg < 30) / len(angle_diffs_deg)

            # If more than 60% aligned with radial direction, skip
            if radial_alignment > 0.6:
                continue

        filtered_curves.append(curve)

    print(f"  Accepted curves: {len(filtered_curves)}")

    # Sort by arc length
    filtered_curves.sort(key=lambda x: x['arc_length'], reverse=True)

    return filtered_curves, skeleton_points, enhanced, binary, skeleton_img

# Apply detection
print("\n" + "="*80)
print("DETECTING CURVES IN BOTH IMAGES")
print("="*80)

curves_orig, points_orig, enh_orig, binary_orig, skel_orig = detect_and_fit_curves(
    img_original, "Original Image", percentile=98, cluster_eps=40, min_cluster_size=100
)

curves_interp, points_interp, enh_interp, binary_interp, skel_interp = detect_and_fit_curves(
    img_radial_interp, "Radial Angular Interpolation", percentile=98, cluster_eps=40, min_cluster_size=100
)

# Create overlays
def create_overlay(image, curves, transparency=0.15):
    """Create overlay with fitted curves."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    dimmed = (img_rgb * (1 - transparency)).astype(np.uint8)
    overlay = dimmed.copy()

    colors = [
        (0, 255, 255),    # Cyan
        (255, 0, 255),    # Magenta
        (0, 255, 0),      # Green
        (255, 255, 0),    # Yellow
        (255, 128, 0),    # Orange
        (128, 0, 255),    # Purple
        (0, 255, 128),    # Spring green
        (255, 0, 128),    # Rose
    ]

    for idx, curve in enumerate(curves):
        points = curve['points'].astype(np.int32)
        color = colors[idx % len(colors)]

        # Draw curve
        for i in range(len(points) - 1):
            cv2.line(overlay, tuple(points[i]), tuple(points[i+1]), color, 4)

    return overlay

overlay_orig = create_overlay(img_original, curves_orig, 0.15)
overlay_interp = create_overlay(img_radial_interp, curves_interp, 0.15)

# Visualization
fig = plt.figure(figsize=(24, 16))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.25)

# Row 1: Original
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img_original, cmap='gray')
ax1.set_title('Original Image', fontsize=13, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(binary_orig, cmap='gray')
ax2.set_title('Bright Threshold (98%)', fontsize=13, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(skel_orig, cmap='gray')
ax3.set_title('Skeleton', fontsize=13, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(overlay_orig)
title = f'Fitted Curves: {len(curves_orig)}'
if len(curves_orig) > 0:
    lengths = [c['arc_length'] for c in curves_orig[:3]]
    title += f'\nTop lengths: {[int(l) for l in lengths]}'
ax4.set_title(title, fontsize=13, fontweight='bold')
ax4.axis('off')

# Row 2: Interpolated
ax5 = fig.add_subplot(gs[1, 0])
ax5.imshow(img_radial_interp, cmap='gray')
ax5.set_title('Radial Interpolation', fontsize=13, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(binary_interp, cmap='gray')
ax6.set_title('Bright Threshold (98%)', fontsize=13, fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[1, 2])
ax7.imshow(skel_interp, cmap='gray')
ax7.set_title('Skeleton', fontsize=13, fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[1, 3])
ax8.imshow(overlay_interp)
title = f'Fitted Curves: {len(curves_interp)}'
if len(curves_interp) > 0:
    lengths = [c['arc_length'] for c in curves_interp[:3]]
    title += f'\nTop lengths: {[int(l) for l in lengths]}'
ax8.set_title(title, fontsize=13, fontweight='bold')
ax8.axis('off')

# Row 3: Detailed info
ax9 = fig.add_subplot(gs[2, :2])
if len(curves_orig) > 0:
    curve_lengths_orig = [c['arc_length'] for c in curves_orig]
    ax9.bar(range(len(curve_lengths_orig)), curve_lengths_orig, color='#1f77b4', alpha=0.7)
    ax9.set_xlabel('Curve Index (sorted by length)', fontsize=11, fontweight='bold')
    ax9.set_ylabel('Arc Length (pixels)', fontsize=11, fontweight='bold')
    ax9.set_title('Original - Curve Lengths', fontsize=13, fontweight='bold')
    ax9.grid(axis='y', alpha=0.3)
else:
    ax9.text(0.5, 0.5, 'No curves detected', ha='center', va='center', fontsize=14)
    ax9.axis('off')

ax10 = fig.add_subplot(gs[2, 2:])
if len(curves_interp) > 0:
    curve_lengths_interp = [c['arc_length'] for c in curves_interp]
    ax10.bar(range(len(curve_lengths_interp)), curve_lengths_interp, color='#ff7f0e', alpha=0.7)
    ax10.set_xlabel('Curve Index (sorted by length)', fontsize=11, fontweight='bold')
    ax10.set_ylabel('Arc Length (pixels)', fontsize=11, fontweight='bold')
    ax10.set_title('Interpolated - Curve Lengths', fontsize=13, fontweight='bold')
    ax10.grid(axis='y', alpha=0.3)
else:
    ax10.text(0.5, 0.5, 'No curves detected', ha='center', va='center', fontsize=14)
    ax10.axis('off')

fig.suptitle('Arc Detection with Curve Fitting\n(Bright ridge fragments → Clustering → Smooth curve fitting)',
             fontsize=18, fontweight='bold')

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\curve_fitting_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n\nSaved to: {output_path}")

# Save overlays
cv2.imwrite(output_path.replace('.png', '_original_overlay.png'),
            cv2.cvtColor(overlay_orig, cv2.COLOR_RGB2BGR))
cv2.imwrite(output_path.replace('.png', '_interpolated_overlay.png'),
            cv2.cvtColor(overlay_interp, cv2.COLOR_RGB2BGR))

print(f"Saved overlays")

plt.close()

print("\n" + "="*80)
print("FINAL RESULTS")
print("="*80)
print(f"\nOriginal Image:")
print(f"  Curves detected: {len(curves_orig)}")
if len(curves_orig) > 0:
    for i, curve in enumerate(curves_orig[:5]):
        print(f"    Curve {i+1}: {curve['arc_length']:.0f} pixels, {curve['n_points']} source points")

print(f"\nRadial Angular Interpolation:")
print(f"  Curves detected: {len(curves_interp)}")
if len(curves_interp) > 0:
    for i, curve in enumerate(curves_interp[:5]):
        print(f"    Curve {i+1}: {curve['arc_length']:.0f} pixels, {curve['n_points']} source points")
