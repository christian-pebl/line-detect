import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.distance import cdist

# Load the original image
img_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\scan02_40-80m.jpg"
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print("="*80)
print("ARC DETECTION VIA SEGMENT LINKING")
print("="*80)

h, w = img_original.shape
center_y, center_x = h // 2, w // 2

print(f"Image size: {w}x{h}")

# ===== CREATE RADIAL INTERPOLATION =====
print("\nCreating radial angular interpolation...")

y, x = np.ogrid[:h, :w]
x_coord = x - center_x
y_coord = y - center_y
r = np.sqrt(x_coord*x_coord + y_coord*y_coord)
theta = np.arctan2(y_coord, x_coord)

threshold = 15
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

img_radial_interp = radial_interp

# ===== SEGMENT LINKING ALGORITHM =====
def detect_arcs_via_linking(image, image_name, min_total_length=300):
    """
    Detect arcs by:
    1. Find line segments using Probabilistic Hough
    2. Link segments that form smooth curves
    3. Filter radial artifacts
    4. Keep only long connected arcs
    """

    print(f"\n{'='*80}")
    print(f"Processing: {image_name}")
    print('='*80)

    # Preprocessing
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)
    smoothed = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Ridge enhancement
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(smoothed, cv2.MORPH_TOPHAT, kernel_tophat)
    ridge_enhanced = cv2.add(smoothed, tophat)

    # Edge detection
    edges = cv2.Canny(ridge_enhanced, 20, 80)

    # AGGRESSIVE morphological closing to bridge gaps
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close, iterations=3)

    print(f"Detecting line segments with Hough Transform...")

    # Probabilistic Hough Line Transform
    lines = cv2.HoughLinesP(
        edges_closed,
        rho=1,
        theta=np.pi/180,
        threshold=30,        # Lower threshold to catch more segments
        minLineLength=40,    # Shorter minimum (we'll link them)
        maxLineGap=20        # Allow larger gaps for linking
    )

    if lines is None:
        print("No line segments detected!")
        return [], {}, edges, edges_closed, ridge_enhanced, []

    print(f"Detected {len(lines)} line segments")

    # Convert to list of segments
    segments = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        segments.append({
            'x1': x1, 'y1': y1,
            'x2': x2, 'y2': y2,
            'length': np.sqrt((x2-x1)**2 + (y2-y1)**2),
            'angle': np.arctan2(y2-y1, x2-x1),
            'mid_x': (x1+x2)/2,
            'mid_y': (y1+y2)/2
        })

    print(f"Filtering radial artifacts...")

    # Filter out radial segments
    filtered_segments = []
    for seg in segments:
        # Check if segment is radial (pointing toward/away from center)
        mid_x, mid_y = seg['mid_x'], seg['mid_y']
        radial_angle = np.arctan2(mid_y - center_y, mid_x - center_x)
        seg_angle = seg['angle']

        # Angular difference
        angle_diff = abs(seg_angle - radial_angle)
        angle_diff = min(angle_diff, 2*np.pi - angle_diff)
        angle_diff_deg = np.degrees(angle_diff)

        # If aligned with radial direction (within 25 degrees), skip
        if angle_diff_deg < 25 or angle_diff_deg > 155:
            continue

        # Check brightness
        mask = np.zeros_like(image)
        cv2.line(mask, (seg['x1'], seg['y1']), (seg['x2'], seg['y2']), 255, 3)
        pixels = image[mask > 0]
        if len(pixels) > 0 and np.mean(pixels) > 45:
            filtered_segments.append(seg)

    print(f"Segments after radial filtering: {len(filtered_segments)}")

    if len(filtered_segments) == 0:
        return [], {}, edges, edges_closed, ridge_enhanced, []

    # Link nearby segments into curves
    print(f"Linking segments into continuous arcs...")

    # Create adjacency based on proximity and angle alignment
    MAX_ENDPOINT_DIST = 50  # Maximum distance between endpoints to consider linking
    MAX_ANGLE_DIFF = 40     # Maximum angle difference (degrees) to link

    # Build graph of connected segments
    n_segs = len(filtered_segments)
    adjacency = [[] for _ in range(n_segs)]

    for i in range(n_segs):
        seg_i = filtered_segments[i]
        endpoints_i = [
            (seg_i['x1'], seg_i['y1']),
            (seg_i['x2'], seg_i['y2'])
        ]

        for j in range(i+1, n_segs):
            seg_j = filtered_segments[j]
            endpoints_j = [
                (seg_j['x1'], seg_j['y1']),
                (seg_j['x2'], seg_j['y2'])
            ]

            # Check all endpoint pairs
            min_dist = float('inf')
            for ep_i in endpoints_i:
                for ep_j in endpoints_j:
                    dist = np.sqrt((ep_i[0]-ep_j[0])**2 + (ep_i[1]-ep_j[1])**2)
                    min_dist = min(min_dist, dist)

            if min_dist < MAX_ENDPOINT_DIST:
                # Check angle compatibility
                angle_diff = abs(seg_i['angle'] - seg_j['angle'])
                angle_diff = min(angle_diff, 2*np.pi - angle_diff)
                angle_diff_deg = np.degrees(angle_diff)

                if angle_diff_deg < MAX_ANGLE_DIFF:
                    adjacency[i].append(j)
                    adjacency[j].append(i)

    # Find connected components (chains of segments) - iterative to avoid recursion limit
    visited = [False] * n_segs
    chains = []

    for i in range(n_segs):
        if not visited[i]:
            chain = []
            stack = [i]

            while stack:
                node = stack.pop()
                if visited[node]:
                    continue

                visited[node] = True
                chain.append(node)

                for neighbor in adjacency[node]:
                    if not visited[neighbor]:
                        stack.append(neighbor)

            chains.append(chain)

    print(f"Found {len(chains)} connected chains")

    # Filter chains by total length
    long_arcs = []
    for chain in chains:
        total_length = sum(filtered_segments[idx]['length'] for idx in chain)
        if total_length >= min_total_length:
            long_arcs.append(chain)

    print(f"Chains with total length >= {min_total_length}px: {len(long_arcs)}")

    # Create visualization segments
    arc_segments = []
    for chain in long_arcs:
        chain_segs = []
        for idx in chain:
            seg = filtered_segments[idx]
            chain_segs.append(seg)
        arc_segments.append(chain_segs)

    stats = {
        'total_segments': len(lines) if lines is not None else 0,
        'after_radial_filter': len(filtered_segments),
        'chains_found': len(chains),
        'long_arcs': len(long_arcs)
    }

    return arc_segments, stats, edges, edges_closed, ridge_enhanced, filtered_segments

# Apply detection
print(f"\n{'='*80}")
print("DETECTING ARCS IN BOTH IMAGES")
print('='*80)

arcs_orig, stats_orig, edges_orig, closed_orig, enh_orig, segs_orig = detect_arcs_via_linking(
    img_original, "Original Image", min_total_length=300
)

arcs_interp, stats_interp, edges_interp, closed_interp, enh_interp, segs_interp = detect_arcs_via_linking(
    img_radial_interp, "Radial Angular Interpolation", min_total_length=300
)

# Create overlays
def create_overlay(image, arc_segments, all_segments, transparency=0.15):
    """Create overlay showing detected arcs."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    dimmed = (img_rgb * (1 - transparency)).astype(np.uint8)
    overlay = dimmed.copy()

    # Draw all filtered segments in gray (for reference)
    for seg in all_segments:
        cv2.line(overlay, (seg['x1'], seg['y1']), (seg['x2'], seg['y2']),
                (100, 100, 100), 1)

    # Draw detected arcs in bright colors
    colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0), (255, 128, 0)]

    for arc_idx, arc in enumerate(arc_segments):
        color = colors[arc_idx % len(colors)]
        for seg in arc:
            cv2.line(overlay, (seg['x1'], seg['y1']), (seg['x2'], seg['y2']),
                    color, 4)

    return overlay

overlay_orig = create_overlay(img_original, arcs_orig, segs_orig, 0.15)
overlay_interp = create_overlay(img_radial_interp, arcs_interp, segs_interp, 0.15)

# Visualization
fig = plt.figure(figsize=(24, 12))
gs = GridSpec(2, 4, figure=fig, hspace=0.25, wspace=0.25)

# Row 1: Original
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img_original, cmap='gray')
ax1.set_title('Original', fontsize=13, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(enh_orig, cmap='gray')
ax2.set_title('Enhanced', fontsize=13, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(closed_orig, cmap='gray')
ax3.set_title('Closed Edges', fontsize=13, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
ax4.imshow(overlay_orig)
ax4.set_title(f'Detected Arcs: {len(arcs_orig)}', fontsize=13, fontweight='bold')
ax4.axis('off')

# Row 2: Interpolated
ax5 = fig.add_subplot(gs[1, 0])
ax5.imshow(img_radial_interp, cmap='gray')
ax5.set_title('Radial Interp', fontsize=13, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(enh_interp, cmap='gray')
ax6.set_title('Enhanced', fontsize=13, fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[1, 2])
ax7.imshow(closed_interp, cmap='gray')
ax7.set_title('Closed Edges', fontsize=13, fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[1, 3])
ax8.imshow(overlay_interp)
ax8.set_title(f'Detected Arcs: {len(arcs_interp)}', fontsize=13, fontweight='bold')
ax8.axis('off')

fig.suptitle('Arc Detection via Segment Linking', fontsize=16, fontweight='bold')

output_path = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\arc_segment_linking_output.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved to: {output_path}")

# Save overlays
cv2.imwrite(output_path.replace('.png', '_original_overlay.png'),
            cv2.cvtColor(overlay_orig, cv2.COLOR_RGB2BGR))
cv2.imwrite(output_path.replace('.png', '_interpolated_overlay.png'),
            cv2.cvtColor(overlay_interp, cv2.COLOR_RGB2BGR))

plt.close()

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"Original: {len(arcs_orig)} arcs detected")
print(f"Interpolated: {len(arcs_interp)} arcs detected")
