import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
from skimage.filters import frangi
from sklearn.cluster import DBSCAN
import cv2

print("="*80)
print("MUSSEL FARM ROPE DETECTION")
print("="*80)

# Load SCAN02 (10-20m) - closer range, better for detecting ropes
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113_raw.npz"
png_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan02_range_10000-20000mm\scan02_snapshot00_20251007_152113.jpg"

print("\nLoading data...")
data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min = float(data_02['r_min'])
r_max = float(data_02['r_max'])

print(f"Polar data shape: {polar_02_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Load reference image
img_ref = cv2.imread(png_scan02)
img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)

# Gap fill the polar data
def radial_gap_fill(polar_data):
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape

    for angle_idx in range(num_angles):
        row = polar_data[angle_idx, :]
        valid_mask = ~np.isnan(row)
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) < 2:
            if len(valid_indices) == 1:
                filled[angle_idx, :] = row[valid_indices[0]]
            else:
                filled[angle_idx, :] = 0
            continue

        valid_values = row[valid_indices]
        interp_func = interp1d(valid_indices, valid_values,
                              kind='linear', fill_value='extrapolate')
        all_indices = np.arange(num_ranges)
        filled[angle_idx, :] = interp_func(all_indices)

    return filled

print("\nFilling gaps...")
polar_filled = radial_gap_fill(polar_02_raw)

# Step 1: Multi-scale Hessian Filter (Frangi) for ridge detection
print("\nStep 1: Applying multi-scale Frangi filter for ridge detection...")

# Normalize data to 0-1 range
polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

# Apply Frangi filter at multiple scales (sigmas represent rope widths in pixels)
sigmas = [1, 2, 3, 4, 5, 6, 8, 10]
print(f"  Scales (sigmas): {sigmas}")

frangi_response = frangi(polar_normalized, sigmas=sigmas, black_ridges=False)

print(f"  Frangi response range: {np.min(frangi_response):.4f} to {np.max(frangi_response):.4f}")

# Step 2: Extract ridge candidates (high Frangi response)
print("\nStep 2: Extracting ridge candidates...")

# Use adaptive threshold based on percentile
threshold = np.percentile(frangi_response, 97)  # Top 3% of responses (more sensitive)
print(f"  Threshold (97th percentile): {threshold:.4f}")

ridge_mask = frangi_response > threshold
ridge_points = np.column_stack(np.where(ridge_mask))

print(f"  Detected {len(ridge_points)} ridge pixels")

# Step 3: Cluster ridge points into potential rope segments
print("\nStep 3: Clustering ridge points...")

if len(ridge_points) > 0:
    # DBSCAN clustering to group connected ridge pixels
    # Increase eps for polar coordinates where angles wrap around
    clustering = DBSCAN(eps=8, min_samples=15).fit(ridge_points)
    labels = clustering.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    print(f"  Found {n_clusters} clusters")
    print(f"  Noise points: {n_noise}")

    # Show cluster sizes
    for cluster_id in range(n_clusters):
        cluster_size = np.sum(labels == cluster_id)
        print(f"  Cluster {cluster_id}: {cluster_size} points")

    # Step 4: RANSAC with Catenary Curve Fitting
    print("\nStep 4: Fitting catenary curves to clusters using RANSAC...")

    def catenary(x, a, h, v):
        """
        Catenary curve: y = a * cosh((x - h) / a) + v
        a: determines sag/tension
        h, v: horizontal and vertical offsets
        """
        return a * np.cosh((x - h) / a) + v

    def fit_catenary_ransac(points, max_iterations=1000, inlier_threshold=5):
        """
        RANSAC fitting of catenary curve to a set of points
        """
        if len(points) < 3:
            return None

        best_inliers = []
        best_params = None

        for _ in range(max_iterations):
            # Randomly sample 3 points
            sample_indices = np.random.choice(len(points), 3, replace=False)
            sample_points = points[sample_indices]

            # Try to fit catenary through these 3 points
            # For simplicity, use curve_fit or least squares
            try:
                from scipy.optimize import curve_fit

                x_sample = sample_points[:, 1]  # range (column)
                y_sample = sample_points[:, 0]  # angle (row)

                # Initial guess for parameters
                a_init = 50
                h_init = np.mean(x_sample)
                v_init = np.mean(y_sample) - a_init

                # Fit catenary
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     maxfev=5000)

                # Count inliers (points close to the fitted curve)
                x_all = points[:, 1]
                y_all = points[:, 0]
                y_predicted = catenary(x_all, *params)

                distances = np.abs(y_all - y_predicted)
                inliers = np.where(distances < inlier_threshold)[0]

                # Update best model if this one is better
                if len(inliers) > len(best_inliers):
                    best_inliers = inliers
                    best_params = params

            except:
                continue

        return best_params, best_inliers if best_params is not None else (None, [])

    # Fit catenary to each cluster
    detected_ropes = []

    for cluster_id in range(n_clusters):
        cluster_mask = labels == cluster_id
        cluster_points = ridge_points[cluster_mask]

        if len(cluster_points) < 30:  # Skip very small clusters
            print(f"  Cluster {cluster_id}: {len(cluster_points)} points - too small, skipping")
            continue

        print(f"\n  Fitting Cluster {cluster_id}: {len(cluster_points)} points")

        # Apply RANSAC
        params, inliers = fit_catenary_ransac(cluster_points, max_iterations=1000, inlier_threshold=15)

        if params is not None and len(inliers) > 20:
            a, h, v = params
            print(f"    Catenary params: a={a:.2f}, h={h:.2f}, v={v:.2f}")
            print(f"    Inliers: {len(inliers)} ({100*len(inliers)/len(cluster_points):.1f}%)")

            # Store detected rope
            detected_ropes.append({
                'cluster_id': cluster_id,
                'params': params,
                'inliers': cluster_points[inliers],
                'n_points': len(inliers)
            })

    print(f"\n  Detected {len(detected_ropes)} mussel farm ropes")

    # Step 5: Visualization
    print("\nCreating visualization...")

    fig = plt.figure(figsize=(36, 24))
    gs = GridSpec(2, 3, figure=fig, wspace=0.3, hspace=0.3)

    # Plot 1: Original polar data
    ax = fig.add_subplot(gs[0, 0])
    vmin = np.percentile(polar_filled, 2)
    vmax = np.percentile(polar_filled, 98)
    im = ax.imshow(polar_filled, aspect='auto', cmap='hot',
                   extent=[0, 360, r_max/1000, r_min/1000],
                   vmin=vmin, vmax=vmax)
    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title('Original Polar Data (Gap-Filled)', fontweight='bold', fontsize=16)
    plt.colorbar(im, ax=ax, label='Intensity (dB)')

    # Plot 2: Frangi ridge response
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(frangi_response, aspect='auto', cmap='viridis',
                   extent=[0, 360, r_max/1000, r_min/1000])
    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title('Frangi Ridge Response\n(Vesselness filter)', fontweight='bold', fontsize=16)
    plt.colorbar(im, ax=ax, label='Ridge Probability')

    # Plot 3: Detected ridges with clusters
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(polar_filled, aspect='auto', cmap='gray',
              extent=[0, 360, r_max/1000, r_min/1000],
              vmin=vmin, vmax=vmax, alpha=0.5)

    # Color each cluster differently
    colors = plt.cm.rainbow(np.linspace(0, 1, n_clusters))
    for cluster_id in range(n_clusters):
        cluster_mask = labels == cluster_id
        cluster_pts = ridge_points[cluster_mask]
        if len(cluster_pts) > 0:
            # Convert indices to coordinates
            angles = cluster_pts[:, 0] * 360 / polar_filled.shape[0]
            ranges = r_min/1000 + cluster_pts[:, 1] * (r_max - r_min) / 1000 / polar_filled.shape[1]
            ax.scatter(angles, ranges, c=[colors[cluster_id]], s=2, alpha=0.5)

    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title(f'Clustered Ridge Points\n{n_clusters} clusters detected', fontweight='bold', fontsize=16)

    # Plot 4: Fitted catenary curves
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(polar_filled, aspect='auto', cmap='hot',
              extent=[0, 360, r_max/1000, r_min/1000],
              vmin=vmin, vmax=vmax)

    for rope in detected_ropes:
        params = rope['params']
        a, h, v = params

        # Generate smooth curve
        x_range = np.linspace(0, polar_filled.shape[1]-1, 500)
        y_fitted = catenary(x_range, a, h, v)

        # Convert to coordinates
        angles_fitted = y_fitted * 360 / polar_filled.shape[0]
        ranges_fitted = r_min/1000 + x_range * (r_max - r_min) / 1000 / polar_filled.shape[1]

        # Filter to valid range
        valid = (y_fitted >= 0) & (y_fitted < polar_filled.shape[0])
        ax.plot(angles_fitted[valid], ranges_fitted[valid], 'c-', linewidth=3, alpha=0.8)

        # Plot inliers
        inlier_pts = rope['inliers']
        angles_inliers = inlier_pts[:, 0] * 360 / polar_filled.shape[0]
        ranges_inliers = r_min/1000 + inlier_pts[:, 1] * (r_max - r_min) / 1000 / polar_filled.shape[1]
        ax.scatter(angles_inliers, ranges_inliers, c='lime', s=5, alpha=0.7)

    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title(f'Fitted Catenary Curves\n{len(detected_ropes)} mussel farm ropes detected',
                 fontweight='bold', fontsize=16)

    # Plot 5: Detection summary table
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')

    table_data = [
        ['Rope ID', 'Sag (a)', 'H-offset', 'V-offset', 'Inliers'],
        ['', '', '', '', '']
    ]

    for i, rope in enumerate(detected_ropes):
        a, h, v = rope['params']
        table_data.append([
            f'Rope {i+1}',
            f'{a:.1f}',
            f'{h:.1f} px',
            f'{v:.1f} px',
            f'{rope["n_points"]}'
        ])

    if len(detected_ropes) == 0:
        table_data.append(['No ropes', 'detected', '', '', ''])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)

    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    ax.set_title('Detection Summary', fontweight='bold', fontsize=16, pad=20)

    # Plot 6: Reference radial image
    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(img_ref)
    ax.axis('off')
    ax.set_title('Radial Reference Image\n(Original sonar output)', fontweight='bold', fontsize=16)

    fig.suptitle('Mussel Farm Rope Detection\nFrangi Filter + RANSAC Catenary Fitting',
                 fontsize=24, fontweight='bold', y=0.995)

    output_path = "mussel_rope_detection.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {output_path}")
    plt.close()

    # Export detection results as JSON
    print("\nExporting detection results...")

    results = {
        'scan_id': 'scan02_snapshot00_20251007_152113',
        'range_min_m': r_min / 1000,
        'range_max_m': r_max / 1000,
        'num_ropes_detected': len(detected_ropes),
        'ropes': []
    }

    for i, rope in enumerate(detected_ropes):
        a, h, v = rope['params']

        # Generate rope coordinates
        x_range = np.linspace(0, polar_filled.shape[1]-1, 100)
        y_fitted = catenary(x_range, a, h, v)

        # Convert to polar coordinates
        angles_deg = y_fitted * 360 / polar_filled.shape[0]
        ranges_m = r_min/1000 + x_range * (r_max - r_min) / 1000 / polar_filled.shape[1]

        # Filter to valid
        valid = (y_fitted >= 0) & (y_fitted < polar_filled.shape[0])

        rope_data = {
            'rope_id': i + 1,
            'catenary_params': {
                'sag_a': float(a),
                'horizontal_offset_h': float(h),
                'vertical_offset_v': float(v)
            },
            'num_inliers': int(rope['n_points']),
            'coordinates': [
                {'angle_deg': float(ang), 'range_m': float(rng)}
                for ang, rng in zip(angles_deg[valid], ranges_m[valid])
            ]
        }

        results['ropes'].append(rope_data)

    import json
    json_path = "mussel_rope_detection.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Saved: {json_path}")

else:
    print("  No ridge points detected - try adjusting threshold")

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
