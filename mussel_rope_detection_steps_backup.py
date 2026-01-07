import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
from skimage.filters import frangi
from skimage.morphology import label, remove_small_objects
from skimage.measure import regionprops
from sklearn.cluster import DBSCAN
import cv2

print("="*80)
print("MUSSEL FARM ROPE DETECTION - STEP BY STEP")
print("="*80)

# Load SCAN04 (40-80m)
npz_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515_raw.npz"
png_scan02 = r"G:\.shortcut-targets-by-id\1QkmI63Nho2bLYjVC4vWXRdDRruEV5-Zl\Ocean\05 - R&D - PEBL\13 - FLOW ML\Q3 Update\Acoustic scanning images\Scan data Q2 2\scan04_range_40000-80000mm\scan04_snapshot00_20251007_152515.jpg"

print("\nLoading data...")
data_02 = np.load(npz_scan02)
polar_02_raw = data_02['polar_db']
r_min = float(data_02['r_min'])
r_max = float(data_02['r_max'])

img_ref = cv2.imread(png_scan02)
img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)

print(f"Polar data shape: {polar_02_raw.shape}")
print(f"Range: {r_min/1000:.1f}m to {r_max/1000:.1f}m")

# Common color scale
vmin = np.percentile(polar_02_raw[~np.isnan(polar_02_raw)], 2)
vmax = np.percentile(polar_02_raw[~np.isnan(polar_02_raw)], 98)

# =============================================================================
# STEP 1: Original Raw Polar Data
# =============================================================================
print("\nSTEP 1: Visualizing original raw polar data...")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

polar_masked = np.ma.masked_invalid(polar_02_raw)
im = ax.imshow(polar_masked, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 1: Original Raw Polar Data\nNaN values shown as black',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Shape: {polar_02_raw.shape[0]} angles × {polar_02_raw.shape[1]} ranges\n'
textstr += f'Valid data: {100*np.sum(~np.isnan(polar_02_raw))/polar_02_raw.size:.1f}%\n'
textstr += f'NaN samples: {np.sum(np.isnan(polar_02_raw))}\n'
textstr += f'Range: {vmin:.1f} to {vmax:.1f} dB'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

plt.savefig('step1_raw_polar_data.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step1_raw_polar_data.png")
plt.close()

# =============================================================================
# STEP 1.5: Detect Blind Spot and Rotate Data
# =============================================================================
print("\nSTEP 1.5: Detecting blind spot and rotating data to reunite split features...")

def find_blind_spot_center(polar_data):
    """
    Find the center of the blind spot by looking for:
    1. Regions with high NaN density (missing data)
    2. Regions with very high intensity AND low variance (bright uniform artifact)
    3. Regions with very low variance (sensor artifact/blind spot)
    Returns the angle index at the center of the blind spot.
    """
    num_angles = polar_data.shape[0]

    # Method 1: Check for NaN density
    nan_percent = np.zeros(num_angles)
    for i in range(num_angles):
        nan_percent[i] = np.sum(np.isnan(polar_data[i, :])) / polar_data.shape[1]

    # Method 2: Calculate mean intensity and variance for each angle
    mean_intensity = np.zeros(num_angles)
    variance = np.zeros(num_angles)
    for i in range(num_angles):
        row = polar_data[i, :]
        valid_row = row[~np.isnan(row)]
        if len(valid_row) > 0:
            mean_intensity[i] = np.mean(valid_row)
            variance[i] = np.var(valid_row)
        else:
            mean_intensity[i] = 0
            variance[i] = 0

    # Try NaN-based detection first
    nan_threshold = 0.5
    high_nan_mask = nan_percent > nan_threshold

    sequences = []
    in_sequence = False
    seq_start = 0

    for i in range(num_angles):
        if high_nan_mask[i]:
            if not in_sequence:
                seq_start = i
                in_sequence = True
        else:
            if in_sequence:
                sequences.append((seq_start, i - seq_start))
                in_sequence = False

    if in_sequence:
        sequences.append((seq_start, num_angles - seq_start))

    # If NaN-based detection found something significant
    if sequences and max(sequences, key=lambda x: x[1])[1] > num_angles * 0.05:
        max_seq = max(sequences, key=lambda x: x[1])
        blind_start, blind_length = max_seq
        blind_center = blind_start + blind_length // 2

        blind_deg = (blind_start / num_angles) * 360
        blind_width = (blind_length / num_angles) * 360
        blind_center_deg = (blind_center / num_angles) * 360

        print(f"  Blind spot detected via NaN density at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
        print(f"  Blind spot center: {blind_center_deg:.1f}°")

        return blind_center, blind_start, blind_length

    # Method 3: Look for bright uniform regions (high intensity + low variance)
    # This catches the white vertical band in the sonar data
    valid_mean = mean_intensity[mean_intensity > 0]
    valid_var = variance[variance > 0]

    if len(valid_mean) > 0 and len(valid_var) > 0:
        # Identify regions that are both bright and uniform
        mean_threshold_high = np.percentile(valid_mean, 90)  # Top 10% brightness
        var_threshold_low = np.percentile(valid_var, 20)     # Bottom 20% variance

        bright_uniform_mask = (mean_intensity > mean_threshold_high) & (variance < var_threshold_low)

        sequences = []
        in_sequence = False
        seq_start = 0

        for i in range(num_angles):
            if bright_uniform_mask[i]:
                if not in_sequence:
                    seq_start = i
                    in_sequence = True
            else:
                if in_sequence:
                    sequences.append((seq_start, i - seq_start))
                    in_sequence = False

        if in_sequence:
            sequences.append((seq_start, num_angles - seq_start))

        if sequences and max(sequences, key=lambda x: x[1])[1] > num_angles * 0.05:
            max_seq = max(sequences, key=lambda x: x[1])
            blind_start, blind_length = max_seq
            blind_center = blind_start + blind_length // 2

            blind_deg = (blind_start / num_angles) * 360
            blind_width = (blind_length / num_angles) * 360
            blind_center_deg = (blind_center / num_angles) * 360

            print(f"  Blind spot detected via bright uniform region at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
            print(f"  Blind spot center: {blind_center_deg:.1f}°")

            return blind_center, blind_start, blind_length

    # Method 4: Fall back to pure variance-based detection
    if len(valid_var) > 0:
        var_threshold = np.percentile(valid_var, 10)  # Bottom 10%
        low_var_mask = (variance < var_threshold) & (variance > 0)

        sequences = []
        in_sequence = False
        seq_start = 0

        for i in range(num_angles):
            if low_var_mask[i]:
                if not in_sequence:
                    seq_start = i
                    in_sequence = True
            else:
                if in_sequence:
                    sequences.append((seq_start, i - seq_start))
                    in_sequence = False

        if in_sequence:
            sequences.append((seq_start, num_angles - seq_start))

        if sequences and max(sequences, key=lambda x: x[1])[1] > num_angles * 0.05:
            max_seq = max(sequences, key=lambda x: x[1])
            blind_start, blind_length = max_seq
            blind_center = blind_start + blind_length // 2

            blind_deg = (blind_start / num_angles) * 360
            blind_width = (blind_length / num_angles) * 360
            blind_center_deg = (blind_center / num_angles) * 360

            print(f"  Blind spot detected via variance analysis at {blind_deg:.1f}° (width: {blind_width:.1f}°)")
            print(f"  Blind spot center: {blind_center_deg:.1f}°")

            return blind_center, blind_start, blind_length

    print("  No significant blind spot detected - data appears continuous")
    print("  Using 0° as reference (no rotation needed)")
    return 0, 0, 0

# Find blind spot center
blind_center_idx, blind_start_idx, blind_width_idx = find_blind_spot_center(polar_02_raw)

# Calculate rotation: we want the end of the blind spot to be at index 0
# This means features that were split at 360/0 will now be continuous
rotation_idx = (blind_start_idx + blind_width_idx) % polar_02_raw.shape[0]

print(f"  Rotating data by {rotation_idx} indices ({rotation_idx * 360 / polar_02_raw.shape[0]:.1f}°)")
print(f"  New 0° will be at original {(rotation_idx * 360 / polar_02_raw.shape[0]):.1f}°")

# Rotate the polar data using np.roll
polar_rotated = np.roll(polar_02_raw, -rotation_idx, axis=0)

# Visualization
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 20))

# Original data
polar_masked = np.ma.masked_invalid(polar_02_raw)
im1 = ax1.imshow(polar_masked, aspect='auto', cmap='hot',
                extent=[0, 360, r_max/1000, r_min/1000],
                vmin=vmin, vmax=vmax)
ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title('Before Rotation: Original Data\nBlind spot splits continuous features',
             fontweight='bold', fontsize=16, pad=15)

# Mark blind spot
if blind_width_idx > 0:
    blind_deg = (blind_start_idx / polar_02_raw.shape[0]) * 360
    blind_width_deg = (blind_width_idx / polar_02_raw.shape[0]) * 360
    ax1.axvspan(blind_deg, blind_deg + blind_width_deg, alpha=0.3, color='cyan',
                label=f'Blind spot ({blind_width_deg:.1f}°)')
    ax1.axvline(x=(rotation_idx * 360 / polar_02_raw.shape[0]), color='lime',
                linestyle='--', linewidth=2, label='New 0° position')
    ax1.legend(loc='upper right', fontsize=12)

cbar1 = plt.colorbar(im1, ax=ax1, label='Intensity (dB)', fraction=0.046, pad=0.04)

textstr = f'Original orientation\n'
if blind_width_idx > 0:
    textstr += f'Blind spot: {blind_deg:.1f}°-{blind_deg + blind_width_deg:.1f}°\n'
    textstr += f'Rotation: {rotation_idx * 360 / polar_02_raw.shape[0]:.1f}°\n'
textstr += f'Features may be split at 0°/360°'
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.9))

# Rotated data
polar_rotated_masked = np.ma.masked_invalid(polar_rotated)
im2 = ax2.imshow(polar_rotated_masked, aspect='auto', cmap='hot',
                extent=[0, 360, r_max/1000, r_min/1000],
                vmin=vmin, vmax=vmax)
ax2.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax2.set_title('After Rotation: Blind Spot Moved to End\nContinuous features now uninterrupted',
             fontweight='bold', fontsize=16, pad=15)

# Mark where blind spot is now (should be near the right edge)
if blind_width_idx > 0:
    new_blind_start = (polar_02_raw.shape[0] - rotation_idx + blind_start_idx) % polar_02_raw.shape[0]
    new_blind_deg = (new_blind_start / polar_02_raw.shape[0]) * 360
    ax2.axvspan(new_blind_deg, new_blind_deg + blind_width_deg, alpha=0.3, color='cyan',
                label=f'Blind spot (relocated)')
    ax2.legend(loc='upper right', fontsize=12)

cbar2 = plt.colorbar(im2, ax=ax2, label='Intensity (dB)', fraction=0.046, pad=0.04)

textstr = f'Rotated orientation\n'
if blind_width_idx > 0:
    textstr += f'Blind spot now at: {new_blind_deg:.1f}°-{new_blind_deg + blind_width_deg:.1f}°\n'
    textstr += f'Features continuous from 0° to ~{new_blind_deg:.0f}°\n'
else:
    textstr += f'No blind spot detected - minimal rotation applied\n'
textstr += f'Split features now reunited!'
ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

fig.suptitle('Step 1.5: Angular Reordering to Reunite Split Features',
             fontsize=20, fontweight='bold', y=0.995)

plt.savefig('step1.5_angular_reordering.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step1.5_angular_reordering.png")
plt.close()

# Use rotated data for all subsequent steps
polar_02_raw = polar_rotated

# =============================================================================
# STEP 2: Gap Filling
# =============================================================================
print("\nSTEP 2: Gap filling using radial interpolation...")

def radial_gap_fill(polar_data):
    filled = polar_data.copy()
    num_angles, num_ranges = polar_data.shape
    filled_count = 0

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
        filled_count += np.sum(~valid_mask)

    return filled, filled_count

polar_filled, filled_count = radial_gap_fill(polar_02_raw)
print(f"  Filled {filled_count} samples ({100*filled_count/polar_02_raw.size:.1f}%)")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(polar_filled, aspect='auto', cmap='hot',
               extent=[0, 360, r_max/1000, r_min/1000],
               vmin=vmin, vmax=vmax)
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 2: Gap-Filled Polar Data\nLinear interpolation along range dimension',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Intensity (dB)', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Gaps filled: {filled_count} ({100*filled_count/polar_02_raw.size:.1f}%)\n'
textstr += f'Now 100% complete\n'
textstr += f'Method: Linear interpolation per angle\n'
textstr += f'Interpolates along range for each angle'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

plt.savefig('step2_gap_filled.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step2_gap_filled.png")
plt.close()

# =============================================================================
# STEP 3: Frangi Filter at Optimal Scale (Sigma = 3)
# =============================================================================
print("\nSTEP 3: Applying Frangi ridge filter at optimal scale (sigma=3)...")

polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

# Use optimal sigma = 3 (ridge width ~3 pixels)
optimal_sigma = 3
print(f"  Using optimal scale: sigma = {optimal_sigma}")

frangi_optimal = frangi(polar_normalized, sigmas=[optimal_sigma], black_ridges=False)

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(frangi_optimal, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 3: Frangi Filter at Optimal Scale\nSigma = 3 pixels (best for rope detection)',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Ridge Response', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Sigma: {optimal_sigma} pixels\n'
textstr += f'Ridge width: ~{optimal_sigma} pixels\n'
textstr += f'Response range: {np.min(frangi_optimal):.4f} to {np.max(frangi_optimal):.4f}\n'
textstr += f'Mean response: {np.mean(frangi_optimal):.4f}\n'
textstr += f'Optimal for mussel rope detection'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

plt.savefig('step3_frangi_multiscale.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step3_frangi_multiscale.png")
plt.close()

# =============================================================================
# STEP 4: Frangi Response Analysis
# =============================================================================
print("\nSTEP 4: Analyzing Frangi response distribution...")

# Use the optimal Frangi response
frangi_response = frangi_optimal

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

im = ax.imshow(frangi_response, aspect='auto', cmap='viridis',
               extent=[0, 360, r_max/1000, r_min/1000])
ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title('Step 4: Frangi Response Analysis\nOptimized for sigma=3 pixel ridge detection',
             fontweight='bold', fontsize=18, pad=20)
cbar = plt.colorbar(im, ax=ax, label='Ridge Probability', fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)

textstr = f'Sigma used: {optimal_sigma} pixels\n'
textstr += f'Response range: {np.min(frangi_response):.4f} to {np.max(frangi_response):.4f}\n'
textstr += f'Mean response: {np.mean(frangi_response):.4f}\n'
textstr += f'Std dev: {np.std(frangi_response):.4f}\n'
textstr += f'High values = likely rope locations'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=13,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9))

plt.savefig('step4_frangi_combined.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step4_frangi_combined.png")
plt.close()

# =============================================================================
# STEP 5: Direct Catenary Fitting on High-Response Regions
# =============================================================================
print("\nSTEP 5: Fitting tight catenary curves directly to high Frangi response regions...")

# Extract high-response pixels for catenary fitting
threshold = np.percentile(frangi_response, 97)
print(f"  Threshold (97th percentile): {threshold:.4f}")

ridge_mask = frangi_response > threshold
ridge_points = np.column_stack(np.where(ridge_mask))
print(f"  Detected {len(ridge_points)} high-response ridge pixels")

def catenary(x, a, h, v):
    return a * np.cosh((x - h) / a) + v

def fit_catenary_ransac(points, max_iterations=1000, inlier_threshold=15, a_bounds=None):
    """
    Fit catenary curve using RANSAC directly on high-response pixels.
    """
    if len(points) < 3:
        return None, []

    best_inliers = []
    best_params = None

    for _ in range(max_iterations):
        sample_indices = np.random.choice(len(points), 3, replace=False)
        sample_points = points[sample_indices]

        try:
            from scipy.optimize import curve_fit

            # Fit range (y) as function of angle (x)
            x_sample = sample_points[:, 0]  # angle
            y_sample = sample_points[:, 1]  # range

            # Set initial guess based on bounds
            if a_bounds is not None:
                a_init = (a_bounds[0] + a_bounds[1]) / 2
            else:
                a_init = 50

            h_init = np.mean(x_sample)
            v_init = np.mean(y_sample) - a_init

            # Set bounds for curve_fit if specified
            if a_bounds is not None:
                bounds = ([a_bounds[0], 0, -np.inf],
                         [a_bounds[1], polar_filled.shape[0], np.inf])
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     bounds=bounds,
                                     maxfev=5000)
            else:
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     maxfev=5000)

            x_all = points[:, 0]  # angle
            y_all = points[:, 1]  # range
            y_predicted = catenary(x_all, *params)

            distances = np.abs(y_all - y_predicted)
            inliers = np.where(distances < inlier_threshold)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_params = params

        except:
            continue

    return (best_params, best_inliers) if best_params is not None else (None, [])

# Fit tight catenaries (focus on tight U-shapes typical of mussel ropes)
print("  Fitting tight catenary curves (a: 10-80 pixels)...")

detected_ropes = []
remaining_points = ridge_points.copy()
max_ropes = 50  # Maximum number of ropes to detect

for rope_idx in range(max_ropes):
    if len(remaining_points) < 30:
        break

    # Try to fit catenary with tight constraints
    params, inlier_indices = fit_catenary_ransac(
        remaining_points,
        max_iterations=500,
        inlier_threshold=15,
        a_bounds=(10, 80)  # Tight U-shapes only
    )

    if params is None or len(inlier_indices) < 30:
        break

    # Check if the fitted curve is a valid tight catenary
    a, h, v = params
    if 10 <= a <= 80:
        inlier_points = remaining_points[inlier_indices]

        detected_ropes.append({
            'params': params,
            'inliers': inlier_points,
            'n_points': len(inlier_indices),
        })

        # Remove inliers from remaining points for next iteration
        mask = np.ones(len(remaining_points), dtype=bool)
        mask[inlier_indices] = False
        remaining_points = remaining_points[mask]

        print(f"    Rope {rope_idx+1}: {len(inlier_indices)} inlier points, a={a:.1f}")
    else:
        break

print(f"  Total ropes detected: {len(detected_ropes)}")

# =============================================================================
# STEP 6: Final Detection Visualization
# =============================================================================
print("\nSTEP 6: Creating final detection visualization...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

# Show threshold on Frangi response
im1 = ax1.imshow(frangi_response, aspect='auto', cmap='viridis',
                 extent=[0, 360, r_max/1000, r_min/1000])
ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title('Frangi Response with Threshold',
              fontweight='bold', fontsize=16, pad=15)
cbar1 = plt.colorbar(im1, ax=ax1, label='Ridge Probability', fraction=0.046, pad=0.04)
cbar1.ax.axhline(y=threshold, color='red', linewidth=2, linestyle='--')
cbar1.ax.text(0.5, threshold, f'  Threshold: {threshold:.3f}',
              color='red', fontweight='bold', fontsize=11, va='center')

textstr = f'Threshold: {threshold:.4f}\n'
textstr += f'97th percentile\n'
textstr += f'Pixels above = ridge candidates'
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=13,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# Show binary ridge mask
im2 = ax2.imshow(ridge_mask, aspect='auto', cmap='binary_r',
                 extent=[0, 360, r_max/1000, r_min/1000])
ax2.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax2.set_title('Binary Ridge Mask\n(White = ridge candidate)',
              fontweight='bold', fontsize=16, pad=15)
plt.colorbar(im2, ax=ax2, label='Ridge Detected', fraction=0.046, pad=0.04)

textstr = f'Ridge pixels: {len(ridge_points)}\n'
textstr += f'Percentage: {100*len(ridge_points)/polar_filled.size:.2f}%\n'
textstr += f'Non-ridge: {polar_filled.size - len(ridge_points)}'
ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=13,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.9))

fig.suptitle('Step 5: Thresholding to Extract Ridge Candidates',
             fontsize=20, fontweight='bold', y=0.98)

plt.savefig('step5_thresholding.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step5_thresholding.png")
plt.close()

# =============================================================================
# STEP 5.5: Find Connected Components
# =============================================================================
print("\nSTEP 5.5: Finding connected components (continuous ridge structures)...")

# Label connected components in ridge mask
labeled_mask = label(ridge_mask, connectivity=2)  # 8-connectivity
num_components = labeled_mask.max()
print(f"  Found {num_components} connected components")

# Filter out very small components (likely noise)
min_component_size = 20  # Minimum pixels for a valid rope segment
labeled_mask_filtered = remove_small_objects(labeled_mask, min_size=min_component_size)
num_components_filtered = len(np.unique(labeled_mask_filtered)) - 1  # -1 for background
print(f"  After filtering: {num_components_filtered} components (min size: {min_component_size} pixels)")

# Extract points for each component
component_groups = []
for region in regionprops(labeled_mask_filtered):
    coords = region.coords  # Returns (row, col) which is (angle_idx, range_idx)
    if len(coords) >= min_component_size:
        component_groups.append({
            'points': coords,
            'area': region.area,
            'bbox': region.bbox,
            'centroid': region.centroid
        })

print(f"  Extracted {len(component_groups)} component groups for curve fitting")

# =============================================================================
# STEP 6: RANSAC Catenary Fitting (to Connected Components)
# =============================================================================
print("\nSTEP 6: Fitting catenary curves to connected components...")
print(f"  Working with {len(component_groups)} connected ridge structures")

def catenary(x, a, h, v):
    return a * np.cosh((x - h) / a) + v

def fit_catenary_ransac(points, max_iterations=1000, inlier_threshold=15, a_bounds=None):
    """
    Fit catenary curve using RANSAC.

    Args:
        points: Ridge points to fit
        max_iterations: Number of RANSAC iterations
        inlier_threshold: Distance threshold for inliers
        a_bounds: (min, max) bounds for 'a' parameter. None = no bounds.
    """
    if len(points) < 3:
        return None, []

    best_inliers = []
    best_params = None

    for _ in range(max_iterations):
        sample_indices = np.random.choice(len(points), 3, replace=False)
        sample_points = points[sample_indices]

        try:
            from scipy.optimize import curve_fit

            # Swap: fit range (y) as function of angle (x) for proper rainbow orientation
            x_sample = sample_points[:, 0]  # angle
            y_sample = sample_points[:, 1]  # range

            # Set initial guess based on bounds
            if a_bounds is not None:
                a_init = (a_bounds[0] + a_bounds[1]) / 2
            else:
                a_init = 50

            h_init = np.mean(x_sample)
            v_init = np.mean(y_sample) - a_init

            # Set bounds for curve_fit if specified
            if a_bounds is not None:
                bounds = ([a_bounds[0], 0, -np.inf],
                         [a_bounds[1], polar_filled.shape[0], np.inf])
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     bounds=bounds,
                                     maxfev=5000)
            else:
                params, _ = curve_fit(catenary, x_sample, y_sample,
                                     p0=[a_init, h_init, v_init],
                                     maxfev=5000)

            x_all = points[:, 0]  # angle
            y_all = points[:, 1]  # range
            y_predicted = catenary(x_all, *params)

            distances = np.abs(y_all - y_predicted)
            inliers = np.where(distances < inlier_threshold)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_params = params

        except:
            continue

    return (best_params, best_inliers) if best_params is not None else (None, [])

# Define different catenary variations to try
catenary_variations = [
    {'name': 'Tight U-shapes', 'a_bounds': (10, 80), 'color': 'cyan', 'description': 'Sharp, tight curves'},
    {'name': 'Medium curves', 'a_bounds': (60, 200), 'color': 'lime', 'description': 'Moderate width curves'},
    {'name': 'Wide shallow curves', 'a_bounds': (150, 500), 'color': 'yellow', 'description': 'Broad, gentle curves'},
]

# Store results for each variation
all_variation_results = {}
all_detected_ropes = []

for var_idx, variation in enumerate(catenary_variations):
    print(f"\n  Step 6.{var_idx+1}: Trying {variation['name']} (a between {variation['a_bounds'][0]}-{variation['a_bounds'][1]})...")

    detected_ropes = []

    # Fit each connected component separately
    for comp_idx, component in enumerate(component_groups):
        points = component['points']

        if len(points) < 30:  # Skip small components
            continue

        # Try to fit catenary with specific bounds
        params, inlier_indices = fit_catenary_ransac(
            points,
            max_iterations=500,
            inlier_threshold=15,
            a_bounds=variation['a_bounds']
        )

        if params is None or len(inlier_indices) < 20:
            continue

        # Check if the fitted curve is actually a U-shape (catenary)
        # by verifying that 'a' parameter is within reasonable bounds
        a, h, v = params
        if variation['a_bounds'][0] <= a <= variation['a_bounds'][1]:
            inlier_points = points[inlier_indices]

            # Calculate quality metric (percentage of component points that are inliers)
            inlier_ratio = len(inlier_indices) / len(points)

            detected_ropes.append({
                'component_id': comp_idx,
                'params': params,
                'inliers': inlier_points,
                'n_points': len(inlier_indices),
                'total_component_points': len(points),
                'inlier_ratio': inlier_ratio,
                'variation': variation['name']
            })

    print(f"    Found {len(detected_ropes)} {variation['name']} from {len(component_groups)} components")
    all_variation_results[variation['name']] = {
        'ropes': detected_ropes,
        'color': variation['color'],
        'a_bounds': variation['a_bounds'],
        'description': variation['description']
    }
    all_detected_ropes.extend(detected_ropes)

total_ropes = len(all_detected_ropes)
print(f"\n  Total ropes detected across all variations: {total_ropes}")

# =============================================================================
# Create individual visualizations for each variation
# =============================================================================

for var_idx, (var_name, var_data) in enumerate(all_variation_results.items()):
    print(f"\n  Creating Step 6.{var_idx+1} visualization...")

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    ax.imshow(polar_filled, aspect='auto', cmap='hot',
              extent=[0, 360, r_max/1000, r_min/1000],
              vmin=vmin, vmax=vmax)

    ropes = var_data['ropes']
    color = var_data['color']

    # Plot fitted curves for this variation
    for rope in ropes:
        params = rope['params']
        a, h, v = params

        # x = angle (row index), y = range (column index)
        x_angles = np.linspace(0, polar_filled.shape[0]-1, 500)
        y_ranges = catenary(x_angles, a, h, v)

        angles_deg = x_angles * 360 / polar_filled.shape[0]
        ranges_m = r_min/1000 + y_ranges * (r_max - r_min) / 1000 / polar_filled.shape[1]

        valid = (y_ranges >= 0) & (y_ranges < polar_filled.shape[1])
        ax.plot(angles_deg[valid], ranges_m[valid], color, linewidth=2, alpha=0.7)

        # Plot inliers
        inlier_pts = rope['inliers']
        angles_inliers = inlier_pts[:, 0] * 360 / polar_filled.shape[0]
        ranges_inliers = r_min/1000 + inlier_pts[:, 1] * (r_max - r_min) / 1000 / polar_filled.shape[1]
        ax.scatter(angles_inliers, ranges_inliers, c=color, s=2, alpha=0.4, edgecolors='none')

    ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
    ax.set_title(f'Step 6.{var_idx+1}: {var_name}\n{var_data["description"]} (parameter a: {var_data["a_bounds"][0]}-{var_data["a_bounds"][1]})',
                 fontweight='bold', fontsize=18, pad=20)

    textstr = f'Catenary type: {var_name}\n'
    textstr += f'{var_data["description"]}\n\n'
    textstr += f'Parameter constraints:\n'
    textstr += f'• a (curve width): {var_data["a_bounds"][0]}-{var_data["a_bounds"][1]} pixels\n'
    textstr += f'• Lower a = tighter curve\n'
    textstr += f'• Higher a = wider curve\n\n'
    textstr += f'Results:\n'
    textstr += f'• {len(ropes)} ropes detected\n'
    textstr += f'• Color: {color.upper()}'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='black',
            alpha=0.8, edgecolor=color, linewidth=2), color=color)

    plt.savefig(f'step6.{var_idx+1}_{var_name.replace(" ", "_").lower()}.png', dpi=150, bbox_inches='tight', facecolor='white')
    print(f"    Saved: step6.{var_idx+1}_{var_name.replace(' ', '_').lower()}.png")
    plt.close()

# =============================================================================
# Step 6.4: Combined visualization showing all variations
# =============================================================================
print(f"\n  Creating Step 6.4 combined visualization...")

fig, ax = plt.subplots(1, 1, figsize=(16, 12))

ax.imshow(polar_filled, aspect='auto', cmap='hot',
          extent=[0, 360, r_max/1000, r_min/1000],
          vmin=vmin, vmax=vmax)

# Plot all variations with different colors
for var_name, var_data in all_variation_results.items():
    ropes = var_data['ropes']
    color = var_data['color']

    for rope in ropes:
        params = rope['params']
        a, h, v = params

        x_angles = np.linspace(0, polar_filled.shape[0]-1, 500)
        y_ranges = catenary(x_angles, a, h, v)

        angles_deg = x_angles * 360 / polar_filled.shape[0]
        ranges_m = r_min/1000 + y_ranges * (r_max - r_min) / 1000 / polar_filled.shape[1]

        valid = (y_ranges >= 0) & (y_ranges < polar_filled.shape[1])
        ax.plot(angles_deg[valid], ranges_m[valid], color, linewidth=1.5, alpha=0.6, label=var_name if rope == ropes[0] else "")

ax.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax.set_title(f'Step 6.4: All Catenary Variations Combined\n{total_ropes} total ropes detected',
             fontweight='bold', fontsize=18, pad=20)

# Create legend
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=11, framealpha=0.9)

textstr = f'Combined results:\n'
for var_name, var_data in all_variation_results.items():
    textstr += f'• {var_data["color"].upper()}: {len(var_data["ropes"])} {var_name}\n'
textstr += f'\nTotal: {total_ropes} ropes\n'
textstr += f'Different colors = different curve types'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white',
        alpha=0.9, edgecolor='black', linewidth=2))

plt.savefig('step6.4_all_variations_combined.png', dpi=150, bbox_inches='tight', facecolor='white')
print(f"  Saved: step6.4_all_variations_combined.png")
plt.close()

# Use combined results for final detection
detected_ropes = all_detected_ropes

# =============================================================================
# STEP 7: Final Detection Overlay
# =============================================================================
print("\nSTEP 7: Creating final detection overlay with reference image...")

fig = plt.figure(figsize=(20, 20))
gs = GridSpec(2, 1, figure=fig, hspace=0.25)

# Top: Detection on polar data
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(polar_filled, aspect='auto', cmap='hot',
           extent=[0, 360, r_max/1000, r_min/1000],
           vmin=vmin, vmax=vmax)

for rope in detected_ropes:
    params = rope['params']
    a, h, v = params

    # x = angle (row index), y = range (column index)
    x_angles = np.linspace(0, polar_filled.shape[0]-1, 500)
    y_ranges = catenary(x_angles, a, h, v)

    angles_deg = x_angles * 360 / polar_filled.shape[0]
    ranges_m = r_min/1000 + y_ranges * (r_max - r_min) / 1000 / polar_filled.shape[1]

    valid = (y_ranges >= 0) & (y_ranges < polar_filled.shape[1])
    ax1.plot(angles_deg[valid], ranges_m[valid], 'cyan', linewidth=2, alpha=0.8)

ax1.set_xlabel('Angle (degrees)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Range (meters)', fontweight='bold', fontsize=14)
ax1.set_title(f'Final Detection: {len(detected_ropes)} Mussel Farm Ropes\nPolar Coordinate View',
              fontweight='bold', fontsize=18, pad=20)

textstr = f'Detected ropes: {len(detected_ropes)}\n'
textstr += f'Streamlined pipeline (no clustering!):\n'
textstr += f'1. Gap filling\n'
textstr += f'2. Frangi filter (sigma=3)\n'
textstr += f'3. Thresholding\n'
textstr += f'4. Sequential RANSAC fitting\n\n'
textstr += f'Benefit: Simpler & more direct approach'
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=13,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lime', alpha=0.9))

# Bottom: Reference radial image
ax2 = fig.add_subplot(gs[1, 0])
ax2.imshow(img_ref)
ax2.axis('off')
ax2.set_title('Reference: Original Radial Sonar Output\n(Cartesian coordinates)',
              fontweight='bold', fontsize=18, pad=20)

fig.suptitle('Step 7: Final Detection Results with Reference',
             fontsize=22, fontweight='bold', y=0.995)

plt.savefig('step7_final_detection.png', dpi=150, bbox_inches='tight', facecolor='white')
print("  Saved: step7_final_detection.png")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nGenerated 11 step-by-step visualization images with catenary variations:")
print("  1. step1_raw_polar_data.png - Original raw data")
print("  1.5. step1.5_angular_reordering.png - Angular reordering to reunite split features")
print("  2. step2_gap_filled.png - After gap filling")
print("  3. step3_frangi_multiscale.png - Frangi filter at optimal scale (sigma=3)")
print("  4. step4_frangi_combined.png - Frangi response analysis")
print("  5. step5_thresholding.png - Ridge candidate extraction")
print("  6.1. step6.1_tight_u-shapes.png - Tight U-shaped curves (a: 10-80)")
print("  6.2. step6.2_medium_curves.png - Medium width curves (a: 60-200)")
print("  6.3. step6.3_wide_shallow_curves.png - Wide shallow curves (a: 150-500)")
print("  6.4. step6.4_all_variations_combined.png - All variations combined")
print("  7. step7_final_detection.png - Final results")
print(f"\nTotal mussel farm ropes detected: {total_ropes}")
for var_name, var_data in all_variation_results.items():
    print(f"  • {var_name}: {len(var_data['ropes'])} ropes")
print(f"\nFrangi filter sigma: {optimal_sigma} pixels (optimal for rope detection)")
print(f"Pipeline: Tries different catenary shapes to detect various rope configurations")
