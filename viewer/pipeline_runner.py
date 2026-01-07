"""
Modular pipeline runner for mussel rope detection.
Each step can be executed independently with custom parameters.

DEFINITIVE AXIS ORIENTATION:
============================
The polar data has shape (1250, 720):
- axis 0 (rows, 1250) = RANGE axis (40-80 meters)
- axis 1 (cols, 720) = ANGLE axis (0-360 degrees)

Data layout: polar_data[range_idx, angle_idx]

In imshow with extent=[0, 360, r_max, r_min]:
- X-axis (horizontal) = angles (columns, axis 1)
- Y-axis (vertical) = ranges (rows, axis 0)

To rotate angles: use np.roll(data, shift, axis=1)
To iterate over angles: for i in range(data.shape[1]): col = data[:, i]
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from skimage.filters import frangi
from skimage.morphology import disk, binary_dilation, binary_opening, skeletonize
from skimage.measure import label, regionprops
from sklearn.linear_model import RANSACRegressor
from sklearn.base import BaseEstimator, RegressorMixin
import cv2
from pathlib import Path
import base64
from io import BytesIO


class PipelineRunner:
    """Executes the mussel rope detection pipeline step by step."""

    def __init__(self, npz_path, jpg_path):
        """Initialize with paths to data files."""
        self.npz_path = npz_path
        self.jpg_path = jpg_path

        # Load raw data
        data = np.load(npz_path)
        self.polar_raw = data['polar_db']  # Shape: [range, angle]
        self.r_min = float(data['r_min'])
        self.r_max = float(data['r_max'])

        # Load reference image
        self.img_ref = cv2.imread(jpg_path)
        self.img_ref = cv2.cvtColor(self.img_ref, cv2.COLOR_BGR2RGB)

        # Common color scale
        self.vmin = np.percentile(self.polar_raw[~np.isnan(self.polar_raw)], 2)
        self.vmax = np.percentile(self.polar_raw[~np.isnan(self.polar_raw)], 98)

        # Pipeline state (stores intermediate results)
        self.state = {
            'step1_raw': self.polar_raw.copy(),
            'angular_extent': 360,
            'start_degree': 0,
            'blind_spot': None
        }

    def step1_raw_data(self):
        """Step 1: Return raw polar data visualization."""
        polar_masked = np.ma.masked_invalid(self.state['step1_raw'])

        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        im = ax.imshow(polar_masked, aspect='auto', cmap='hot',
                      extent=[0, 360, self.r_max/1000, self.r_min/1000],
                      vmin=self.vmin, vmax=self.vmax)
        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')
        ax.set_title('Step 1: Original Raw Polar Data')
        plt.colorbar(im, ax=ax, label='Intensity (dB)')

        # Convert to base64
        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 1,
            'title': 'Raw Polar Data',
            'stats': {
                'shape': f'{self.polar_raw.shape[0]} x {self.polar_raw.shape[1]}',
                'valid_data_pct': f'{100*np.sum(~np.isnan(self.polar_raw))/self.polar_raw.size:.1f}%',
                'range': f'{self.r_min/1000:.1f}m to {self.r_max/1000:.1f}m'
            }
        }

    def step1_5_angular_reordering(self, blind_start_deg=None, blind_end_deg=None, auto_detect=True):
        """Step 1.5: Detect blind spot and rotate data.

        Data shape: [range, angle]
        Rotates along axis 1 (angle axis)
        """
        # Convert numeric parameters (may come as strings from browser)
        if blind_start_deg is not None:
            blind_start_deg = float(blind_start_deg)
        if blind_end_deg is not None:
            blind_end_deg = float(blind_end_deg)

        if auto_detect:
            blind_center_idx, blind_start_idx, blind_width_idx = self._find_blind_spot_center(self.state['step1_raw'])

            # Manual override if detection fails
            if blind_width_idx < self.polar_raw.shape[1] * 0.10:  # FIXED: axis 1 = angles
                blind_start_deg = 260
                blind_end_deg = 320  # FIXED: use 320 not 285
                blind_start_idx = int(blind_start_deg / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
                blind_end_idx = int(blind_end_deg / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
                blind_width_idx = blind_end_idx - blind_start_idx
                blind_center_idx = blind_start_idx + blind_width_idx // 2
        else:
            # Use manual values
            blind_start_idx = int(blind_start_deg / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
            blind_end_idx = int(blind_end_deg / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
            blind_width_idx = blind_end_idx - blind_start_idx
            blind_center_idx = blind_start_idx + blind_width_idx // 2

        # Calculate rotation
        blind_deg = (blind_start_idx / self.polar_raw.shape[1]) * 360  # FIXED: axis 1
        blind_width_deg = (blind_width_idx / self.polar_raw.shape[1]) * 360  # FIXED: axis 1
        blind_end_deg = blind_deg + blind_width_deg

        start_degree = blind_end_deg % 360
        display_degrees = 360 - blind_width_deg

        rotation_idx = int(start_degree / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
        polar_rotated_full = np.roll(self.state['step1_raw'], -rotation_idx, axis=1)  # FIXED: axis=1

        # Trim to exclude blind spot
        num_angles_to_keep = int(display_degrees / 360 * self.polar_raw.shape[1])  # FIXED: axis 1
        polar_rotated = polar_rotated_full[:, :num_angles_to_keep]  # FIXED: trim angle axis

        # Update state
        self.state['step1_5_rotated'] = polar_rotated
        self.state['angular_extent'] = display_degrees
        self.state['start_degree'] = start_degree
        self.state['blind_spot'] = {
            'start': blind_deg,
            'end': blind_end_deg,
            'width': blind_width_deg
        }

        # Visualization - only show the rotated output
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        # Rotated
        polar_rotated_masked = np.ma.masked_invalid(polar_rotated)
        im = ax.imshow(polar_rotated_masked, aspect='auto', cmap='hot',
                      extent=[0, display_degrees, self.r_max/1000, self.r_min/1000],
                      vmin=self.vmin, vmax=self.vmax)
        ax.set_xlabel(f'Angle (degrees) - {start_degree:.0f}° to {(start_degree + display_degrees) % 360:.0f}°')
        ax.set_ylabel('Range (meters)')
        ax.set_title('Step 1.5: Angular Reordering (Blind spot excluded)')
        plt.colorbar(im, ax=ax, label='Intensity (dB)')

        plt.tight_layout()

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 1.5,
            'title': 'Angular Reordering',
            'stats': {
                'blind_spot': f'{blind_deg:.1f}° to {blind_end_deg:.1f}°',
                'display_range': f'{start_degree:.1f}° to {(start_degree + display_degrees) % 360:.1f}°',
                'trimmed_shape': f'{polar_rotated.shape[0]} x {polar_rotated.shape[1]}'
            }
        }

    def step2_gap_filling(self):
        """Step 2: Fill gaps by averaging vertical strips on either side.

        For each gap (consecutive columns with NaN), averages the last valid column
        before the gap with the first valid column after the gap, creating a smooth
        transition that makes the strips appear to merge.
        Data shape: [range, angle]
        """
        polar_data = self.state.get('step1_5_rotated', self.state['step1_raw'])

        filled = polar_data.copy()
        num_ranges, num_angles = polar_data.shape
        filled_count = 0

        # Identify which columns have any NaN values
        column_has_nan = np.array([np.any(np.isnan(polar_data[:, i])) for i in range(num_angles)])

        # Find gap regions (consecutive columns with NaN)
        in_gap = False
        gap_start = None

        for angle_idx in range(num_angles):
            col_has_gap = column_has_nan[angle_idx]

            if col_has_gap and not in_gap:
                # Start of a new gap
                gap_start = angle_idx
                in_gap = True
            elif not col_has_gap and in_gap:
                # End of gap
                gap_end = angle_idx - 1

                # Find the last valid column before gap and first valid column after gap
                before_gap_idx = gap_start - 1 if gap_start > 0 else None
                after_gap_idx = gap_end + 1 if gap_end < num_angles - 1 else None

                # Get the columns on either side
                if before_gap_idx is not None and after_gap_idx is not None:
                    col_before = polar_data[:, before_gap_idx]
                    col_after = polar_data[:, after_gap_idx]

                    # Average the two columns (handling NaN values)
                    avg_col = np.nanmean(np.stack([col_before, col_after], axis=1), axis=1)

                    # Fill the gap with the averaged column
                    for i in range(gap_start, gap_end + 1):
                        filled[:, i] = avg_col
                        filled_count += np.sum(np.isnan(polar_data[:, i]))

                elif before_gap_idx is not None:
                    # Only before column available
                    col_before = polar_data[:, before_gap_idx]
                    for i in range(gap_start, gap_end + 1):
                        filled[:, i] = col_before
                        filled_count += np.sum(np.isnan(polar_data[:, i]))

                elif after_gap_idx is not None:
                    # Only after column available
                    col_after = polar_data[:, after_gap_idx]
                    for i in range(gap_start, gap_end + 1):
                        filled[:, i] = col_after
                        filled_count += np.sum(np.isnan(polar_data[:, i]))

                in_gap = False

        # Handle case where data ends with a gap
        if in_gap and gap_start is not None:
            gap_end = num_angles - 1
            before_gap_idx = gap_start - 1 if gap_start > 0 else None
            if before_gap_idx is not None:
                col_before = polar_data[:, before_gap_idx]
                for i in range(gap_start, gap_end + 1):
                    filled[:, i] = col_before
                    filled_count += np.sum(np.isnan(polar_data[:, i]))

        self.state['step2_filled'] = filled

        # Visualization
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        im = ax.imshow(filled, aspect='auto', cmap='hot',
                      extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000],
                      vmin=self.vmin, vmax=self.vmax)
        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')
        ax.set_title('Step 2: Gap-Filled Polar Data')
        plt.colorbar(im, ax=ax, label='Intensity (dB)')

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 2,
            'title': 'Gap Filling',
            'stats': {
                'filled_samples': int(filled_count),  # FIXED: convert numpy int64 to Python int
                'filled_pct': f'{100*filled_count/polar_data.size:.1f}%',
                'method': 'Vertical strip averaging'
            }
        }

    def step3_frangi_filter(self, sigma_min=1.5, sigma_max=3.0, sigma_step=0.5):
        """Step 3: Apply Multi-Scale Frangi ridge filter.

        Computes Frangi response at multiple scales to detect ropes of different widths.
        """
        polar_filled = self.state.get('step2_filled', self.state.get('step1_5_rotated', self.state['step1_raw']))

        # Convert parameters to float
        sigma_min = float(sigma_min)
        sigma_max = float(sigma_max)
        sigma_step = float(sigma_step)

        # Generate sigma range
        num_scales = int((sigma_max - sigma_min) / sigma_step) + 1
        sigmas = [sigma_min + i * sigma_step for i in range(num_scales)]

        # Normalize input
        polar_normalized = (polar_filled - np.nanmin(polar_filled)) / (np.nanmax(polar_filled) - np.nanmin(polar_filled))

        # Compute Frangi at each scale
        frangi_responses = {}
        for sigma in sigmas:
            response = frangi(polar_normalized, sigmas=[sigma], black_ridges=False)
            frangi_responses[sigma] = response

        # Compute maximum response across all scales (for visualization)
        max_response = np.maximum.reduce(list(frangi_responses.values()))

        # Store individual responses and scales
        self.state['step3_frangi_multiscale'] = frangi_responses
        self.state['step3_frangi'] = max_response  # Keep for backward compatibility
        self.state['step3_sigmas'] = sigmas

        # Visualization: show max response across scales
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        im = ax.imshow(max_response, aspect='auto', cmap='viridis',
                      extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000])
        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')
        ax.set_title(f'Step 3: Multi-Scale Frangi Filter (σ={sigma_min}-{sigma_max}, step={sigma_step})')
        plt.colorbar(im, ax=ax, label='Ridge Response (max across scales)')

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 3,
            'title': 'Multi-Scale Frangi Filter',
            'stats': {
                'sigma_range': f'{sigma_min} to {sigma_max}',
                'sigma_step': sigma_step,
                'num_scales': int(num_scales),
                'scales': ', '.join([f'{s:.1f}' for s in sigmas]),
                'response_range': f'{np.min(max_response):.4f} to {np.max(max_response):.4f}',
                'mean_response': f'{np.mean(max_response):.4f}'
            }
        }

    def step4_binary_threshold(self, percentile=94, selected_sigmas=None):
        """Step 4: Apply multi-scale binary threshold and merge selected scales.

        Args:
            percentile: Threshold percentile to apply to each scale
            selected_sigmas: List/string of sigma values to merge (e.g., "1.5,2.0,2.5" or [1.5, 2.0, 2.5])
                            If None, merges all available scales
        """
        frangi_multiscale = self.state.get('step3_frangi_multiscale')
        available_sigmas = self.state.get('step3_sigmas', [])

        if frangi_multiscale is None or not available_sigmas:
            return {'success': False, 'error': 'Must run Step 3 first'}

        # Convert percentile to float
        percentile = float(percentile)

        # Parse selected_sigmas
        if selected_sigmas is None or selected_sigmas == '':
            # Default: use all sigmas
            sigmas_to_merge = available_sigmas
        elif isinstance(selected_sigmas, str):
            # Parse comma-separated string
            try:
                sigmas_to_merge = [float(s.strip()) for s in selected_sigmas.split(',') if s.strip()]
            except:
                sigmas_to_merge = available_sigmas
        elif isinstance(selected_sigmas, list):
            sigmas_to_merge = [float(s) for s in selected_sigmas]
        else:
            sigmas_to_merge = available_sigmas

        # Filter to only available sigmas
        sigmas_to_merge = [s for s in sigmas_to_merge if s in frangi_multiscale]

        if not sigmas_to_merge:
            sigmas_to_merge = available_sigmas

        # Apply threshold to each selected scale and merge (OR operation)
        merged_binary = None
        scale_stats = []

        for sigma in sigmas_to_merge:
            response = frangi_multiscale[sigma]
            threshold = np.percentile(response, percentile)
            binary_mask = response > threshold
            n_pixels = np.sum(binary_mask)

            scale_stats.append({
                'sigma': sigma,
                'threshold': threshold,
                'pixels': int(n_pixels)
            })

            if merged_binary is None:
                merged_binary = binary_mask.copy()
            else:
                merged_binary = np.logical_or(merged_binary, binary_mask)

        # Final merged stats
        total_pixels = int(np.sum(merged_binary))

        self.state['step4_binary'] = merged_binary
        self.state['step4_percentile'] = percentile
        self.state['step4_selected_sigmas'] = sigmas_to_merge

        # Visualization
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(merged_binary, aspect='auto', cmap='gray',
                 extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000])
        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')

        sigma_str = ', '.join([f'{s:.1f}' for s in sigmas_to_merge])
        ax.set_title(f'Step 4: Multi-Scale Binary Threshold\n({percentile}th percentile, σ=[{sigma_str}])')

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 4,
            'title': 'Multi-Scale Binary Threshold',
            'stats': {
                'percentile': percentile,
                'scales_merged': len(sigmas_to_merge),
                'sigma_values': ', '.join([f'{s:.1f}' for s in sigmas_to_merge]),
                'active_pixels': total_pixels,
                'coverage_pct': f'{100*total_pixels/merged_binary.size:.2f}%',
                'per_scale_pixels': str(scale_stats)
            }
        }

    def step5_isotropic_dilation(self, dilation_radius=2.25, use_opening=False, opening_radius=2):
        """Step 5: Isotropic Dilation - Bridge gaps between mussel clusters.

        Uses circular (disk) kernel to expand pixels in all directions,
        connecting disconnected rope segments into one continuous blob.
        """
        binary_mask = self.state.get('step4_binary')

        if binary_mask is None:
            return {'success': False, 'error': 'Must run Step 4 first'}

        # Convert parameters (keep as float for sub-pixel precision)
        dilation_radius = float(dilation_radius)
        opening_radius = float(opening_radius)

        # Optional: Apply opening first to remove small isolated noise
        if use_opening:
            opening_kernel = disk(opening_radius)
            cleaned_mask = binary_opening(binary_mask, opening_kernel)
        else:
            cleaned_mask = binary_mask

        # Apply dilation with disk kernel (isotropic)
        dilation_kernel = disk(dilation_radius)
        dilated_mask = binary_dilation(cleaned_mask, dilation_kernel)

        # Count changes
        pixels_before = np.sum(cleaned_mask)
        pixels_after = np.sum(dilated_mask)
        pixels_added = pixels_after - pixels_before

        self.state['step5_dilated'] = dilated_mask
        self.state['step5_dilation_params'] = {
            'radius': dilation_radius,
            'opening': use_opening,
            'opening_radius': opening_radius
        }

        # Visualization
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(dilated_mask, aspect='auto', cmap='gray',
                 extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000])
        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')
        title = f'Step 5: Isotropic Dilation (radius={dilation_radius})'
        if use_opening:
            title += f' [pre-opened, r={opening_radius}]'
        ax.set_title(title)

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 5,
            'title': 'Isotropic Dilation',
            'stats': {
                'dilation_radius': f'{dilation_radius:.2f}' if dilation_radius % 1 != 0 else int(dilation_radius),
                'opening_applied': str(use_opening),
                'opening_radius': f'{opening_radius:.2f}' if (use_opening and opening_radius % 1 != 0) else (int(opening_radius) if use_opening else 0),
                'pixels_before': int(pixels_before),
                'pixels_after': int(pixels_after),
                'pixels_added': int(pixels_added),
                'expansion_pct': f'{100*pixels_added/max(1, pixels_before):.1f}%'
            }
        }

    def step6_blob_filtering(self, filter_method='minor_axis', keep_top_n=1, min_size=50):
        """Step 6: Length-Based Blob Removal using Connected Components Analysis.

        After dilation bridges gaps, filters blobs by size/length properties
        to keep only the main mussel rope structure(s).
        """
        dilated_mask = self.state.get('step5_dilated')

        if dilated_mask is None:
            return {'success': False, 'error': 'Must run Step 5 first'}

        # Convert parameters
        keep_top_n = int(keep_top_n)
        min_size = int(min_size)

        # Label connected components
        labeled_mask = label(dilated_mask, connectivity=2)
        regions = regionprops(labeled_mask)

        if len(regions) == 0:
            return {'success': False, 'error': 'No blobs detected in dilated mask'}

        # Filter by chosen method
        if filter_method == 'area':
            sorted_regions = sorted(regions, key=lambda r: r.area, reverse=True)
            valid_regions = [r for r in sorted_regions if r.area >= min_size]
        elif filter_method == 'major_axis':
            sorted_regions = sorted(regions, key=lambda r: r.major_axis_length, reverse=True)
            valid_regions = [r for r in sorted_regions if r.major_axis_length >= min_size]
        elif filter_method == 'minor_axis':
            sorted_regions = sorted(regions, key=lambda r: r.minor_axis_length, reverse=True)
            valid_regions = [r for r in sorted_regions if r.minor_axis_length >= min_size]
        elif filter_method == 'perimeter':
            sorted_regions = sorted(regions, key=lambda r: r.perimeter, reverse=True)
            valid_regions = [r for r in sorted_regions if r.perimeter >= min_size]
        elif filter_method == 'eccentricity':
            # Eccentricity: 0 (circle) to 1 (line), sort high to low (prefer elongated)
            sorted_regions = sorted(regions, key=lambda r: r.eccentricity, reverse=True)
            # For eccentricity, min_size is interpreted as min_eccentricity (0-1 range)
            min_eccentricity = min(1.0, max(0.0, float(min_size) / 1000.0))  # Scale 0-1000 to 0-1
            valid_regions = [r for r in sorted_regions if r.eccentricity >= min_eccentricity]
        elif filter_method == 'solidity':
            # Solidity: ratio of region area to convex hull area (1 = perfect convex shape)
            sorted_regions = sorted(regions, key=lambda r: r.solidity, reverse=True)
            min_solidity = min(1.0, max(0.0, float(min_size) / 1000.0))  # Scale 0-1000 to 0-1
            valid_regions = [r for r in sorted_regions if r.solidity >= min_solidity]
        elif filter_method == 'extent':
            # Extent: ratio of region area to bounding box area
            sorted_regions = sorted(regions, key=lambda r: r.extent, reverse=True)
            min_extent = min(1.0, max(0.0, float(min_size) / 1000.0))  # Scale 0-1000 to 0-1
            valid_regions = [r for r in sorted_regions if r.extent >= min_extent]
        else:
            # Default to area if unknown method
            sorted_regions = sorted(regions, key=lambda r: r.area, reverse=True)
            valid_regions = [r for r in sorted_regions if r.area >= min_size]

        # Keep top N
        keep_regions = valid_regions[:keep_top_n]

        # Create filtered mask
        filtered_mask = np.zeros_like(dilated_mask, dtype=bool)
        for region in keep_regions:
            filtered_mask[labeled_mask == region.label] = True

        self.state['step6_filtered'] = filtered_mask

        # Visualization: overlay filtered mask on original data
        polar_data = self.state.get('step2_filled', self.state.get('step1_5_rotated', self.state['step1_raw']))
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        # Show original data
        polar_masked = np.ma.masked_invalid(polar_data)
        ax.imshow(polar_masked, aspect='auto', cmap='hot', alpha=0.5,
                 extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000],
                 vmin=self.vmin, vmax=self.vmax)

        # Overlay filtered mask
        ax.imshow(filtered_mask, aspect='auto', cmap='Greens', alpha=0.4,
                 extent=[0, self.state['angular_extent'], self.r_max/1000, self.r_min/1000])

        ax.set_xlabel('Angle (degrees)')
        ax.set_ylabel('Range (meters)')
        ax.set_title(f'Step 6: Blob Filtering ({len(keep_regions)} blob{"s" if len(keep_regions) != 1 else ""} kept)')

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        # Calculate statistics
        total_blobs_detected = len(regions)
        blobs_after_min_size = len(valid_regions)
        blobs_kept = len(keep_regions)
        total_pixels = int(np.sum(filtered_mask))

        # Get properties of kept blobs
        kept_properties = []
        for region in keep_regions:
            kept_properties.append({
                'area': int(region.area),
                'major_axis': f'{region.major_axis_length:.1f}',
                'minor_axis': f'{region.minor_axis_length:.1f}',
                'perimeter': f'{region.perimeter:.1f}',
                'eccentricity': f'{region.eccentricity:.3f}',
                'solidity': f'{region.solidity:.3f}',
                'extent': f'{region.extent:.3f}'
            })

        return {
            'success': True,
            'image': img_str,
            'step': 6,
            'title': 'Blob Filtering',
            'stats': {
                'total_blobs_detected': int(total_blobs_detected),
                'blobs_after_min_size': int(blobs_after_min_size),
                'blobs_kept': int(blobs_kept),
                'filter_method': filter_method,
                'min_size_threshold': int(min_size),
                'total_pixels_kept': total_pixels,
                'kept_blob_properties': kept_properties
            }
        }

    def step7_catenary_fitting(self, skeletonize_mask=True, use_ransac=True,
                               ransac_residual=10, ransac_trials=1000, ransac_min_samples=50,
                               init_a=None, init_xc=None, init_yc=None):
        """Step 7: Catenary Curve Fitting.

        Extracts coordinates from filtered mask, optionally skeletonizes to 1-pixel centerline,
        and fits a catenary curve y = a*cosh((x-xc)/a) + yc using least squares or RANSAC.
        """
        filtered_mask = self.state.get('step6_filtered')

        if filtered_mask is None:
            return {'success': False, 'error': 'Must run Step 6 first'}

        # Convert parameters
        skeletonize_mask = bool(skeletonize_mask)
        use_ransac = bool(use_ransac)
        ransac_residual = float(ransac_residual)
        ransac_trials = int(ransac_trials)
        ransac_min_samples = int(ransac_min_samples)

        # Step 1: Optional skeletonization
        if skeletonize_mask:
            # Skeletonize to 1-pixel centerline
            skeleton = skeletonize(filtered_mask)
            curve_mask = skeleton
        else:
            curve_mask = filtered_mask

        # Step 2: Extract coordinates
        # np.where returns (row_indices, col_indices) = (y_coords, x_coords) in image coordinates
        y_coords, x_coords = np.where(curve_mask > 0)

        if len(x_coords) < 10:
            return {'success': False, 'error': f'Not enough points for fitting ({len(x_coords)} points)'}

        # Convert to float for fitting
        x_data = x_coords.astype(float)
        y_data = y_coords.astype(float)

        # Step 3: Auto-compute initial guess if not provided
        if init_a is None or init_a == '':
            # Estimate 'a' from vertical span (catenary parameter ≈ vertical span / 4)
            init_a = (y_data.max() - y_data.min()) / 2.0
            init_a = max(10, init_a)  # Minimum value
        else:
            init_a = float(init_a)

        if init_xc is None or init_xc == '':
            # Center x at median
            init_xc = np.median(x_data)
        else:
            init_xc = float(init_xc)

        if init_yc is None or init_yc == '':
            # Center y at minimum (catenary vertex)
            init_yc = np.min(y_data)
        else:
            init_yc = float(init_yc)

        initial_guess = [init_a, init_xc, init_yc]

        # Define catenary model
        def catenary_model(x, a, xc, yc):
            """Catenary equation: y = a * cosh((x - xc) / a) + yc"""
            return a * np.cosh((x - xc) / a) + yc

        # Step 4: Fit curve (with or without RANSAC)
        try:
            if use_ransac:
                # RANSAC-robust fitting
                # Create wrapper for curve_fit to use with RANSAC
                class CatenaryModel(BaseEstimator, RegressorMixin):
                    def __init__(self, initial_params=None):
                        self.initial_params = initial_params or [100, 300, 200]
                        self.params_ = None

                    def fit(self, X, y):
                        try:
                            params, _ = curve_fit(catenary_model, X.ravel(), y,
                                                  p0=self.initial_params,
                                                  maxfev=5000)
                            self.params_ = params
                        except:
                            self.params_ = self.initial_params
                        return self

                    def predict(self, X):
                        if self.params_ is None:
                            return np.zeros(len(X))
                        return catenary_model(X.ravel(), *self.params_)

                # Fit with RANSAC
                ransac = RANSACRegressor(
                    CatenaryModel(initial_params=initial_guess),
                    residual_threshold=ransac_residual,
                    max_trials=ransac_trials,
                    min_samples=ransac_min_samples,
                    random_state=42
                )

                ransac.fit(x_data.reshape(-1, 1), y_data)
                fitted_params = ransac.estimator_.params_
                inlier_mask = ransac.inlier_mask_
                n_inliers = np.sum(inlier_mask)
                n_outliers = len(x_data) - n_inliers

            else:
                # Standard least-squares fitting
                fitted_params, covariance = curve_fit(
                    catenary_model, x_data, y_data,
                    p0=initial_guess,
                    maxfev=10000
                )
                inlier_mask = np.ones(len(x_data), dtype=bool)
                n_inliers = len(x_data)
                n_outliers = 0

        except Exception as e:
            return {'success': False, 'error': f'Curve fitting failed: {str(e)}'}

        a_fit, xc_fit, yc_fit = fitted_params

        # Step 5: Generate fitted curve for visualization
        x_range = np.linspace(x_data.min(), x_data.max(), 500)
        y_fitted = catenary_model(x_range, a_fit, xc_fit, yc_fit)

        # Calculate fit quality metrics
        y_predicted = catenary_model(x_data, a_fit, xc_fit, yc_fit)
        residuals = y_data - y_predicted
        rmse = np.sqrt(np.mean(residuals**2))
        r_squared = 1 - (np.sum(residuals**2) / np.sum((y_data - np.mean(y_data))**2))

        # Store results
        self.state['step7_catenary_params'] = {
            'a': a_fit,
            'xc': xc_fit,
            'yc': yc_fit
        }
        self.state['step7_curve_points'] = (x_range, y_fitted)

        # Visualization: overlay fitted curve on original data
        polar_data = self.state.get('step2_filled', self.state.get('step1_5_rotated', self.state['step1_raw']))
        fig, ax = plt.subplots(1, 1, figsize=(12, 8), facecolor='black')
        ax.set_facecolor('black')

        # Show original data with darker background
        polar_masked = np.ma.masked_invalid(polar_data)
        height, width = polar_data.shape

        # Use origin='lower' so y=0 is at bottom, y increases upward (standard plot orientation)
        ax.imshow(polar_masked, aspect='auto', cmap='hot', alpha=0.3,
                 extent=[0, self.state['angular_extent'], 0, height],
                 vmin=self.vmin, vmax=self.vmax, origin='lower')

        # Convert pixel coordinates
        x_phys = x_range / width * self.state['angular_extent']
        # Since we're using origin='lower', need to invert y to match image coords (y=0 at top in image)
        y_plot = height - y_fitted

        # Plot fitted catenary curve with high contrast
        ax.plot(x_phys, y_plot, color='#00ff00', linewidth=5, label='Fitted Catenary',
                alpha=1.0, zorder=10, solid_capstyle='round')

        # Plot inliers/outliers if RANSAC was used
        if use_ransac:
            x_inliers_phys = x_data[inlier_mask] / width * self.state['angular_extent']
            y_inliers_plot = height - y_data[inlier_mask]
            ax.scatter(x_inliers_phys, y_inliers_plot, c='#00ffff', s=2, alpha=0.4,
                      label=f'Inliers ({n_inliers})', zorder=5)

            if n_outliers > 0:
                x_outliers_phys = x_data[~inlier_mask] / width * self.state['angular_extent']
                y_outliers_plot = height - y_data[~inlier_mask]
                ax.scatter(x_outliers_phys, y_outliers_plot, c='#ff0000', s=3, alpha=0.6,
                          label=f'Outliers ({n_outliers})', zorder=5)

        ax.set_xlabel('Angle (degrees)', color='white', fontsize=12)
        ax.set_ylabel('Range (increasing upward)', color='white', fontsize=12)
        ax.set_title(f'Step 7: Catenary Fit (a={a_fit:.1f}, R²={r_squared:.3f})',
                    color='white', fontsize=14, fontweight='bold')
        ax.tick_params(colors='white')
        legend = ax.legend(loc='upper right', facecolor='black', edgecolor='white',
                          fontsize=10, framealpha=0.8)
        for text in legend.get_texts():
            text.set_color('white')

        img_str = self._fig_to_base64(fig)
        plt.close(fig)

        return {
            'success': True,
            'image': img_str,
            'step': 7,
            'title': 'Catenary Curve Fitting',
            'stats': {
                'catenary_equation': f'y = {a_fit:.2f} * cosh((x - {xc_fit:.2f}) / {a_fit:.2f}) + {yc_fit:.2f}',
                'parameter_a': f'{a_fit:.2f}',
                'parameter_xc': f'{xc_fit:.2f}',
                'parameter_yc': f'{yc_fit:.2f}',
                'total_points': int(len(x_data)),
                'inliers': int(n_inliers),
                'outliers': int(n_outliers),
                'rmse': f'{rmse:.2f} pixels',
                'r_squared': f'{r_squared:.4f}',
                'ransac_used': str(use_ransac),
                'skeletonized': str(skeletonize_mask)
            }
        }

    def _find_blind_spot_center(self, polar_data):
        """Find the center of the blind spot.

        Data shape: [range, angle]
        Searches for bright vertical bands along angle axis (axis 1)
        """
        num_angles = polar_data.shape[1]  # FIXED: axis 1 = angles

        # Check for white vertical band (high percentage of bright pixels)
        bright_pixel_percent = np.zeros(num_angles)
        global_data_max = np.nanmax(polar_data)
        bright_threshold = global_data_max * 0.85

        for i in range(num_angles):
            col = polar_data[:, i]  # FIXED: get angle column
            valid_col = col[~np.isnan(col)]
            if len(valid_col) > 0:
                bright_count = np.sum(valid_col > bright_threshold)
                bright_pixel_percent[i] = bright_count / len(valid_col)

        # Look for angles where >30% of pixels are very bright
        white_band_mask = bright_pixel_percent > 0.30

        sequences = []
        in_sequence = False
        seq_start = 0

        for i in range(num_angles):
            if white_band_mask[i]:
                if not in_sequence:
                    seq_start = i
                    in_sequence = True
            else:
                if in_sequence:
                    sequences.append((seq_start, i - seq_start))
                    in_sequence = False

        if in_sequence:
            sequences.append((seq_start, num_angles - seq_start))

        # Use the widest white band
        if sequences:
            wide_sequences = [s for s in sequences if s[1] > num_angles * 0.03]
            if wide_sequences:
                best_seq = max(wide_sequences, key=lambda s: s[1])
                blind_start, blind_length = best_seq
                blind_center = blind_start + blind_length // 2
                return blind_center, blind_start, blind_length

        # No blind spot detected
        return 0, 0, 0

    def _fig_to_base64(self, fig):
        """Convert matplotlib figure to base64 string."""
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        return img_str

    def run_up_to_step(self, step_number, params=None):
        """Run pipeline up to specified step with given parameters."""
        if params is None:
            params = {}

        results = []

        # Step 1
        if step_number >= 1:
            results.append(self.step1_raw_data())

        # Step 1.5
        if step_number >= 1.5:
            blind_start = params.get('blind_start_deg')
            blind_end = params.get('blind_end_deg')
            auto_detect = params.get('auto_detect_blind_spot', True)
            results.append(self.step1_5_angular_reordering(blind_start, blind_end, auto_detect))

        # Step 2
        if step_number >= 2:
            results.append(self.step2_gap_filling())

        # Step 3: Multi-Scale Frangi
        if step_number >= 3:
            sigma_min = params.get('sigma_min', 1.5)
            sigma_max = params.get('sigma_max', 3.0)
            sigma_step = params.get('sigma_step', 0.5)
            results.append(self.step3_frangi_filter(sigma_min, sigma_max, sigma_step))

        # Step 4: Multi-Scale Binary Threshold
        if step_number >= 4:
            percentile = params.get('percentile', 94)
            selected_sigmas = params.get('selected_sigmas', None)
            results.append(self.step4_binary_threshold(percentile, selected_sigmas))

        # Step 5: Isotropic Dilation
        if step_number >= 5:
            dilation_radius = params.get('dilation_radius', 2.25)
            use_opening = params.get('use_opening', False)
            opening_radius = params.get('opening_radius', 2)
            results.append(self.step5_isotropic_dilation(dilation_radius, use_opening, opening_radius))

        # Step 6: Blob Filtering
        if step_number >= 6:
            filter_method = params.get('filter_method', 'minor_axis')
            keep_top_n = params.get('keep_top_n', 1)
            min_size = params.get('min_size', 50)
            results.append(self.step6_blob_filtering(filter_method, keep_top_n, min_size))

        # Step 7: Catenary Curve Fitting
        if step_number >= 7:
            skeletonize_mask = params.get('skeletonize', True)
            use_ransac = params.get('use_ransac', True)
            ransac_residual = params.get('ransac_residual', 10)
            ransac_trials = params.get('ransac_trials', 1000)
            ransac_min_samples = params.get('ransac_min_samples', 50)
            init_a = params.get('init_a', None)
            init_xc = params.get('init_xc', None)
            init_yc = params.get('init_yc', None)
            results.append(self.step7_catenary_fitting(skeletonize_mask, use_ransac,
                                                       ransac_residual, ransac_trials, ransac_min_samples,
                                                       init_a, init_xc, init_yc))

        return results
