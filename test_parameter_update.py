"""
Test that changing Step 6 parameters produces different results.

This test verifies that:
1. Changing filter_method produces different blobs
2. Changing min_size affects which blobs are kept
3. The image data actually changes when parameters change
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("\n" + "="*80)
print("TESTING PARAMETER CHANGES IN STEP 6")
print("="*80 + "\n")

# Get data sources
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]

# Run Step 6 with different parameters and verify results differ
configs = [
    {'filter_method': 'area', 'min_size': 500, 'keep_top_n': 1},
    {'filter_method': 'area', 'min_size': 200, 'keep_top_n': 1},  # Lower threshold
    {'filter_method': 'eccentricity', 'min_size': 800, 'keep_top_n': 1},  # Different method
    {'filter_method': 'major_axis', 'min_size': 20, 'keep_top_n': 2},  # Keep 2 blobs
]

results = []

for i, config in enumerate(configs, 1):
    print(f"\nTest {i}: filter={config['filter_method']}, min_size={config['min_size']}, keep_top_n={config['keep_top_n']}")

    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 6,
        'params': {
            'sigma': 2.5,
            'percentile': 97,
            'dilation_radius': 5,
            'use_opening': True,
            'opening_radius': 2,
            **config
        },
        'run_id': None  # Force new run each time
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

    if response.status_code == 200:
        result = response.json()
        step6_result = [r for r in result['results'] if r['step'] == 6][0]
        stats = step6_result['stats']
        image_len = len(step6_result['image'])

        results.append({
            'config': config,
            'stats': stats,
            'image_len': image_len
        })

        print(f"  Total blobs detected: {stats['total_blobs_detected']}")
        print(f"  Blobs kept: {stats['blobs_kept']}")
        print(f"  Total pixels: {stats['total_pixels_kept']}")
        print(f"  Image data length: {image_len}")

        if stats['kept_blob_properties']:
            for j, blob in enumerate(stats['kept_blob_properties']):
                print(f"  Blob {j+1}: area={blob['area']}, eccentricity={blob['eccentricity']}")
    else:
        print(f"  ERROR: {response.status_code}")

# Verify results are different
print("\n" + "="*80)
print("VERIFICATION: Are results different?")
print("="*80)

for i in range(len(results) - 1):
    r1 = results[i]
    r2 = results[i + 1]

    # Check if image data is different
    image_diff = r1['image_len'] != r2['image_len']
    pixels_diff = r1['stats']['total_pixels_kept'] != r2['stats']['total_pixels_kept']
    blobs_diff = r1['stats']['blobs_kept'] != r2['stats']['blobs_kept']

    print(f"\nConfig {i+1} vs Config {i+2}:")
    print(f"  Image data different: {image_diff} ({r1['image_len']} vs {r2['image_len']})")
    print(f"  Pixels different: {pixels_diff} ({r1['stats']['total_pixels_kept']} vs {r2['stats']['total_pixels_kept']})")
    print(f"  Blobs kept different: {blobs_diff} ({r1['stats']['blobs_kept']} vs {r2['stats']['blobs_kept']})")

    if image_diff or pixels_diff or blobs_diff:
        print(f"  Result: DIFFERENT (parameters are working correctly)")
    else:
        print(f"  Result: SAME (possible issue!)")

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
print("\nIf all comparisons show 'DIFFERENT', then parameter changes are working correctly.")
print("The JavaScript fix ensures these different results are properly displayed in the UI.")
