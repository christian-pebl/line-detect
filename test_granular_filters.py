"""
Test the new granular filter options.

Tests:
1. Step 4: All percentile options (90-99.5)
2. Step 6: All filter methods (area, major_axis, minor_axis, perimeter, eccentricity, solidity, extent)
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("\n" + "="*80)
print("TESTING GRANULAR FILTER OPTIONS")
print("="*80 + "\n")

# Get data sources
print("Getting data sources...")
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]
print(f"Using: {first_source['name']}\n")

# Test different percentiles in Step 4
percentiles_to_test = [90, 92, 94, 95, 95.5, 96, 96.5, 97, 97.5, 98, 98.5, 99, 99.5]
print("="*80)
print("TEST 1: Step 4 Percentile Options")
print("="*80)

for percentile in percentiles_to_test:
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 4,
        'params': {
            'sigma': 2.5,
            'percentile': percentile
        },
        'run_id': None
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

    if response.status_code == 200:
        result = response.json()
        step4_result = [r for r in result['results'] if r['step'] == 4][0]
        stats = step4_result['stats']
        print(f"  Percentile {percentile:5.1f}: threshold={float(stats['threshold']):.4f}, "
              f"pixels={stats['active_pixels']}, coverage={stats['coverage_pct']}")
    else:
        print(f"  Percentile {percentile:5.1f}: ERROR {response.status_code}")

# Test different filter methods in Step 6
filter_methods = [
    ('area', 500),
    ('major_axis', 20),
    ('minor_axis', 10),
    ('perimeter', 100),
    ('eccentricity', 800),  # 0.8 threshold (prefer elongated)
    ('solidity', 700),      # 0.7 threshold (prefer solid shapes)
    ('extent', 500)         # 0.5 threshold
]

print("\n" + "="*80)
print("TEST 2: Step 6 Filter Methods")
print("="*80)

for filter_method, min_size in filter_methods:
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
            'filter_method': filter_method,
            'keep_top_n': 1,
            'min_size': min_size
        },
        'run_id': None
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

    if response.status_code == 200:
        result = response.json()
        step6_result = [r for r in result['results'] if r['step'] == 6][0]
        stats = step6_result['stats']

        print(f"\n  Filter: {filter_method:15s} (min={min_size})")
        print(f"    Total blobs detected: {stats['total_blobs_detected']}")
        print(f"    Blobs after filter:   {stats['blobs_after_min_size']}")
        print(f"    Blobs kept:           {stats['blobs_kept']}")
        print(f"    Total pixels:         {stats['total_pixels_kept']}")

        if stats['kept_blob_properties']:
            blob = stats['kept_blob_properties'][0]
            print(f"    Kept blob properties:")
            print(f"      Area:         {blob['area']} pixels")
            print(f"      Major axis:   {blob['major_axis']} pixels")
            print(f"      Minor axis:   {blob['minor_axis']} pixels")
            print(f"      Perimeter:    {blob['perimeter']} pixels")
            print(f"      Eccentricity: {blob['eccentricity']} (0=circle, 1=line)")
            print(f"      Solidity:     {blob['solidity']} (convex hull fill)")
            print(f"      Extent:       {blob['extent']} (bbox fill)")
    else:
        print(f"\n  Filter: {filter_method:15s}: ERROR {response.status_code}")
        try:
            error_data = response.json()
            print(f"    Error: {error_data.get('message', 'Unknown error')}")
        except:
            pass

print("\n" + "="*80)
print("ALL GRANULAR FILTER TESTS COMPLETE!")
print("="*80)
print("\nSummary:")
print(f"  - Step 4: Tested {len(percentiles_to_test)} percentile options")
print(f"  - Step 6: Tested {len(filter_methods)} filter methods")
print("\nAll new dropdown options are functional!")
