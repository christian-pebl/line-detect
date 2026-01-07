"""
Test the new multi-scale Frangi filtering pipeline.

Tests:
1. Step 3: Multi-scale Frangi with range of sigmas
2. Step 4: Binary threshold with selective scale merging
3. Verify different scale selections produce different results
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("\n" + "="*80)
print("TESTING MULTI-SCALE FRANGI PIPELINE")
print("="*80 + "\n")

# Get data sources
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]

# Test 1: Run Step 3 with multi-scale parameters
print("="*80)
print("TEST 1: Multi-Scale Frangi Filter (sigma = 1.5 to 4.0, step=0.5)")
print("="*80)

payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 3,
    'params': {
        'sigma_min': 1.5,
        'sigma_max': 4.0,
        'sigma_step': 0.5
    },
    'run_id': None
}

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

if response.status_code == 200:
    result = response.json()
    step3_result = [r for r in result['results'] if r['step'] == 3][0]
    stats = step3_result['stats']

    print(f"  Sigma range: {stats['sigma_range']}")
    print(f"  Sigma step: {stats['sigma_step']}")
    print(f"  Number of scales: {stats['num_scales']}")
    print(f"  Scales computed: {stats['scales']}")
    print(f"  Response range: {stats['response_range']}")
    print(f"  Mean response: {stats['mean_response']}")

    run_id = result['run_id']
else:
    print(f"  ERROR: {response.status_code}")
    exit(1)

# Test 2: Run Step 4 with different scale selections
print("\n" + "="*80)
print("TEST 2: Multi-Scale Binary Threshold with Different Scale Selections")
print("="*80)

scale_configs = [
    {'name': 'All scales', 'sigmas': None},
    {'name': 'Fine scales only (1.5, 2.0)', 'sigmas': '1.5,2.0'},
    {'name': 'Medium scales (2.5, 3.0)', 'sigmas': '2.5,3.0'},
    {'name': 'Coarse scales (3.5, 4.0)', 'sigmas': '3.5,4.0'},
    {'name': 'Single scale (2.5)', 'sigmas': '2.5'},
]

results = []

for config in scale_configs:
    print(f"\n{config['name']}:")

    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 4,
        'params': {
            'sigma_min': 1.5,
            'sigma_max': 4.0,
            'sigma_step': 0.5,
            'percentile': 97,
            'selected_sigmas': config['sigmas']
        },
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

    if response.status_code == 200:
        result = response.json()
        step4_result = [r for r in result['results'] if r['step'] == 4][0]
        stats = step4_result['stats']

        results.append({
            'name': config['name'],
            'sigmas': config['sigmas'],
            'stats': stats
        })

        print(f"  Scales merged: {stats['scales_merged']}")
        print(f"  Sigma values: {stats['sigma_values']}")
        print(f"  Active pixels: {stats['active_pixels']}")
        print(f"  Coverage: {stats['coverage_pct']}")
    else:
        print(f"  ERROR: {response.status_code}")

# Verification: Compare results
print("\n" + "="*80)
print("VERIFICATION: Are results different when using different scales?")
print("="*80)

for i in range(len(results) - 1):
    r1 = results[i]
    r2 = results[i + 1]

    pixels_diff = r1['stats']['active_pixels'] != r2['stats']['active_pixels']
    scales_diff = r1['stats']['scales_merged'] != r2['stats']['scales_merged']

    print(f"\n{r1['name']} vs {r2['name']}:")
    print(f"  Active pixels: {r1['stats']['active_pixels']} vs {r2['stats']['active_pixels']}")
    print(f"  Scales merged: {r1['stats']['scales_merged']} vs {r2['stats']['scales_merged']}")
    print(f"  Result: {'DIFFERENT' if pixels_diff or scales_diff else 'SAME'}")

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
print("\nKey Benefits of Multi-Scale Frangi:")
print("  - Detects ropes at different widths (1.5px to 4.0px)")
print("  - User can select which scales to merge")
print("  - Produces more complete rope detection")
print("  - Fills gaps by combining responses from multiple scales")
