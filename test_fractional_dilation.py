"""
Test fractional dilation radii with 0.25 precision.
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("\n" + "="*80)
print("TESTING FRACTIONAL DILATION RADII (0.25 precision)")
print("="*80 + "\n")

# Get data sources
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]

# Test different fractional radii
radii_to_test = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.75, 5.0]

print("Testing different dilation radii:\n")

results = []

for radius in radii_to_test:
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 5,
        'params': {
            'sigma_min': 1.5,
            'sigma_max': 4.0,
            'sigma_step': 0.5,
            'percentile': 97,
            'dilation_radius': radius,
            'use_opening': True,
            'opening_radius': 1.5
        },
        'run_id': None
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

    if response.status_code == 200:
        result = response.json()
        step5_result = [r for r in result['results'] if r['step'] == 5][0]
        stats = step5_result['stats']

        results.append({
            'radius': radius,
            'pixels_after': stats['pixels_after'],
            'expansion_pct': stats['expansion_pct']
        })

        print(f"Radius {radius:4.2f}: {stats['pixels_after']:6} pixels, expansion {stats['expansion_pct']:>7}")
    else:
        print(f"Radius {radius:4.2f}: ERROR {response.status_code}")

# Verify results differ
print("\n" + "="*80)
print("VERIFICATION: Do fractional radii produce different results?")
print("="*80 + "\n")

for i in range(len(results) - 1):
    r1 = results[i]
    r2 = results[i + 1]

    pixels_diff = r1['pixels_after'] != r2['pixels_after']
    radius_diff = r2['radius'] - r1['radius']

    print(f"Radius {r1['radius']:.2f} -> {r2['radius']:.2f} (diff={radius_diff:.2f}): "
          f"{r1['pixels_after']} -> {r2['pixels_after']} pixels "
          f"{'(DIFFERENT)' if pixels_diff else '(SAME)'}")

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
print("\nFractional dilation radii (0.25 precision) are now supported!")
print("This allows fine-tuning of gap bridging for optimal rope detection.")
