"""
Test step 5 noise removal.
"""
import requests
import json

BASE_URL = "http://localhost:5000"

# Get data sources
print("Getting data sources...")
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]
print(f"Using: {first_source['name']}")

# Run up to step 5
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 5,
    'params': {
        'sigma': 2.5,
        'percentile': 97,
        'closing_kernel': 3,
        'min_area': 100,
        'max_components': 3
    },
    'run_id': None
}

print("\nRunning pipeline up to step 5...")
response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!")
    print(f"\nResults count: {len(result.get('results', []))}")

    # Print all step results
    for res in result['results']:
        print(f"\nStep {res['step']}: {res['title']}")
        print(f"  Has image: {res.get('image') is not None}")
        if 'stats' in res:
            print(f"  Stats:")
            for key, value in res['stats'].items():
                print(f"    - {key}: {value}")

    # Check step 5 specifically
    step5_results = [r for r in result['results'] if r['step'] == 5]
    if step5_results:
        step5 = step5_results[0]
        print("\n" + "="*80)
        print("STEP 5 NOISE REMOVAL - DETAILED RESULTS")
        print("="*80)
        print(f"Components found: {step5['stats']['components_found']}")
        print(f"Components kept: {step5['stats']['components_kept']}")
        print(f"Pixels removed: {step5['stats']['pixels_removed']}")
        print(f"Removal percentage: {step5['stats']['removal_pct']}")
        print("\nNoise removal should have isolated the main curve structure!")
else:
    print("ERROR!")
    try:
        error_data = response.json()
        print("\nError message:")
        print(error_data.get('message', 'No message'))
        print("\nTraceback:")
        print(error_data.get('traceback', 'No traceback'))
    except:
        print("Could not parse error response")
        print(response.text[:1000])
