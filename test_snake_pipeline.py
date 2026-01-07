"""
Test the complete snake-based pipeline (Steps 1-7).
"""
import requests
import json

BASE_URL = "http://localhost:5000"

# Get data sources
print("Getting data sources...")
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]
print(f"Using: {first_source['name']}\n")

# Run complete pipeline up to step 7
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 7,
    'params': {
        # Step 3
        'sigma': 2.5,
        # Step 4
        'percentile': 97,
        # Step 5
        'distance_type': 'L2',
        'invert_distance': True,
        # Step 6
        'alpha': 0.5,
        'beta': 5.0,
        'max_vertical_jump': 10,
        'num_paths': 1,
        'data_weight': 1.0,
        # Step 7
        'enable_refinement': True,
        'window_size': 7,
        'gaussian_sigma': 1.5
    },
    'run_id': None
}

print("Running complete snake pipeline (Steps 1-7)...")
print("This may take a moment...\n")
response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!\n")
    print(f"Total steps completed: {len(result.get('results', []))}\n")

    # Print results for each step
    for res in result['results']:
        print(f"{'='*80}")
        print(f"STEP {res['step']}: {res['title']}")
        print(f"{'='*80}")
        print(f"Has image: {res.get('image') is not None}")
        if 'stats' in res:
            print("Stats:")
            for key, value in res['stats'].items():
                print(f"  - {key}: {value}")
        print()

    # Highlight snake detection results
    step6_results = [r for r in result['results'] if r['step'] == 6]
    if step6_results:
        step6 = step6_results[0]
        print("\n" + "="*80)
        print("SNAKE DETECTION (STEP 6) - KEY RESULTS")
        print("="*80)
        print(f"Paths detected: {step6['stats']['paths_detected']}")
        print(f"Alpha (continuity): {step6['stats']['alpha']}")
        print(f"Beta (stiffness): {step6['stats']['beta']}")
        print(f"Max jump constraint: {step6['stats']['max_jump']} pixels")
        print(f"Average path length: {step6['stats']['avg_path_length']}")

    # Highlight refinement results
    step7_results = [r for r in result['results'] if r['step'] == 7]
    if step7_results:
        step7 = step7_results[0]
        print("\n" + "="*80)
        print("SUB-PIXEL REFINEMENT (STEP 7) - KEY RESULTS")
        print("="*80)
        print(f"Paths refined: {step7['stats']['paths_refined']}")
        print(f"Refinement enabled: {step7['stats']['refinement_enabled']}")
        print(f"Window size: {step7['stats']['window_size']} pixels")
        print(f"Gaussian sigma: {step7['stats']['gaussian_sigma']}")
        print(f"Average points per path: {step7['stats']['avg_points_per_path']}")

    print("\n" + "="*80)
    print("SNAKE PIPELINE COMPLETE!")
    print("="*80)
    print("The mussel rope path has been detected and refined to sub-pixel accuracy.")
    print("Check the pipeline viewer to see the results visually.")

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
