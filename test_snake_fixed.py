"""
Test the snake pipeline with NEW FIXED defaults.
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

# Run complete pipeline up to step 7 with NEW DEFAULTS
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 7,
    'params': {
        # Step 3
        'sigma': 2.5,
        # Step 4
        'percentile': 97,
        # Step 5 - NEW: Don't invert!
        'distance_type': 'L2',
        'invert_distance': False,
        # Step 6 - NEW: Lower beta, higher data_weight, higher max_jump
        'alpha': 0.5,
        'beta': 0.5,
        'max_vertical_jump': 20,
        'num_paths': 1,
        'data_weight': 5.0,
        # Step 7
        'enable_refinement': True,
        'window_size': 7,
        'gaussian_sigma': 1.5
    },
    'run_id': None
}

print("Running snake pipeline with FIXED parameters...")
print("\nKEY FIXES:")
print("  - Step 5: invert_distance = False (rope is already LOW cost)")
print("  - Step 6: beta = 0.5 (was 5.0 - much more flexible)")
print("  - Step 6: data_weight = 5.0 (was 1.0 - data dominates)")
print("  - Step 6: max_vertical_jump = 20 (was 10 - allows steeper curves)")
print()

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!\n")

    # Print key step results
    step5_results = [r for r in result['results'] if r['step'] == 5]
    if step5_results:
        step5 = step5_results[0]
        print("STEP 5: Distance Transform")
        print(f"  Distance type: {step5['stats']['distance_type']}")
        print(f"  Inverted: {step5['stats']['inverted']} (FIXED: now False)")
        print(f"  Min distance: {step5['stats']['min_distance']} (rope - LOW cost)")
        print(f"  Max distance: {step5['stats']['max_distance']} (empty - HIGH cost)")
        print()

    step6_results = [r for r in result['results'] if r['step'] == 6]
    if step6_results:
        step6 = step6_results[0]
        print("STEP 6: Snake Detection (FIXED PARAMETERS)")
        print(f"  Paths detected: {step6['stats']['paths_detected']}")
        print(f"  Alpha: {step6['stats']['alpha']}")
        print(f"  Beta: {step6['stats']['beta']} (FIXED: was 5.0)")
        print(f"  Max jump: {step6['stats']['max_jump']} (FIXED: was 10)")
        print(f"  Path length: {step6['stats']['avg_path_length']}")
        print()

    step7_results = [r for r in result['results'] if r['step'] == 7]
    if step7_results:
        step7 = step7_results[0]
        print("STEP 7: Sub-pixel Refinement")
        print(f"  Paths refined: {step7['stats']['paths_refined']}")
        print(f"  Points per path: {step7['stats']['avg_points_per_path']}")
        print()

    print("="*80)
    print("FIXES APPLIED SUCCESSFULLY!")
    print("="*80)
    print("The snake should now follow the curved rope pattern instead of going straight.")
    print("Check the pipeline viewer to verify the path follows the curve!")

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
