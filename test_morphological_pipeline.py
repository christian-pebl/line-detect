"""
Test the new morphological pipeline (Steps 1-6).

Pipeline:
- Step 1: Raw Data
- Step 1.5: Angular Reordering
- Step 2: Gap Filling
- Step 3: Frangi Filter (sigma=2.5)
- Step 4: Binary Threshold (97th percentile)
- Step 5: Isotropic Dilation (NEW - bridge gaps with disk kernel)
- Step 6: Blob Filtering (NEW - CCA filtering by area/length)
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

# Run complete morphological pipeline (Steps 1-6)
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 6,
    'params': {
        # Step 3: Frangi Filter
        'sigma': 2.5,
        # Step 4: Binary Threshold
        'percentile': 97,
        # Step 5: Isotropic Dilation (NEW)
        'dilation_radius': 5,
        'use_opening': True,
        'opening_radius': 2,
        # Step 6: Blob Filtering (NEW)
        'filter_method': 'area',
        'keep_top_n': 1,
        'min_size': 500
    },
    'run_id': None
}

print("Running morphological pipeline (Steps 1-6)...")
print("\nNEW PIPELINE:")
print("  Step 5: Isotropic Dilation - Bridge gaps with disk kernel")
print("  Step 6: Blob Filtering - Keep only main rope structure(s)")
print()

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!\n")

    # Print results for each step
    for step_result in result['results']:
        step_num = step_result['step']
        title = step_result['title']
        stats = step_result.get('stats', {})

        print(f"STEP {step_num}: {title}")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print()

    # Highlight Step 5 and 6 results
    step5_results = [r for r in result['results'] if r['step'] == 5]
    if step5_results:
        step5 = step5_results[0]
        print("="*80)
        print("STEP 5: ISOTROPIC DILATION RESULTS")
        print("="*80)
        print(f"  Dilation radius: {step5['stats']['dilation_radius']} pixels")
        print(f"  Opening applied: {step5['stats']['opening_applied']}")
        print(f"  Opening radius: {step5['stats']['opening_radius']} pixels")
        print(f"  Pixels before: {step5['stats']['pixels_before']}")
        print(f"  Pixels after: {step5['stats']['pixels_after']}")
        print(f"  Pixels added: {step5['stats']['pixels_added']}")
        print(f"  Expansion: {step5['stats']['expansion_pct']}")
        print()

    step6_results = [r for r in result['results'] if r['step'] == 6]
    if step6_results:
        step6 = step6_results[0]
        print("="*80)
        print("STEP 6: BLOB FILTERING RESULTS")
        print("="*80)
        print(f"  Total blobs detected: {step6['stats']['total_blobs_detected']}")
        print(f"  Blobs after min_size filter: {step6['stats']['blobs_after_min_size']}")
        print(f"  Blobs kept (top N): {step6['stats']['blobs_kept']}")
        print(f"  Filter method: {step6['stats']['filter_method']}")
        print(f"  Min size threshold: {step6['stats']['min_size_threshold']}")
        print(f"  Total pixels kept: {step6['stats']['total_pixels_kept']}")
        print("\n  Kept blob properties:")
        for i, blob in enumerate(step6['stats']['kept_blob_properties']):
            print(f"    Blob {i+1}:")
            print(f"      Area: {blob['area']} pixels")
            print(f"      Major axis: {blob['major_axis']} pixels")
            print(f"      Perimeter: {blob['perimeter']} pixels")
        print()

    print("="*80)
    print("MORPHOLOGICAL PIPELINE COMPLETE!")
    print("="*80)
    print("Check the pipeline viewer to see the results.")
    print("The final output should show the main rope structure with noise removed.")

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
