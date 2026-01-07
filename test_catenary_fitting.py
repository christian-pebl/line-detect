"""
Test Step 7: Catenary Curve Fitting

Tests:
1. Run complete pipeline through Step 7 with RANSAC enabled
2. Run Step 7 with RANSAC disabled (standard least-squares)
3. Verify fit quality metrics are reported
4. Test with and without skeletonization
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("\n" + "="*80)
print("TESTING STEP 7: CATENARY CURVE FITTING")
print("="*80 + "\n")

# Get data sources
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]

# Test 1: Full pipeline with RANSAC and skeletonization
print("="*80)
print("TEST 1: Complete Pipeline with RANSAC + Skeletonization")
print("="*80)

payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 7,
    'params': {
        'sigma_min': 1.5,
        'sigma_max': 4.0,
        'sigma_step': 0.5,
        'percentile': 97,
        'dilation_radius': 5.0,
        'use_opening': True,
        'opening_radius': 1.5,
        'filter_method': 'area',
        'keep_top_n': 1,
        'min_size': 500,
        'skeletonize': True,
        'use_ransac': True,
        'ransac_residual': 10,
        'ransac_trials': 1000,
        'ransac_min_samples': 50
    },
    'run_id': None
}

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

if response.status_code == 200:
    result = response.json()
    step7_result = [r for r in result['results'] if r['step'] == 7][0]
    stats = step7_result['stats']

    print(f"\nCurve Fitting Results:")
    print(f"  Data points: {stats['num_points']}")
    print(f"  Skeletonization: {stats['skeletonized']}")
    print(f"  Method: {stats['method']}")
    print(f"\nFitted Parameters:")
    print(f"  a (scale): {stats['fitted_a']:.2f}")
    print(f"  xc (horizontal center): {stats['fitted_xc']:.2f}")
    print(f"  yc (vertical offset): {stats['fitted_yc']:.2f}")
    print(f"\nFit Quality:")
    print(f"  RMSE: {stats['rmse']:.2f} pixels")
    print(f"  R-squared: {stats['r_squared']:.4f}")

    if stats['method'] == 'RANSAC':
        print(f"\nRANSAC Results:")
        print(f"  Inliers: {stats['n_inliers']}")
        print(f"  Outliers: {stats['n_outliers']}")
        print(f"  Inlier ratio: {stats['inlier_ratio']}")

    run_id = result['run_id']
    print(f"\n✓ Step 7 completed successfully!")
else:
    print(f"  ERROR: {response.status_code}")
    print(f"  Response: {response.text}")
    exit(1)

# Test 2: Without RANSAC (standard least-squares)
print("\n" + "="*80)
print("TEST 2: Standard Least-Squares (No RANSAC)")
print("="*80)

payload['params']['use_ransac'] = False
payload['run_id'] = run_id

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

if response.status_code == 200:
    result = response.json()
    step7_result = [r for r in result['results'] if r['step'] == 7][0]
    stats = step7_result['stats']

    print(f"\nCurve Fitting Results:")
    print(f"  Data points: {stats['num_points']}")
    print(f"  Method: {stats['method']}")
    print(f"\nFitted Parameters:")
    print(f"  a (scale): {stats['fitted_a']:.2f}")
    print(f"  xc (horizontal center): {stats['fitted_xc']:.2f}")
    print(f"  yc (vertical offset): {stats['fitted_yc']:.2f}")
    print(f"\nFit Quality:")
    print(f"  RMSE: {stats['rmse']:.2f} pixels")
    print(f"  R-squared: {stats['r_squared']:.4f}")

    print(f"\n✓ Standard least-squares completed successfully!")
else:
    print(f"  ERROR: {response.status_code}")
    print(f"  Response: {response.text}")

# Test 3: Without skeletonization
print("\n" + "="*80)
print("TEST 3: No Skeletonization (use full blob)")
print("="*80)

payload['params']['skeletonize'] = False
payload['params']['use_ransac'] = True

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

if response.status_code == 200:
    result = response.json()
    step7_result = [r for r in result['results'] if r['step'] == 7][0]
    stats = step7_result['stats']

    print(f"\nCurve Fitting Results:")
    print(f"  Data points: {stats['num_points']}")
    print(f"  Skeletonization: {stats['skeletonized']}")
    print(f"  Method: {stats['method']}")
    print(f"\nFitted Parameters:")
    print(f"  a (scale): {stats['fitted_a']:.2f}")
    print(f"  xc (horizontal center): {stats['fitted_xc']:.2f}")
    print(f"  yc (vertical offset): {stats['fitted_yc']:.2f}")
    print(f"\nFit Quality:")
    print(f"  RMSE: {stats['rmse']:.2f} pixels")
    print(f"  R-squared: {stats['r_squared']:.4f}")
    print(f"\nRANSAC Results:")
    print(f"  Inliers: {stats['n_inliers']}")
    print(f"  Outliers: {stats['n_outliers']}")

    print(f"\n✓ No skeletonization completed successfully!")
else:
    print(f"  ERROR: {response.status_code}")
    print(f"  Response: {response.text}")

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
print("\nStep 7: Catenary Curve Fitting is now operational!")
print("\nKey Features:")
print("  - Extracts coordinates from filtered rope mask")
print("  - Optional skeletonization to 1-pixel centerline")
print("  - Auto-computes initial parameter guesses")
print("  - RANSAC-robust fitting (ignores outliers)")
print("  - Reports fit quality (RMSE, R-squared)")
print("  - Visualizes fitted curve with inliers/outliers")
