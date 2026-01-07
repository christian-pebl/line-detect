"""
Test the pipeline API directly to see errors.
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("="*80)
print("TESTING PIPELINE API DIRECTLY")
print("="*80)

# Get data sources
print("\n1. Getting data sources...")
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
print(f"   Found {len(data['data_sources'])} data sources")

if data['data_sources']:
    first_source = data['data_sources'][0]
    print(f"   Using: {first_source['name']}")

    # Test Step 1
    print("\n2. Testing Step 1...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 1,
        'params': {},
        'run_id': None
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 1 succeeded")
        run_id = result['run_id']
        print(f"   Run ID: {run_id}")
    else:
        print(f"   [FAIL] Step 1 failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:\n{result['traceback']}")
        exit(1)

    # Test Step 1.5 with default params
    print("\n3. Testing Step 1.5 (defaults: 260-320)...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 1.5,
        'params': {
            'auto_detect_blind_spot': True,
            'blind_start_deg': 260,
            'blind_end_deg': 320
        },
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 1.5 succeeded")
        img_data_len = len(result['results'][1]['image']) if len(result['results']) > 1 else 0
        print(f"   Image data length: {img_data_len}")
    else:
        print(f"   [FAIL] Step 1.5 failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:\n{result['traceback']}")
        exit(1)

    # Test Step 1.5 with different params
    print("\n4. Testing Step 1.5 (changed: 280-300)...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 1.5,
        'params': {
            'auto_detect_blind_spot': False,  # Turn off auto-detect
            'blind_start_deg': 280,
            'blind_end_deg': 300
        },
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 1.5 (changed) succeeded")
        img_data_len = len(result['results'][1]['image']) if len(result['results']) > 1 else 0
        print(f"   Image data length: {img_data_len}")
    else:
        print(f"   [FAIL] Step 1.5 (changed) failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:\n{result['traceback']}")
        exit(1)

    # Test Step 2
    print("\n5. Testing Step 2...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 2,
        'params': {},
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 2 succeeded")
        print(f"   Results count: {len(result['results'])}")
    else:
        print(f"   [FAIL] Step 2 failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:")
            print(result['traceback'])
        exit(1)

    # Test Step 3
    print("\n6. Testing Step 3...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 3,
        'params': {'sigma': 3},
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 3 succeeded")
    else:
        print(f"   [FAIL] Step 3 failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:")
            print(result['traceback'])
        exit(1)

    # Test Step 4
    print("\n7. Testing Step 4...")
    payload = {
        'npz_path': first_source['npz_path'],
        'jpg_path': first_source['jpg_path'],
        'step': 4,
        'params': {'percentile': 97},
        'run_id': run_id
    }

    response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
    result = response.json()

    if result.get('status') == 'ok':
        print(f"   [OK] Step 4 succeeded")
        print(f"\n" + "="*80)
        print("ALL TESTS PASSED!")
        print("="*80)
    else:
        print(f"   [FAIL] Step 4 failed: {result.get('message')}")
        if 'traceback' in result:
            print(f"   Traceback:")
            print(result['traceback'])
        exit(1)
else:
    print("No data sources found!")
    exit(1)
