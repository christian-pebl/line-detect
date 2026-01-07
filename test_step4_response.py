"""
Test what step 4 actually returns.
"""
import requests
import json

BASE_URL = "http://localhost:5000"

# Get data sources
response = requests.get(f"{BASE_URL}/api/pipeline/data_sources")
data = response.json()
first_source = data['data_sources'][0]

# Run up to step 4
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 4,
    'params': {'percentile': 97},
    'run_id': None
}

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)
result = response.json()

print("="*80)
print("STEP 4 RESPONSE")
print("="*80)
print(json.dumps(result, indent=2, default=str)[:2000])  # First 2000 chars

if result.get('status') == 'ok':
    print("\n" + "="*80)
    print("RESULTS LIST")
    print("="*80)
    for i, res in enumerate(result['results']):
        print(f"\nResult {i}:")
        print(f"  Step: {res.get('step')}")
        print(f"  Title: {res.get('title')}")
        print(f"  Has image: {'image' in res}")
        if 'image' in res:
            print(f"  Image length: {len(res['image'])}")
        print(f"  Stats keys: {list(res.get('stats', {}).keys())}")
