"""
Test step 4 directly via API to see full error.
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

# Simulate what the browser sends for step 4
# The browser collects ALL params from steps 1-4
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 4,
    'params': {
        # Step 1.5 params
        'reorder_axis': '1',
        'auto_detect_blind_spot': True,
        'blind_start_deg': 260,
        'blind_end_deg': 320,
        'range_start': 40,
        'range_end': 80,
        # Step 3 params
        'sigma': 3,
        # Step 4 params
        'percentile': '97'  # From select, this is a STRING
    },
    'run_id': None
}

print("\nSending request with payload:")
print(json.dumps(payload, indent=2, default=str))

response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("\n" + "="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!")
    print(f"Results count: {len(result.get('results', []))}")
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
