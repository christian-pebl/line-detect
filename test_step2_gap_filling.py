"""
Test the new gap filling method.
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

# Run up to step 2
payload = {
    'npz_path': first_source['npz_path'],
    'jpg_path': first_source['jpg_path'],
    'step': 2,
    'params': {},
    'run_id': None
}

print("\nRunning pipeline up to step 2...")
response = requests.post(f"{BASE_URL}/api/pipeline/run", json=payload)

print("="*80)
print(f"Response Status: {response.status_code}")
print("="*80)

if response.status_code == 200:
    result = response.json()
    print("SUCCESS!")
    print(f"\nResults count: {len(result.get('results', []))}")

    # Find step 2 result
    for res in result['results']:
        if res['step'] == 2:
            print(f"\nStep 2 Result:")
            print(f"  Title: {res['title']}")
            print(f"  Has image: {res.get('image') is not None}")
            print(f"  Stats: {res.get('stats', {})}")

            # Check if method is correct
            method = res.get('stats', {}).get('method', '')
            if 'vertical strip' in method.lower():
                print(f"\n✓ Gap filling method updated to: {method}")
            else:
                print(f"\n✗ Warning: Method is still: {method}")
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
