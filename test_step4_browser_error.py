"""
Test step 4 through browser to capture exact error.
"""
from playwright.sync_api import sync_playwright
import time
import json

print("Testing Step 4 browser error...")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()

    # Capture all network responses
    responses = []

    def handle_response(response):
        if '/api/pipeline' in response.url:
            print(f"Response: {response.url} - Status: {response.status}")
            responses.append({
                'url': response.url,
                'status': response.status
            })

    page.on('response', handle_response)

    # Capture console errors
    console_errors = []
    page.on('console', lambda msg: console_errors.append(f'[{msg.type}] {msg.text}') if msg.type == 'error' else None)

    # Navigate and create run
    page.goto("http://localhost:5000/pipeline")
    page.wait_for_load_state("networkidle")
    time.sleep(1)

    page.locator("#new-run-btn").click()
    time.sleep(1)

    # Run step 4
    print("\nRunning step 4...")
    step4_btn = page.locator('[data-step="4"] .btn-run-step')
    step4_btn.click()

    # Wait for response
    time.sleep(5)

    # Print captured responses
    print("\n" + "="*80)
    print("NETWORK RESPONSES SUMMARY:")
    print("="*80)
    for resp in responses:
        status_mark = "[OK]" if resp['status'] == 200 else "[ERROR]"
        print(f"{status_mark} {resp['status']} - {resp['url']}")

    # Print console errors
    print("\n" + "="*80)
    print("CONSOLE ERRORS:")
    print("="*80)
    for err in console_errors:
        print(err)

    time.sleep(3)
    browser.close()
