"""
Test step 4 specifically with console logging.
"""
from playwright.sync_api import sync_playwright
import time

print("Testing Step 4 with console logging")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()

    # Capture console messages
    console_messages = []
    page.on("console", lambda msg: console_messages.append(f"[{msg.type}] {msg.text}"))

    page.goto("http://localhost:5000/pipeline")
    page.wait_for_load_state("networkidle")
    time.sleep(2)

    # Create new run
    page.locator("#new-run-btn").click()
    time.sleep(2)

    # Run step 4
    print("\nRunning step 4...")
    step4_btn = page.locator('[data-step="4"] .btn-run-step')
    step4_btn.click()

    page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
    time.sleep(3)

    # Check for image
    step4_img = page.locator('[data-step="4"] img')
    print(f"Step 4 images found: {step4_img.count()}")

    # Print console messages
    print("\n" + "="*80)
    print("CONSOLE MESSAGES:")
    print("="*80)
    for msg in console_messages:
        print(msg)

    time.sleep(5)
    browser.close()
