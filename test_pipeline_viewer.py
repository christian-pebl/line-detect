"""
Comprehensive test of the pipeline viewer UI.
Tests all steps and parameter changes.
"""
from playwright.sync_api import sync_playwright
import time

def test_pipeline_viewer():
    print("="*80)
    print("TESTING PIPELINE VIEWER - COMPREHENSIVE TEST")
    print("="*80)

    with sync_playwright() as p:
        # Launch browser
        print("\n1. Launching browser...")
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        page.set_viewport_size({"width": 1920, "height": 1080})

        # Navigate to pipeline page
        print("2. Navigating to pipeline page...")
        page.goto("http://localhost:5000/pipeline")
        page.wait_for_load_state("networkidle")
        time.sleep(2)

        # Create new run
        print("3. Creating new run...")
        new_run_btn = page.locator("#new-run-btn")
        new_run_btn.click()
        time.sleep(2)

        # Test Step 1: Raw Data
        print("\n" + "="*80)
        print("STEP 1: RAW POLAR DATA")
        print("="*80)
        step1_btn = page.locator('[data-step="1"] .btn-run-step')
        print("4. Running Step 1...")
        step1_btn.click()

        # Wait for loading to complete
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(2)

        # Verify step 1 image appeared
        step1_img = page.locator('[data-step="1"] img')
        if step1_img.count() > 0:
            print("   [PASS] Step 1 image generated successfully")
        else:
            print("   [FAIL] Step 1 FAILED - no image found")

        # Test Step 1.5: Angular Reordering (First Run)
        print("\n" + "="*80)
        print("STEP 1.5: ANGULAR REORDERING (FIRST RUN)")
        print("="*80)
        step1_5_btn = page.locator('[data-step="1.5"] .btn-run-step')

        # Check default values
        blind_start_input = page.locator('[data-step="1.5"] [data-param="blind_start_deg"]')
        blind_end_input = page.locator('[data-step="1.5"] [data-param="blind_end_deg"]')

        print(f"5. Default blind_start: {blind_start_input.input_value()}")
        print(f"   Default blind_end: {blind_end_input.input_value()}")

        print("6. Running Step 1.5 with defaults (260-320)...")
        step1_5_btn.click()
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(2)

        # Verify step 1.5 image
        step1_5_img = page.locator('[data-step="1.5"] img')
        if step1_5_img.count() > 0:
            print("   [OK] Step 1.5 image generated successfully")
            first_img_src = step1_5_img.get_attribute("src")
            print(f"   Image source (first 100 chars): {first_img_src[:100]}...")
            print(f"   Image length: {len(first_img_src)}")
        else:
            print("   [X] Step 1.5 FAILED - no image found")
            first_img_src = None

        # Test changing parameters and re-running
        print("\n" + "="*80)
        print("STEP 1.5: PARAMETER CHANGE TEST")
        print("="*80)

        print("7. Disabling auto-detect and changing blind spot range to 280-300...")
        # IMPORTANT: Uncheck auto-detect so manual parameters are used
        auto_detect_checkbox = page.locator('[data-step="1.5"] [data-param="auto_detect_blind_spot"]')
        auto_detect_checkbox.uncheck()

        blind_start_input.fill("280")
        blind_end_input.fill("300")

        print(f"   New blind_start: {blind_start_input.input_value()}")
        print(f"   New blind_end: {blind_end_input.input_value()}")

        print("8. Re-running Step 1.5 with new values...")
        step1_5_btn.click()
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(2)

        # Verify image updated
        if step1_5_img.count() > 0:
            second_img_src = step1_5_img.get_attribute("src")
            print(f"   Image source (first 100 chars): {second_img_src[:100]}...")
            print(f"   Image length: {len(second_img_src)}")

            if first_img_src and len(second_img_src) != len(first_img_src):
                print(f"   [OK] Step 1.5 image UPDATED! Length changed from {len(first_img_src)} to {len(second_img_src)}")
            elif first_img_src and second_img_src != first_img_src:
                print("   [OK] Step 1.5 image UPDATED with new parameters!")
            elif first_img_src:
                print("   [X] WARNING: Image did not change (identical)")
            else:
                print("   [OK] Step 1.5 image generated")
        else:
            print("   [X] Step 1.5 FAILED on re-run")

        # Test Step 2: Gap Filling
        print("\n" + "="*80)
        print("STEP 2: GAP FILLING")
        print("="*80)
        step2_btn = page.locator('[data-step="2"] .btn-run-step')
        print("9. Running Step 2...")
        step2_btn.click()
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(2)

        step2_img = page.locator('[data-step="2"] img')
        if step2_img.count() > 0:
            print("   [OK] Step 2 image generated successfully")
        else:
            print("   [X] Step 2 FAILED - no image found")

        # Test Step 3: Frangi Filter
        print("\n" + "="*80)
        print("STEP 3: FRANGI RIDGE FILTER")
        print("="*80)
        step3_btn = page.locator('[data-step="3"] .btn-run-step')

        # Check sigma value
        sigma_input = page.locator('[data-step="3"] [data-param="sigma"]')
        print(f"10. Sigma value: {sigma_input.input_value()}")

        print("11. Running Step 3...")
        step3_btn.click()
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(2)

        step3_img = page.locator('[data-step="3"] img')
        if step3_img.count() > 0:
            print("    [OK] Step 3 image generated successfully")
        else:
            print("    [X] Step 3 FAILED - no image found")

        # Test Step 4: Binary Threshold
        print("\n" + "="*80)
        print("STEP 4: BINARY THRESHOLD")
        print("="*80)
        step4_btn = page.locator('[data-step="4"] .btn-run-step')

        # Check percentile value
        percentile_select = page.locator('[data-step="4"] [data-param="percentile"]')
        print(f"12. Percentile value: {percentile_select.input_value()}")

        print("13. Running Step 4...")
        step4_btn.click()
        page.wait_for_selector(".loading-overlay", state="hidden", timeout=30000)
        time.sleep(3)  # Give more time for image to render

        # Try multiple selectors to debug
        step4_container = page.locator('[data-step="4"]')
        print(f"    Step 4 container found: {step4_container.count() > 0}")

        step4_img = page.locator('[data-step="4"] img')
        print(f"    Step 4 images found: {step4_img.count()}")

        # Check if image is in the image container
        step4_img_alt = page.locator('[data-step="4"] .step-image-container img')
        print(f"    Step 4 images in container: {step4_img_alt.count()}")

        if step4_img.count() > 0 or step4_img_alt.count() > 0:
            print("    [OK] Step 4 image generated successfully")
        else:
            print("    [X] Step 4 FAILED - no image found")
            # Debug: print more HTML content
            html_content = step4_container.inner_html()
            print(f"    Step 4 HTML (first 2000 chars): {html_content[:2000]}")

            # Try waiting longer and checking again
            print("    Waiting 5 more seconds and rechecking...")
            time.sleep(5)
            step4_img_retry = page.locator('[data-step="4"] img')
            if step4_img_retry.count() > 0:
                print("    [OK] Step 4 image appeared after additional wait!")
            else:
                print("    [X] Step 4 image still not found after additional wait")

        # Summary
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)

        # Check if step4_img_retry exists (from the retry attempt)
        try:
            step4_success = step4_img.count() > 0 or step4_img_alt.count() > 0 or step4_img_retry.count() > 0
        except:
            step4_success = step4_img.count() > 0 or step4_img_alt.count() > 0

        results = {
            "Step 1": step1_img.count() > 0,
            "Step 1.5 (first run)": first_img_src is not None,
            "Step 1.5 (param change)": (second_img_src is not None and first_img_src is not None and
                                       len(second_img_src) != len(first_img_src)),
            "Step 2": step2_img.count() > 0,
            "Step 3": step3_img.count() > 0,
            "Step 4": step4_success,
        }

        for test_name, passed in results.items():
            status = "[PASS]" if passed else "[FAIL]"
            print(f"  {status}: {test_name}")

        total_passed = sum(results.values())
        total_tests = len(results)
        print(f"\nTotal: {total_passed}/{total_tests} tests passed")

        # Keep browser open for inspection
        print("\n" + "="*80)
        print("Test complete! Browser will close in 10 seconds...")
        print("Check the pipeline page to verify all images are displayed correctly.")
        print("="*80)
        time.sleep(10)

        browser.close()

        return total_passed == total_tests

if __name__ == "__main__":
    try:
        success = test_pipeline_viewer()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[X] TEST FAILED WITH ERROR:")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)
