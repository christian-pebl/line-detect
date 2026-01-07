"""
Test the new morphological pipeline in the browser UI.

Tests:
1. Load pipeline page
2. Select data source
3. Create new run
4. Run each step up to Step 6
5. Verify new Step 5 (Isotropic Dilation) UI and parameters
6. Verify new Step 6 (Blob Filtering) UI and parameters
7. Verify Step 7 has been removed
"""
from playwright.sync_api import sync_playwright, expect
import time

def test_morphological_pipeline():
    with sync_playwright() as p:
        # Launch browser
        browser = p.chromium.launch(headless=False, slow_mo=500)
        page = browser.new_page()

        # Enable console logging
        page.on("console", lambda msg: print(f"[BROWSER {msg.type}] {msg.text}"))

        print("\n" + "="*80)
        print("TESTING MORPHOLOGICAL PIPELINE UI")
        print("="*80 + "\n")

        # Navigate to pipeline page
        print("1. Loading pipeline page...")
        page.goto("http://localhost:5000/pipeline")
        page.wait_for_selector("#data-source-select", timeout=10000)
        print("   [OK] Pipeline page loaded\n")

        # Wait for data sources to load
        print("2. Waiting for data sources...")
        page.wait_for_function(
            "document.querySelector('#data-source-select option:not([value=\"\"])') !== null",
            timeout=10000
        )
        print("   [OK]Data sources loaded\n")

        # Select first data source
        print("3. Selecting data source...")
        page.select_option("#data-source-select", index=1)
        time.sleep(0.5)
        print("   [OK]Data source selected\n")

        # Click New Run
        print("4. Creating new run...")
        page.click("#new-run-btn")
        page.wait_for_selector(".pipeline-step", timeout=5000)
        print("   [OK]New run created\n")

        # Test Step 1
        print("5. Running Step 1 (Raw Data)...")
        step1 = page.locator('.pipeline-step[data-step="1"]')
        step1.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="1"] img', timeout=15000)
        print("   [OK]Step 1 complete\n")

        # Test Step 1.5
        print("6. Running Step 1.5 (Angular Reordering)...")
        step1_5 = page.locator('.pipeline-step[data-step="1.5"]')
        step1_5.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="1.5"] img', timeout=15000)
        print("   [OK]Step 1.5 complete\n")

        # Test Step 2
        print("7. Running Step 2 (Gap Filling)...")
        step2 = page.locator('.pipeline-step[data-step="2"]')
        step2.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="2"] img', timeout=15000)
        print("   [OK]Step 2 complete\n")

        # Test Step 3
        print("8. Running Step 3 (Frangi Filter)...")
        step3 = page.locator('.pipeline-step[data-step="3"]')
        step3.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="3"] img', timeout=15000)
        print("   [OK]Step 3 complete\n")

        # Test Step 4
        print("9. Running Step 4 (Binary Threshold)...")
        step4 = page.locator('.pipeline-step[data-step="4"]')
        step4.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="4"] img', timeout=15000)
        print("   [OK]Step 4 complete\n")

        # Test NEW Step 5 (Isotropic Dilation)
        print("10. Testing NEW Step 5 (Isotropic Dilation)...")
        step5 = page.locator('.pipeline-step[data-step="5"]')

        # Verify Step 5 title
        step5_title = step5.locator('.step-title').text_content()
        assert "Isotropic Dilation" in step5_title, f"Expected 'Isotropic Dilation', got '{step5_title}'"
        print(f"    Title: {step5_title}")

        # Verify Step 5 parameters exist
        dilation_radius = step5.locator('input[data-param="dilation_radius"]')
        assert dilation_radius.is_visible(), "Dilation radius input should exist"
        print(f"    Dilation radius: {dilation_radius.input_value()}")

        use_opening = step5.locator('input[data-param="use_opening"]')
        assert use_opening.is_visible(), "Use opening checkbox should exist"
        print(f"    Use opening: {use_opening.is_checked()}")

        opening_radius = step5.locator('input[data-param="opening_radius"]')
        assert opening_radius.is_visible(), "Opening radius input should exist"
        print(f"    Opening radius: {opening_radius.input_value()}")

        # Run Step 5
        step5.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="5"] img', timeout=15000)
        print("   [OK]Step 5 complete\n")

        # Verify Step 5 stats
        step5_stats = step5.locator('.step-stats').text_content()
        print(f"   Step 5 Stats:\n{step5_stats}\n")

        # Test NEW Step 6 (Blob Filtering)
        print("11. Testing NEW Step 6 (Blob Filtering)...")
        step6 = page.locator('.pipeline-step[data-step="6"]')

        # Verify Step 6 title
        step6_title = step6.locator('.step-title').text_content()
        assert "Blob Removal" in step6_title or "Blob Filtering" in step6_title, \
            f"Expected 'Blob Removal/Filtering', got '{step6_title}'"
        print(f"    Title: {step6_title}")

        # Verify Step 6 parameters exist
        filter_method = step6.locator('select[data-param="filter_method"]')
        assert filter_method.is_visible(), "Filter method select should exist"
        print(f"    Filter method: {filter_method.input_value()}")

        keep_top_n = step6.locator('input[data-param="keep_top_n"]')
        assert keep_top_n.is_visible(), "Keep top N input should exist"
        print(f"    Keep top N: {keep_top_n.input_value()}")

        min_size = step6.locator('input[data-param="min_size"]')
        assert min_size.is_visible(), "Min size input should exist"
        print(f"    Min size: {min_size.input_value()}")

        # Run Step 6
        step6.locator('button.btn-run-step').click()
        page.wait_for_selector('.pipeline-step[data-step="6"] img', timeout=15000)
        print("   [OK]Step 6 complete\n")

        # Verify Step 6 stats
        step6_stats = step6.locator('.step-stats').text_content()
        print(f"   Step 6 Stats:\n{step6_stats}\n")

        # Verify Step 7 has been REMOVED
        print("12. Verifying Step 7 removal...")
        step7_exists = page.locator('.pipeline-step[data-step="7"]').count() > 0
        assert not step7_exists, "Step 7 should not exist in the new morphological pipeline"
        print("   [OK]Step 7 correctly removed\n")

        print("="*80)
        print("ALL TESTS PASSED!")
        print("="*80)
        print("\nMorphological Pipeline Summary:")
        print("  - Step 5: Isotropic Dilation - bridges gaps with disk kernel")
        print("  - Step 6: Blob Filtering - CCA-based noise removal")
        print("  - Step 7: Removed (no longer needed)")
        print("\nPipeline is working correctly!")

        # Keep browser open for inspection
        print("\nBrowser will close in 10 seconds...")
        time.sleep(10)

        browser.close()

if __name__ == "__main__":
    test_morphological_pipeline()
