# Morphological Mussel Rope Detection Pipeline

## Overview
Simplified pipeline using classical morphological operations instead of snake-based detection. This approach uses isotropic dilation to bridge gaps, followed by connected component analysis to filter noise.

## Pipeline Steps (1-6)

### Steps 1-4 (Preprocessing - Unchanged)
1. **Raw Polar Data** - Load sonar data [1250 ranges × 720 angles]
2. **Angular Reordering** - Rotate to remove blind spot [1250 × 600]
3. **Gap Filling** - Fill gaps using vertical strip averaging
4. **Binary Threshold** - Create binary mask (97th percentile, sigma=2.5)

### Step 5: Isotropic Dilation (NEW)
**Purpose:** Bridge gaps between disconnected rope segments using morphological operations

**Algorithm:**
1. **Optional Opening** (default: enabled)
   - Removes small isolated noise pixels
   - Uses small disk kernel (radius=2)
   - Prevents noise from being amplified by dilation

2. **Isotropic Dilation**
   - Uses circular disk kernel (radius=5)
   - Expands white pixels equally in all directions
   - Bridges gaps between nearby rope segments
   - Creates continuous blob from fragmented detections

**Parameters (all tunable):**
- `dilation_radius` (1-20): Size of disk kernel for expansion [default: 5]
- `use_opening` (checkbox): Apply opening first to remove noise [default: True]
- `opening_radius` (1-10): Size of disk kernel for noise removal [default: 2]

**Output:** Dilated binary mask with connected rope structure

**Test Results:**
- Pixels before (after opening): 1,517
- Pixels after dilation: 11,206
- Expansion: 638.7%
- Successfully bridges gaps between rope segments

---

### Step 6: Length-Based Blob Removal (NEW)
**Purpose:** Filter connected components to keep only the main rope structure(s)

**Algorithm: Connected Components Analysis (CCA)**
1. Label all connected regions (connectivity=2, includes diagonals)
2. Measure properties of each blob:
   - **Area**: Total number of pixels
   - **Major Axis Length**: Longest diameter through centroid
   - **Perimeter**: Boundary length
3. Sort blobs by chosen property (descending)
4. Filter by minimum size threshold
5. Keep top N largest blobs

**Parameters (all tunable):**
- `filter_method` (dropdown): Which property to use for filtering [default: area]
  - **Area** - Total pixels (good for large solid structures)
  - **Major Axis** - Longest dimension (good for elongated ropes)
  - **Perimeter** - Boundary length (good for long thin structures)
- `keep_top_n` (1-10): Number of largest blobs to keep [default: 1]
- `min_size` (0-10000): Minimum blob size to consider [default: 500]

**Output:** Filtered mask overlaid on original sonar data (green overlay)

**Test Results:**
- Total blobs detected: 54
- Blobs passing min_size filter (≥500): 2
- Blobs kept (top 1): 1
- Final blob properties:
  - Area: 700 pixels
  - Major axis: 45.7 pixels
  - Perimeter: 155.8 pixels

---

## Comparison: Morphological vs Snake Approach

| Feature | Snake (OLD) | Morphological (NEW) |
|---------|-------------|---------------------|
| Complexity | High (DP solver, cost functions) | Low (standard CV operations) |
| Tunable Parameters | 5 (alpha, beta, max_jump, num_paths, data_weight) | 6 (dilation/opening radii, filter method, keep_top_n, min_size) |
| Parameter Interpretability | Physics-based (stiffness, continuity) | Geometric (kernel sizes, blob sizes) |
| Handles Gaps | Via distance transform | Via isotropic dilation |
| Output Type | Path/curve coordinates | Binary mask (blob) |
| Speed | Slower (DP iterations) | Faster (morphological ops) |
| Sub-pixel accuracy | Yes (Step 7 refinement) | No (pixel-level only) |
| Deterministic | Yes | Yes |

---

## Advantages of Morphological Approach

✅ **Simpler** - Uses well-understood morphological operations
✅ **Faster** - No iterative optimization
✅ **More intuitive parameters** - Kernel radii are geometric, not physics-based
✅ **Robust to fragmentation** - Dilation bridges gaps automatically
✅ **Flexible filtering** - Can filter by area, length, or perimeter
✅ **Direct blob output** - Binary mask ready for further analysis

---

## Parameter Tuning Guide

### If the rope is too fragmented:
- **Increase `dilation_radius`** (try 7-10) to bridge larger gaps
- **Decrease `min_size`** (try 200-300) to keep smaller fragments
- **Increase `keep_top_n`** (try 2-3) to keep multiple pieces

### If too much noise remains:
- **Increase `opening_radius`** (try 3-5) to remove larger noise
- **Increase `min_size`** (try 1000-2000) to filter small blobs
- **Use `major_axis` filter method** instead of area to prefer elongated structures

### If the rope is too thick/bloated:
- **Decrease `dilation_radius`** (try 3-4) for less expansion
- **Disable `use_opening`** if it's removing too much signal

---

## Usage

1. Load data and run Steps 1-4 as before
2. **Step 5:** Adjust dilation settings
   - Start with defaults (radius=5, opening=True)
   - Increase dilation if rope is fragmented
   - Increase opening if too noisy
3. **Step 6:** Configure blob filtering
   - Choose filter method (area/major_axis/perimeter)
   - Set min_size based on expected rope size
   - Set keep_top_n based on number of ropes expected

---

## Files Modified

- `viewer/templates/pipeline.html` - Replaced Steps 5-7 with new Step 5-6 UI
- `viewer/pipeline_runner.py` - Removed snake/refinement, added dilation/blob filtering
- `test_morphological_pipeline.py` - New test script for validation

---

## Migration from Snake Pipeline

**Removed:**
- Step 5: Distance Transform
- Step 6: Snake Detection (DP solver)
- Step 7: Sub-pixel Refinement

**Added:**
- Step 5: Isotropic Dilation (morphological opening + dilation)
- Step 6: Blob Filtering (CCA with size/length filtering)

**Note:** If sub-pixel path coordinates are needed, the old snake approach with Step 7 refinement can be restored. The morphological approach outputs binary masks (blobs) rather than explicit paths.
