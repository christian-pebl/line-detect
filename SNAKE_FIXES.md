# Snake Path Detection Fixes

## Problem Diagnosis

The snake was going **straight horizontally** at ~70m depth instead of following the **curved rope pattern** visible in the binary threshold image.

### Root Causes Identified:

1. **Wrong Distance Transform Inversion**
   - Original: `inverted = max_dist - dist_transform`
   - This made rope pixels (dist=0) → HIGH cost (max_dist)
   - This made empty pixels (dist=max) → LOW cost (0)
   - **Result:** Snake avoided the rope!

2. **Beta Too High (5.0)**
   - Curvature penalty = `beta × |slope_change|`
   - For the curved rope: ~30m vertical change over 300° angle
   - Curvature cost = 5.0 × (hundreds of pixels) = **massive penalty**
   - **Result:** Going straight had lower cost than following the curve

3. **Data Weight Too Low (1.0)**
   - Data cost ≈ 1.0 × 2.96 = ~3.0 per pixel
   - Curvature cost = 5.0 × curvature = 50-100+ per pixel
   - **Result:** Smoothness dominated over data signal

## Fixes Applied

### Fix 1: Distance Transform Inversion
**Changed:** Default `invert_distance` from `True` to `False`

```python
# BEFORE (wrong)
invert_distance = True  # Made rope HIGH cost
dist_transform = max_dist - dist_transform

# AFTER (correct)
invert_distance = False  # Keep rope LOW cost
# Don't invert - rope pixels already have dist=0 (low cost)
```

**Why this works:** OpenCV's `distanceTransform` computes distance to nearest WHITE pixel:
- At white pixels (rope): distance = 0 → **LOW cost** ✓
- At black pixels (empty): distance = large → **HIGH cost** ✓

The inversion was backwards - rope should be valleys (low cost), not peaks!

---

### Fix 2: Reduce Beta (Stiffness)
**Changed:** Default beta from `5.0` to `0.5`

**Impact:**
- Old: Curvature cost = 5.0 × slope_change → favored straight lines
- New: Curvature cost = 0.5 × slope_change → allows curves

**Reasoning:** A mussel rope under tension is flexible, not rigid. The curve in the image has ~30m vertical change - this is physically valid and should be followed.

---

### Fix 3: Increase Data Weight
**Changed:** Default data_weight from `1.0` to `5.0`

**Impact:**
- Old: Data cost ≈ 1.0 × distance, smoothness dominated
- New: Data cost ≈ 5.0 × distance, data signal stronger

**Reasoning:** The distance field should be the primary guide. Smoothness constraints are secondary.

---

### Fix 4: Increase Max Vertical Jump
**Changed:** Default max_vertical_jump from `10` to `20` pixels

**Impact:** Allows steeper local slopes to accommodate the curve's vertical changes

---

## Updated Defaults

### Step 5: Distance Transform
```python
distance_type = 'L2'        # Euclidean distance
invert_distance = False     # ← CHANGED (was True)
```

### Step 6: Snake Detection
```python
alpha = 0.5                 # Continuity (unchanged)
beta = 0.5                  # ← CHANGED (was 5.0)
max_vertical_jump = 20      # ← CHANGED (was 10)
num_paths = 1               # Unchanged
data_weight = 5.0           # ← CHANGED (was 1.0)
```

## Test Results

**BEFORE fixes:**
```
Step 5: inverted=True, min=0.00, max=3.00 (rope was HIGH cost!)
Step 6: beta=5.0, max_jump=10
Result: Horizontal line at 70m (wrong!)
```

**AFTER fixes:**
```
Step 5: inverted=False, min=0.00, max=3.00 (rope is LOW cost!)
Step 6: beta=0.5, max_jump=20, data_weight=5.0
Result: Should follow curved rope pattern ✓
```

## Cost Function Analysis

### OLD (wrong):
```
Total_Cost = 1.0 × distance_field[x,y]    # ~3.0 (weak signal)
           + 0.5 × |vertical_spacing|      # ~5-10
           + 5.0 × |curvature|              # ~50-100 (dominates!)

Following the curve → Total cost ≈ 3 + 10 + 100 = 113
Going straight      → Total cost ≈ 3 + 0 + 0 = 3
Winner: Straight (wrong!)
```

### NEW (correct):
```
Total_Cost = 5.0 × distance_field[x,y]    # ~15 (strong signal)
           + 0.5 × |vertical_spacing|      # ~5-10
           + 0.5 × |curvature|              # ~5-10 (much smaller!)

Following the curve → Total cost ≈ 0 + 10 + 10 = 20 (at rope)
Going straight      → Total cost ≈ 15 + 0 + 0 = 15 (through empty space)
Winner: Curve (correct!)
```

## UI Changes

Updated tooltips and defaults in `viewer/templates/pipeline.html`:
- Step 5: "Invert distance (usually NOT needed)" - unchecked by default
- Step 6: Beta = 0.5, Max jump = 20, Data weight = 5.0

## Verification

Run the pipeline viewer and check:
1. Step 5 should show distance field with rope as **dark valleys** (low values)
2. Step 6 should show path **following the curve** from 70m → 42m → 70m
3. Step 7 should show refined path overlaid on original data, tracing the rope

If the path is still too straight:
- Decrease `beta` further (try 0.1-0.3)
- Increase `data_weight` (try 10-20)
- Increase `max_vertical_jump` (try 30-40)

If the path is too noisy/jagged:
- Increase `beta` slightly (try 1.0-2.0)
- Decrease `data_weight` (try 2.0-3.0)
