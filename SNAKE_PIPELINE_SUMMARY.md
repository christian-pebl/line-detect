# Snake-Based Mussel Rope Detection Pipeline

## Overview
Replaced the previous connected-component noise removal approach with a conventional Computer Vision "snake" algorithm that uses physics-based constraints to detect rope-like curves even through gaps in the data.

## Pipeline Steps

### Step 1-4 (Unchanged)
1. **Raw Polar Data** - Load and visualize sonar data
2. **Angular Reordering** - Rotate and trim blind spot
3. **Gap Filling** - Fill gaps using vertical strip averaging
4. **Binary Threshold** - Create binary mask (97th percentile, sigma=2.5)

### Step 5: Distance Transform (NEW)
**Purpose:** Create smooth "gravity field" that guides the snake

**Algorithm:** Euclidean Distance Transform (EDT)
- Converts scattered binary dots into continuous gradient field
- Inverts so white pixels (rope) become valleys
- Snake can "slide" toward features even through black gaps

**Parameters:**
- `distance_type`: L2 (Euclidean) or L1 (Manhattan)
- `invert_distance`: True (rope becomes valley)

**Output:** Smooth distance field heatmap

---

### Step 6: Snake Path Detection (NEW)
**Purpose:** Find optimal rope-like paths using Dynamic Programming

**Algorithm:** Physics-constrained DP solver
- Finds lowest-cost path from left to right (angle 0° to 300°)
- Enforces smoothness and rope physics constraints

**Cost Function:**
```
Total_Cost =
    data_weight * distance_field[x,y] +     # Follow the valleys
    alpha * |vertical_spacing| +             # Continuity (even spacing)
    beta * |curvature| +                     # Stiffness (resist bending)
    (∞ if jump > max_jump else 0)            # Physical constraint
```

**Parameters (all tunable):**
- `alpha` (0.0-1.0): Continuity penalty [default: 0.5]
  - Penalizes stretching, keeps points evenly spaced
- `beta` (0.0-10.0): Stiffness penalty [default: 5.0]
  - HIGH = rigid rope under tension (ignores noise)
  - LOW = flexible string (follows all wiggles)
- `max_vertical_jump` (1-50): Max range change per angle step [default: 10 pixels]
  - Physical constraint: rope can't jump 20m instantly
- `num_paths` (1-5): Number of independent ropes to detect [default: 1]
- `data_weight` (0.0-10.0): Importance of distance field [default: 1.0]

**Seed Method:** Auto-detects starting points by finding lowest valleys in first column

**Output:** Detected path(s) overlaid on binary mask

---

### Step 7: Sub-pixel Refinement (NEW)
**Purpose:** Refine coarse path to sub-pixel accuracy

**Algorithm:** Perpendicular Gaussian fitting
- For each point on the path:
  1. Extract perpendicular window (vertical in unwrapped space)
  2. Apply Gaussian smoothing
  3. Find peak intensity
  4. Fit 3-point parabola for sub-pixel position

**Parameters:**
- `enable_refinement`: True/False [default: True]
- `window_size` (3-15): Perpendicular window size [default: 7 pixels]
- `gaussian_sigma` (0.5-3.0): Smoothing kernel [default: 1.5]

**Output:** Refined path overlaid on original polar data with sub-pixel accuracy

---

## Test Results

### Performance Metrics
- **Step 5:** Created smooth distance field (0.00 to 3.00 range)
- **Step 6:** Detected 1 path, 600 pixels long (full angular sweep)
- **Step 7:** Refined to sub-pixel accuracy, ~600 points

### Key Advantages

✅ **Deterministic** - Same input always gives same output
✅ **Explainable** - Clear physics-based rules
✅ **Handles gaps** - Distance transform creates continuous field
✅ **Enforces smoothness** - High β prevents zig-zagging through noise
✅ **Physical constraints** - max_vertical_jump prevents impossible rope shapes
✅ **Fast** - Single-pass DP, not iterative
✅ **Sub-pixel accuracy** - Final path refined beyond pixel resolution

### Comparison to Previous Approach
| Feature | Old (Component Filter) | New (Snake DP) |
|---------|------------------------|----------------|
| Handles gaps | ❌ No | ✅ Yes (via distance transform) |
| Enforces smoothness | ⚠️ Partially (closing) | ✅ Yes (β parameter) |
| Physical constraints | ❌ No | ✅ Yes (max_jump) |
| Multiple paths | ✅ Yes | ✅ Yes |
| Sub-pixel accuracy | ❌ No | ✅ Yes |
| Deterministic | ✅ Yes | ✅ Yes |

---

## UI Changes

### Compact Controls (Step 1.5)
- Essential controls visible by default:
  - Auto-detect blind spot
  - Blind Start/End
- Advanced settings in collapsible dropdown:
  - Axis reference
  - Reorder axis selector
  - Y-axis range controls

### New Step Controls
All parameters exposed with:
- Clear labels and tooltips
- Sensible defaults
- Wide adjustment ranges
- Real-time preview on "Run up to here"

---

## Usage

1. Load data and run Steps 1-4 as before
2. **Step 5:** Adjust distance type if needed (L2 usually best)
3. **Step 6:**
   - Increase `beta` if path is too noisy (higher = stiffer)
   - Adjust `max_vertical_jump` based on expected rope angle
   - Set `num_paths` > 1 if multiple ropes present
4. **Step 7:** Enable refinement for final sub-pixel accuracy

---

## Technical Notes

### Why This Works
The binary image shows a "dashed line" (gaps between dots). Traditional image processing would fail at the gaps. The Distance Transform fills in these gaps mathematically, creating a smooth cost landscape. The DP solver then finds the globally optimal smooth path through this landscape, enforced by the physics parameters.

### Parameter Tuning Guide
- **Rope is noisy/jagged?** → Increase β (stiffness)
- **Missing part of rope?** → Decrease β, increase max_jump
- **Detecting wrong features?** → Increase β, decrease max_jump
- **Multiple ropes interfering?** → Increase num_paths
- **Path not precise enough?** → Enable refinement, adjust window_size

---

## Files Modified
- `viewer/templates/pipeline.html` - Added Step 5, 6, 7 UI + compact Step 1.5
- `viewer/pipeline_runner.py` - Implemented 3 new steps
- Test results: 8/8 steps passing (Steps 1-7 + 1.5)
