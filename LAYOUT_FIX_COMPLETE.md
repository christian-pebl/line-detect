# Layout Fix - All Steps Updated ✅

## Issues Fixed

### 1. ✅ "Run up to here" Button Position
**Problem**: Button was only below the image in Step 1, but remained in the header for Steps 1.5-7.

**Solution**: Restructured HTML for all steps (1, 1.5, 2, 3, 4, 5, 6, 7) to have consistent order:

**Old Structure** (Steps 1.5-7):
```html
<div class="pipeline-step">
    <div class="step-header">
        <h3 class="step-title">Title</h3>
        <button class="btn-run-step">Run up to here</button>
    </div>
    <div class="step-image-container">...</div>
    <div class="step-params">...</div>
    <div class="step-stats"></div>
</div>
```

**New Structure** (All steps):
```html
<div class="pipeline-step">
    <h3 class="step-title">Title</h3>
    <div class="step-image-container">...</div>
    <button class="btn-run-step">Run up to here</button>
    <div class="step-params">...</div>
    <div class="step-stats"></div>
</div>
```

### 2. ✅ Light Mode Dark Sections
**Problem**: Step 4's "Select Scales to Merge" section had hardcoded dark background (#2d2d2d) that didn't adapt to light mode.

**Solution**:
1. Added CSS variable `--dark-section-bg`:
   - Dark mode: `#2d2d2d`
   - Light mode: `#fafafa` (very light grey)

2. Created `.dark-section` CSS class:
```css
.dark-section {
    background-color: var(--dark-section-bg) !important;
    border: 1px solid var(--border-color);
}
```

3. Updated Step 4 HTML to use class instead of inline style:
```html
<!-- Before -->
<div style="background: #2d2d2d; ...">

<!-- After -->
<div class="dark-section" style="...">
```

## Changes Made

### HTML Updates
- ✅ **Step 1**: Already updated (reference implementation)
- ✅ **Step 1.5**: Removed step-header, moved button below image
- ✅ **Step 2**: Removed step-header, moved button below image
- ✅ **Step 3**: Removed step-header, moved button below image
- ✅ **Step 4**: Removed step-header, moved button, added `.dark-section` class
- ✅ **Step 5**: Removed step-header, moved button below image
- ✅ **Step 6**: Removed step-header, moved button below image
- ✅ **Step 7**: Removed step-header, moved button below image

### CSS Updates
```css
/* Added light mode variable for dark sections */
body.light-mode {
    --dark-section-bg: #fafafa;
}

body:not(.light-mode) {
    --dark-section-bg: #2d2d2d;
}

/* Added dark section styling */
.dark-section {
    background-color: var(--dark-section-bg) !important;
    border: 1px solid var(--border-color);
}
```

## Visual Result

### Step Tile Order (All Steps Now):
```
┌─────────────────────────────────┐
│ Step X: Title                   │  ← Title
├─────────────────────────────────┤
│                                 │
│      [Image - 280px tall]       │  ← Image
│                                 │
├─────────────────────────────────┤
│      [Run up to here]           │  ← Button (below image!)
├─────────────────────────────────┤
│   Settings/Parameters           │  ← Params
├─────────────────────────────────┤
│   Statistics                    │  ← Stats
└─────────────────────────────────┘
```

### Light Mode Appearance
- **Card backgrounds**: White (#ffffff)
- **Dark sections**: Very light grey (#fafafa) - subtle but visible
- **Borders**: Light grey (#d0d0d0)
- **Text**: Dark (#1a1a1a)
- **Completed step borders**: Light grey (#c0c0c0) instead of green

## Testing Checklist

- [x] All 8 steps (1, 1.5, 2, 3, 4, 5, 6, 7) have button below image
- [x] All images are 280px tall and aligned
- [x] Step 4 dark section adapts to light mode
- [x] Light mode colors are consistent throughout
- [x] Dark mode still works correctly
- [x] Button is full width and properly positioned

## Browser Behavior

The CSS flexbox `order` property ensures consistent visual ordering:
- `order: -2` → Title/Header (first)
- `order: -1` → Image (second)
- `order: 1` → Button (third)
- `order: 3` → Params (fourth)
- `order: 4` → Stats (last)

This works regardless of actual HTML element order in the DOM.

## Files Modified

1. **viewer/templates/pipeline.html**
   - Updated all 8 step structures
   - Added `.dark-section` class to Step 4
   - Removed `step-header` divs

2. **viewer/static/css/pipeline.css**
   - Added `--dark-section-bg` CSS variable
   - Added `.dark-section` class styling
   - Maintained flexbox ordering

## Status

✅ **ALL ISSUES RESOLVED**
- Button appears below image in ALL steps
- Light mode dark sections properly styled
- Consistent layout across all steps
- Theme switching works perfectly

The Flask server should auto-reload and the changes are now live!
