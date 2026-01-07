# Image Processing Viewer - Interface Plan

## Overview
A browser-based interface for viewing, comparing, and managing image processing results with a chat-feed style layout, collapsible sections, and multi-image comparison capabilities.

---

## Core Features

### 1. Grid Layout with Thumbnails
- **Layout**: CSS Grid, responsive (4 cols desktop, 2 cols tablet, 1 col mobile)
- **Each Tile Contains**:
  - Image thumbnail (auto-generated, 400px wide)
  - Text header showing filter/process applied
  - Checkbox in top-left corner for selection
  - Hover effect to highlight
  - Metadata (dimensions, file size)

### 2. Click to Maximize
- **Click any image** → Opens modal overlay
- **Modal Features**:
  - Full-resolution image
  - Black semi-transparent backdrop
  - Close button (X) and ESC key support
  - Navigation arrows (← →) to browse adjacent images
  - Zoom in/out controls (+/-) or mouse wheel
  - Image info panel (filename, dimensions, processing applied)

### 3. Multi-Select Comparison
- **Checkbox Selection**: Click checkbox on any number of images
- **Compare Button**: Appears when 2+ images selected
- **Comparison View**:
  - Opens new modal with selected images side-by-side
  - 2 images: 50/50 split
  - 3 images: 33/33/33 split
  - 4 images: 2x2 grid
  - Max 4 images at once
  - Synchronized zoom/pan (optional toggle)
  - Labels above each image

### 4. Chat Feed Style Updates
- **Reverse Chronological**: Newest processing results appear at **top**
- **Auto-scroll**: Automatically scroll to new content when added
- **Timestamp**: Each section shows date/time of creation
- **Infinite Scroll**: Load older results as you scroll down
- **"New Results" Badge**: Shows when new images detected

### 5. Collapsible Sections
- **Each Processing Run = One Section**
  - Example: "Filter Comparison", "Curve Fitting", "Inpainting", etc.
- **Click Header to Toggle**: Collapse/expand with smooth animation
- **Visual Indicators**:
  - ▼ when expanded
  - ▶ when collapsed
- **State Persistence**: Save collapsed/expanded state in browser localStorage
- **Collapse All / Expand All**: Buttons at top

### 6. Organized by Script/Process
- **Automatic Grouping**: Images from same script grouped together
- **Section Metadata**:
  - Title (e.g., "Curve Fitting Arc Detection")
  - Timestamp
  - Number of images in section
  - Brief description (optional)
- **Color Coding**: Subtle color bar on left side of each section type

---

## Technical Architecture

### Technology Stack

**Backend: Python Flask**
- Lightweight web server
- Serve static image files
- API endpoints for image metadata
- Auto-scan directory for new images
- Generate thumbnails on-the-fly

**Frontend: HTML/CSS/JavaScript (Vanilla)**
- No framework dependencies (fast, simple)
- CSS Grid for layout
- Fetch API for backend communication
- LocalStorage for user preferences

**Optional Enhancements:**
- WebSocket for real-time updates (instead of polling)
- SQLite database for metadata storage
- Image lazy-loading for performance

### File Structure

```
viewer/
├── app.py                          # Flask application
├── config.json                     # Configuration
├── image_metadata.json             # Auto-generated metadata
├── static/
│   ├── css/
│   │   ├── style.css              # Main styles
│   │   └── modal.css              # Modal/lightbox styles
│   ├── js/
│   │   ├── app.js                 # Main application logic
│   │   ├── grid.js                # Grid view management
│   │   ├── modal.js               # Modal/lightbox
│   │   └── comparison.js          # Comparison view
│   ├── images/                     # Symlink to output images
│   └── thumbnails/                 # Auto-generated thumbnails
├── templates/
│   └── index.html                  # Main page
└── utils/
    ├── image_scanner.py            # Scan for new images
    └── thumbnail_generator.py      # Generate thumbnails
```

### Data Structure

**image_metadata.json**:
```json
{
  "sections": [
    {
      "id": "curve_fitting_20240106_153000",
      "title": "Curve Fitting Arc Detection",
      "description": "Spline fitting through clustered ridge fragments",
      "timestamp": "2024-01-06T15:30:00",
      "script_name": "curve_fitting_arcs.py",
      "collapsed": false,
      "images": [
        {
          "id": "img_001",
          "filename": "curve_fitting_output_original_overlay.png",
          "path": "static/images/curve_fitting_output_original_overlay.png",
          "thumbnail": "static/thumbnails/curve_fitting_output_original_overlay_thumb.png",
          "label": "Original - 19 curves detected",
          "description": "Fitted curves: 19, Top lengths: [1705, 1292, 1175]",
          "dimensions": [1600, 1600],
          "filesize": 2458392,
          "filters_applied": ["CLAHE", "Thresholding (98%)", "Skeletonize", "DBSCAN Clustering", "Spline Fitting"],
          "metadata": {
            "curves_detected": 19,
            "longest_curve": 1705
          }
        },
        {
          "id": "img_002",
          "filename": "curve_fitting_output_interpolated_overlay.png",
          "path": "static/images/curve_fitting_output_interpolated_overlay.png",
          "thumbnail": "static/thumbnails/curve_fitting_output_interpolated_overlay_thumb.png",
          "label": "Interpolated - 12 curves",
          "description": "Fitted curves: 12, Top lengths: [2928, 1586, 1563]",
          "dimensions": [1600, 1600],
          "filesize": 2621840,
          "filters_applied": ["Radial Interpolation", "CLAHE", "Thresholding (98%)", "Skeletonize", "DBSCAN Clustering", "Spline Fitting"],
          "metadata": {
            "curves_detected": 12,
            "longest_curve": 2928
          }
        }
      ]
    },
    {
      "id": "ridge_detection_20240106_151500",
      "title": "Ridge Detection - Threshold Comparison",
      "description": "Testing 95th, 96th, 97th, 98th percentile thresholds",
      "timestamp": "2024-01-06T15:15:00",
      "script_name": "ridge_detection_optimized.py",
      "collapsed": false,
      "images": [...]
    }
  ]
}
```

---

## UI/UX Design

### Layout Mockup

```
┌────────────────────────────────────────────────────────────────┐
│  ╔════════════════════════════════════════════════════════╗    │
│  ║  🖼️  Acoustic Scan Image Processing Viewer             ║    │
│  ║  Selected: 3 images  [Compare Selected]  [🔄 Refresh]  ║    │
│  ║  [Collapse All] [Expand All]                          ║    │
│  ╚════════════════════════════════════════════════════════╝    │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ ▼ Curve Fitting Arc Detection            [15:30:00] 💡 │  │
│  │   Spline fitting through ridge clusters                 │  │
│  ├─────────────────────────────────────────────────────────┤  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐ ┌──────────┐ │  │
│  │  │☑ [image] │  │☐ [image] │  │☑ [image] │ │☐ [image] │ │  │
│  │  │Original  │  │ Interp   │  │  Binary  │ │ Skeleton │ │  │
│  │  │19 curves │  │12 curves │  │  98th %  │ │          │ │  │
│  │  └──────────┘  └──────────┘  └──────────┘ └──────────┘ │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ ▼ Ridge Detection - Threshold Comparison [15:15:00]    │  │
│  │   Testing different percentile thresholds               │  │
│  ├─────────────────────────────────────────────────────────┤  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐ ┌──────────┐ │  │
│  │  │☐ [image] │  │☐ [image] │  │☐ [image] │ │☑ [image] │ │  │
│  │  │98% Orig  │  │98% Interp│  │97% Orig  │ │97% Interp│ │  │
│  │  │20 ridges │  │24 ridges │  │16 ridges │ │21 ridges │ │  │
│  │  └──────────┘  └──────────┘  └──────────┘ └──────────┘ │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ ▶ Inpainting Methods (Collapsed)          [14:45:00]   │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ ▶ Filter Comparison (Collapsed)           [14:00:00]   │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                │
│                      [↓ Load Older Results]                   │
└────────────────────────────────────────────────────────────────┘
```

### Color Scheme

```css
/* Modern, clean palette */
--bg-primary: #1a1a1a;           /* Dark background */
--bg-secondary: #2d2d2d;         /* Section backgrounds */
--bg-hover: #3a3a3a;             /* Hover states */
--text-primary: #e0e0e0;         /* Main text */
--text-secondary: #a0a0a0;       /* Labels, metadata */
--accent-blue: #00b4d8;          /* Selections, links */
--accent-green: #06ffa5;         /* Success, new items */
--border: #444;                  /* Dividers */
```

### Responsive Breakpoints

```css
/* Desktop */
@media (min-width: 1200px) {
  .grid { grid-template-columns: repeat(4, 1fr); }
}

/* Tablet */
@media (min-width: 768px) and (max-width: 1199px) {
  .grid { grid-template-columns: repeat(2, 1fr); }
}

/* Mobile */
@media (max-width: 767px) {
  .grid { grid-template-columns: 1fr; }
  .comparison-view { grid-template-columns: 1fr; } /* Stack vertically */
}
```

---

## Key Interactions

### 1. Adding New Images (Auto-Update Flow)

```
User runs new script → Saves images →
Backend scanner detects new files (poll every 5s) →
Generates thumbnails → Updates metadata.json →
Frontend fetches updates →
Adds new section at top with animation →
Shows "New Results" badge →
Auto-scrolls to new section
```

### 2. Selecting & Comparing Images

```
User clicks checkbox → Image ID added to selection array →
"Compare Selected" button enabled →
User clicks "Compare" →
Opens comparison modal →
Displays selected images side-by-side →
User can zoom/pan all images synchronously
```

### 3. Collapsing Sections

```
User clicks section header →
Toggle collapsed state →
Animate height transition (300ms) →
Save state to localStorage →
Update icon (▼ → ▶)
```

---

## API Endpoints

### Backend Flask Routes

```python
# GET /api/sections
# Returns all sections with image metadata
Response: JSON array of sections

# GET /api/sections/latest
# Returns only sections newer than timestamp
Query params: ?since=<timestamp>
Response: JSON array of new sections

# GET /api/image/<image_id>
# Returns full image
Response: Image file

# GET /api/thumbnail/<image_id>
# Returns thumbnail
Response: Image file (400px wide)

# POST /api/scan
# Manually trigger rescan of image directory
Response: {"status": "ok", "new_images": 5}

# GET /
# Main page
Response: HTML
```

---

## Advanced Features (Optional v2.0)

1. **Search/Filter**
   - Search by filename, label, filter name
   - Filter by date range
   - Filter by script/process type

2. **Export**
   - Export comparison view as single image
   - Export selected images as ZIP
   - Export metadata as CSV/JSON

3. **Annotations**
   - Draw on images (arrows, circles, text)
   - Save annotations
   - Show/hide annotation layer

4. **Image Diff**
   - Pixel-by-pixel difference between two images
   - Highlight changed regions
   - Difference heat map

5. **Stats Dashboard**
   - Processing time per script
   - Total images processed
   - Most common filters used
   - Chart showing activity over time

6. **Favorites/Tags**
   - Star favorite images
   - Add custom tags
   - Create collections

---

## Implementation Priority

### Phase 1: Core Functionality
1. ✓ Flask backend with static file serving
2. ✓ Auto-scan image directory
3. ✓ Generate metadata JSON
4. ✓ Basic grid layout
5. ✓ Click to maximize modal
6. ✓ Collapsible sections

### Phase 2: Comparison & Selection
1. ✓ Checkbox selection
2. ✓ Multi-image comparison view
3. ✓ Synchronized zoom/pan

### Phase 3: Feed & Updates
1. ✓ Auto-update polling
2. ✓ Chat-feed style layout
3. ✓ New results notifications
4. ✓ Scroll to new content

### Phase 4: Polish & UX
1. ✓ Thumbnail generation
2. ✓ Responsive design
3. ✓ Keyboard shortcuts
4. ✓ Loading states
5. ✓ Error handling

---

## Configuration File

**config.json**:
```json
{
  "image_directory": "../Acoustic scanning images",
  "thumbnail_directory": "static/thumbnails",
  "thumbnail_width": 400,
  "auto_scan_interval": 5000,
  "max_images_per_section": 20,
  "supported_formats": [".png", ".jpg", ".jpeg"],
  "theme": "dark",
  "grid_columns": {
    "desktop": 4,
    "tablet": 2,
    "mobile": 1
  }
}
```

---

## Performance Considerations

1. **Lazy Loading**: Load thumbnails only when scrolled into view
2. **Virtual Scrolling**: For large datasets (100+ sections)
3. **Thumbnail Caching**: Generate once, cache forever
4. **Compression**: Serve thumbnails as WebP (smaller file size)
5. **Pagination**: Load 10 sections at a time
6. **IndexedDB**: Store metadata locally for offline viewing

---

## User Preferences (LocalStorage)

```javascript
{
  "collapsed_sections": ["section_id_1", "section_id_3"],
  "grid_view": "compact", // or "detailed"
  "theme": "dark",
  "comparison_mode": "side-by-side", // or "overlay"
  "auto_scroll_new": true,
  "thumbnail_size": "medium" // small, medium, large
}
```

---

## Testing Plan

1. **Unit Tests**:
   - Image scanning logic
   - Thumbnail generation
   - Metadata parsing

2. **Integration Tests**:
   - API endpoint responses
   - File serving
   - Auto-update mechanism

3. **UI Tests** (Manual):
   - Click interactions
   - Modal behavior
   - Responsive layout
   - Browser compatibility (Chrome, Firefox, Edge)

---

## Summary

This interface will provide:
- ✅ Clean, organized view of all processing iterations
- ✅ Easy comparison of multiple results
- ✅ Chat-feed style for tracking work chronologically
- ✅ Collapsible sections to manage clutter
- ✅ Auto-updates when new images are generated
- ✅ Fast, responsive, no external dependencies

**Estimated Development Time**:
- Phase 1: 2-3 hours
- Phase 2: 1-2 hours
- Phase 3: 1-2 hours
- Phase 4: 1-2 hours
- **Total: 5-9 hours**

**Ready to proceed?** Let me know if you'd like to adjust any aspects of this plan!
