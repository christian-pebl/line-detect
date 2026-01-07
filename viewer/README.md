# Acoustic Scan Image Processing Viewer

A browser-based interface for viewing, comparing, and managing image processing results.

## Features

- 📱 Responsive grid layout with thumbnails
- 🔍 Click to maximize images with zoom/pan
- ☑️ Multi-select and compare up to 4 images side-by-side
- 💬 Chat feed style (newest results at top)
- 📁 Collapsible sections for organization
- 🔄 Auto-refresh every 5 seconds for new images
- ⌨️ Keyboard shortcuts

## Installation

1. Install Python dependencies:
```bash
cd viewer
pip install -r requirements.txt
```

2. Run the application:
```bash
python app.py
```

3. Open your browser to: `http://localhost:5000`

## Usage

### First Time Setup
The application will automatically scan for images and generate thumbnails on startup.

### Manual Refresh
Click the "🔄 Refresh" button to manually scan for new images.

### Selecting Images
- Click the checkbox in the top-left of any image to select it
- Select 2-4 images and click "Compare Selected"

### Viewing Images
- Click any image to view it in full resolution
- Use arrow keys (← →) or buttons to navigate
- Use +/- or mouse wheel to zoom
- Press ESC to close

### Comparison View
- Select 2-4 images
- Click "Compare Selected"
- Enable "Synchronized Zoom/Pan" for linked viewing
- Use +/- keys or mouse wheel to zoom

### Collapsing Sections
- Click any section header to collapse/expand
- Use "Collapse All" / "Expand All" buttons
- State is saved in browser localStorage

## Keyboard Shortcuts

### Single Image View
- `ESC` - Close modal
- `←` / `→` - Previous/Next image
- `+` / `=` - Zoom in
- `-` - Zoom out
- `0` - Reset zoom

### Comparison View
- `ESC` - Close modal
- `+` / `=` - Zoom in all images
- `-` - Zoom out all images
- `0` - Reset zoom

## File Structure

```
viewer/
├── app.py                  # Flask application
├── requirements.txt        # Python dependencies
├── image_metadata.json     # Auto-generated metadata
├── static/
│   ├── css/
│   │   ├── style.css      # Main styles
│   │   └── modal.css      # Modal styles
│   ├── js/
│   │   ├── app.js         # Main application
│   │   ├── grid.js        # Grid rendering
│   │   ├── modal.js       # Image modal
│   │   └── comparison.js  # Comparison view
│   └── thumbnails/        # Auto-generated thumbnails
├── templates/
│   └── index.html         # Main page
└── utils/
    ├── image_scanner.py   # Scan for images
    └── thumbnail_generator.py  # Generate thumbnails
```

## API Endpoints

- `GET /` - Main page
- `GET /api/sections` - Get all sections with metadata
- `GET /api/sections/latest?since=<timestamp>` - Get new sections
- `POST /api/scan` - Manually trigger image scan
- `GET /images/<filename>` - Serve full-resolution image
- `GET /thumbnails/<filename>` - Serve thumbnail

## Configuration

Edit these values in `app.py` if needed:

```python
BASE_DIR = Path(__file__).parent.parent  # Image directory
THUMBNAIL_DIR = Path(__file__).parent / 'static' / 'thumbnails'
METADATA_FILE = Path(__file__).parent / 'image_metadata.json'
```

## Troubleshooting

### No images showing
1. Check that image files exist in the parent directory
2. Click "Scan for Images" button
3. Check console for errors

### Thumbnails not generating
- Ensure Pillow is installed: `pip install Pillow`
- Check file permissions

### Port 5000 already in use
Change the port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

## Browser Compatibility

Tested on:
- Chrome 120+
- Firefox 120+
- Edge 120+
- Safari 17+

## Performance

- Thumbnails are lazy-loaded
- Grid uses CSS Grid for efficient layout
- Auto-refresh polls every 5 seconds
- LocalStorage saves user preferences

Enjoy!
