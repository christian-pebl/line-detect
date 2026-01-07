from flask import Flask, render_template, jsonify, send_from_directory, request, session
from pathlib import Path
import json
import sys
from datetime import datetime
import uuid
import glob

# Add utils to path
sys.path.append(str(Path(__file__).parent / 'utils'))
from image_scanner import scan_images
from thumbnail_generator import generate_thumbnails
from pipeline_runner import PipelineRunner

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # For session management

# Store pipeline runners in memory (keyed by session ID)
pipeline_runners = {}

# Configuration
BASE_DIR = Path(__file__).parent.parent
IMAGE_DIR = BASE_DIR
THUMBNAIL_DIR = Path(__file__).parent / 'static' / 'thumbnails'
METADATA_FILE = Path(__file__).parent / 'image_metadata.json'

# Ensure directories exist
THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)

def load_metadata():
    """Load metadata from JSON file."""
    if METADATA_FILE.exists():
        with open(METADATA_FILE, 'r') as f:
            return json.load(f)
    return {'sections': [], 'last_updated': None, 'total_images': 0}

def save_metadata(metadata):
    """Save metadata to JSON file."""
    metadata['last_updated'] = datetime.now().isoformat()
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)

@app.route('/')
def index():
    """Serve main page."""
    return render_template('index.html')

@app.route('/pipeline')
def pipeline():
    """Serve pipeline runner page."""
    return render_template('pipeline.html')

@app.route('/api/sections')
def get_sections():
    """Get all sections with metadata."""
    metadata = load_metadata()
    return jsonify(metadata)

@app.route('/api/sections/latest')
def get_latest_sections():
    """Get sections newer than specified timestamp."""
    since = request.args.get('since')
    metadata = load_metadata()

    if not since:
        return jsonify(metadata)

    # Filter sections newer than timestamp
    filtered_sections = [
        s for s in metadata['sections']
        if s['timestamp'] > since
    ]

    return jsonify({
        'sections': filtered_sections,
        'last_updated': metadata['last_updated'],
        'total_images': len([img for s in filtered_sections for img in s['images']])
    })

@app.route('/api/scan', methods=['POST'])
def trigger_scan():
    """Manually trigger rescan of image directory."""
    try:
        print("Scanning images...")
        metadata = scan_images(IMAGE_DIR)

        print("Generating thumbnails...")
        generate_thumbnails(IMAGE_DIR, thumbnail_width=400)

        return jsonify({
            'status': 'ok',
            'new_sections': len(metadata['sections']),
            'total_images': metadata['total_images']
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/images/<path:filename>')
def serve_image(filename):
    """Serve full-resolution image."""
    return send_from_directory(IMAGE_DIR, filename)

@app.route('/thumbnails/<path:filename>')
def serve_thumbnail(filename):
    """Serve thumbnail image."""
    return send_from_directory(THUMBNAIL_DIR, filename)

@app.route('/api/preferences', methods=['GET', 'POST'])
def preferences():
    """Get or save user preferences."""
    prefs_file = Path(__file__).parent / 'user_preferences.json'

    if request.method == 'POST':
        # Save preferences
        prefs = request.json
        with open(prefs_file, 'w') as f:
            json.dump(prefs, f, indent=2)
        return jsonify({'status': 'ok'})
    else:
        # Load preferences
        if prefs_file.exists():
            with open(prefs_file, 'r') as f:
                return jsonify(json.load(f))
        return jsonify({})

@app.route('/api/pipeline/data_sources')
def get_data_sources():
    """Get list of available NPZ/JPG pairs for pipeline processing."""
    try:
        # Search for NPZ files in the Acoustic scanning images directory
        acoustic_dir = BASE_DIR / "Acoustic scanning images"

        if not acoustic_dir.exists():
            return jsonify({'data_sources': []})

        # Find all NPZ files
        npz_files = list(acoustic_dir.rglob("*_raw.npz"))

        data_sources = []
        for npz_path in npz_files:
            # Try to find corresponding JPG
            jpg_path = npz_path.parent / npz_path.name.replace('_raw.npz', '.jpg')

            if jpg_path.exists():
                data_sources.append({
                    'id': str(npz_path.relative_to(BASE_DIR)),
                    'name': npz_path.parent.name + ' / ' + npz_path.stem,
                    'npz_path': str(npz_path),
                    'jpg_path': str(jpg_path)
                })

        return jsonify({'data_sources': data_sources})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/pipeline/run', methods=['POST'])
def run_pipeline():
    """Run pipeline up to specified step with parameters."""
    try:
        data = request.json
        print(f"\n{'='*60}")
        print(f"Pipeline run request:")
        print(f"  Step: {data.get('step')}")
        print(f"  Params: {data.get('params', {})}")
        print(f"  Run ID: {data.get('run_id')}")
        print(f"{'='*60}\n")

        npz_path = data.get('npz_path')
        jpg_path = data.get('jpg_path')
        step = data.get('step')
        params = data.get('params', {})
        run_id = data.get('run_id')

        if not npz_path or not jpg_path:
            return jsonify({'status': 'error', 'message': 'Missing data paths'}), 400

        if step is None:
            return jsonify({'status': 'error', 'message': 'Missing step number'}), 400

        # Create or reuse pipeline runner
        if run_id and run_id in pipeline_runners:
            runner = pipeline_runners[run_id]
        else:
            run_id = str(uuid.uuid4())
            runner = PipelineRunner(npz_path, jpg_path)
            pipeline_runners[run_id] = runner

        # Run up to specified step
        results = runner.run_up_to_step(step, params)

        return jsonify({
            'status': 'ok',
            'run_id': run_id,
            'results': results
        })
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/pipeline/step', methods=['POST'])
def run_single_step():
    """Run a single step of the pipeline."""
    try:
        data = request.json
        run_id = data.get('run_id')
        step = data.get('step')
        params = data.get('params', {})

        if not run_id or run_id not in pipeline_runners:
            return jsonify({'status': 'error', 'message': 'Invalid run_id'}), 400

        runner = pipeline_runners[run_id]

        # Execute specific step
        if step == 1:
            result = runner.step1_raw_data()
        elif step == 1.5:
            blind_start = params.get('blind_start_deg')
            blind_end = params.get('blind_end_deg')
            auto_detect = params.get('auto_detect_blind_spot', True)
            result = runner.step1_5_angular_reordering(blind_start, blind_end, auto_detect)
        elif step == 2:
            result = runner.step2_gap_filling()
        elif step == 3:
            sigma = params.get('sigma', 3)
            result = runner.step3_frangi_filter(sigma)
        elif step == 4:
            percentile = params.get('percentile', 97)
            result = runner.step4_binary_threshold(percentile)
        else:
            return jsonify({'status': 'error', 'message': 'Invalid step number'}), 400

        return jsonify({
            'status': 'ok',
            'result': result
        })
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

if __name__ == '__main__':
    # Initial scan on startup
    print("Performing initial image scan...")
    try:
        scan_images(IMAGE_DIR)
        generate_thumbnails(IMAGE_DIR, thumbnail_width=400)
        print("Initial scan complete!")
    except Exception as e:
        print(f"Warning: Initial scan failed: {e}")
        print("You can trigger a manual scan from the web interface.")

    print("\n" + "="*60)
    print("Starting Acoustic Scan Image Viewer...")
    print("="*60)
    print(f"Open your browser to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
