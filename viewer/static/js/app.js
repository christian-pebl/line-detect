// Main application state
const AppState = {
    sections: [],
    selectedImages: new Set(),
    lastUpdate: null,
    autoRefreshInterval: null
};

// Initialize application
document.addEventListener('DOMContentLoaded', () => {
    console.log('Initializing Image Viewer...');

    // Load sections
    loadSections();

    // Setup event listeners
    setupEventListeners();

    // Start auto-refresh (every 5 seconds)
    startAutoRefresh(5000);

    // Load user preferences
    loadPreferences();
});

// Load sections from API
async function loadSections() {
    try {
        const response = await fetch('/api/sections');
        const data = await response.json();

        AppState.sections = data.sections;
        AppState.lastUpdate = data.last_updated;

        renderSections();

        console.log(`Loaded ${data.sections.length} sections with ${data.total_images} images`);
    } catch (error) {
        console.error('Error loading sections:', error);
        showError('Failed to load image data. Please refresh the page.');
    }
}

// Check for new sections
async function checkForUpdates() {
    if (!AppState.lastUpdate) return;

    try {
        const response = await fetch(`/api/sections/latest?since=${AppState.lastUpdate}`);
        const data = await response.json();

        if (data.sections && data.sections.length > 0) {
            console.log(`Found ${data.sections.length} new sections`);

            // Add new sections to the top
            AppState.sections = [...data.sections, ...AppState.sections];
            AppState.lastUpdate = data.last_updated;

            // Re-render sections
            renderSections();

            // Scroll to top to show new content
            window.scrollTo({ top: 0, behavior: 'smooth' });

            // Show notification
            showNotification(`${data.sections.length} new processing result(s) added!`);
        }
    } catch (error) {
        console.error('Error checking for updates:', error);
    }
}

// Render all sections
function renderSections() {
    const allContainer = document.querySelector('#tab-all .sections-container');

    if (!AppState.sections || AppState.sections.length === 0) {
        allContainer.innerHTML = `
            <div class="empty-state">
                <h2>No Images Found</h2>
                <p>Run some image processing scripts to see results here.</p>
                <button onclick="triggerManualScan()" class="btn btn-primary">Scan for Images</button>
            </div>
        `;
        return;
    }

    // Categorize sections using tabs.js function
    const categorized = window.categorizeSections ?
        window.categorizeSections(AppState.sections) :
        { 'all': AppState.sections };

    // Render all sections in "All Results" tab
    allContainer.innerHTML = '';
    AppState.sections.forEach(section => {
        const sectionEl = createSectionElement(section);
        allContainer.appendChild(sectionEl);
    });

    // Render categorized sections in specific tabs
    ['rope-detection', 'polar-analysis', 'ridge-processing'].forEach(category => {
        const tabContainer = document.querySelector(`#tab-${category} .sections-container`);
        if (tabContainer) {
            if (categorized[category] && categorized[category].length > 0) {
                tabContainer.innerHTML = '';
                categorized[category].forEach(section => {
                    const sectionEl = createSectionElement(section);
                    tabContainer.appendChild(sectionEl);
                });
            } else {
                tabContainer.innerHTML = `
                    <div class="empty-state">
                        <h2>No Results</h2>
                        <p>No ${category.replace('-', ' ')} results found.</p>
                    </div>
                `;
            }
        }
    });
}

// Setup global event listeners
function setupEventListeners() {
    // Refresh button
    document.getElementById('refresh-btn').addEventListener('click', () => {
        loadSections();
    });

    // Collapse all button
    document.getElementById('collapse-all-btn').addEventListener('click', () => {
        AppState.sections.forEach(s => s.collapsed = true);
        renderSections();
        savePreferences();
    });

    // Expand all button
    document.getElementById('expand-all-btn').addEventListener('click', () => {
        AppState.sections.forEach(s => s.collapsed = false);
        renderSections();
        savePreferences();
    });

    // Compare button
    document.getElementById('compare-btn').addEventListener('click', () => {
        openComparisonModal();
    });

    // Clear selection button
    document.getElementById('clear-selection-btn').addEventListener('click', () => {
        clearSelection();
    });

    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
        // ESC to close modals
        if (e.key === 'Escape') {
            closeModal();
            closeComparisonModal();
        }
    });
}

// Update selection UI
function updateSelectionUI() {
    const count = AppState.selectedImages.size;
    const countEl = document.getElementById('selection-count');
    const compareBtn = document.getElementById('compare-btn');
    const clearBtn = document.getElementById('clear-selection-btn');

    countEl.textContent = `Selected: ${count} image${count !== 1 ? 's' : ''}`;

    compareBtn.disabled = count < 2;
    clearBtn.disabled = count === 0;
}

// Clear selection
function clearSelection() {
    AppState.selectedImages.clear();

    // Uncheck all checkboxes
    document.querySelectorAll('.tile-checkbox:checked').forEach(checkbox => {
        checkbox.checked = false;
    });

    // Remove selected class
    document.querySelectorAll('.image-tile.selected').forEach(tile => {
        tile.classList.remove('selected');
    });

    updateSelectionUI();
}

// Manual scan trigger
async function triggerManualScan() {
    const btn = event.target;
    btn.disabled = true;
    btn.textContent = 'Scanning...';

    try {
        const response = await fetch('/api/scan', { method: 'POST' });
        const data = await response.json();

        if (data.status === 'ok') {
            showNotification(`Scan complete! Found ${data.total_images} images in ${data.new_sections} sections.`);
            await loadSections();
        } else {
            showError(`Scan failed: ${data.message}`);
        }
    } catch (error) {
        showError('Scan failed. Check console for details.');
        console.error(error);
    } finally {
        btn.disabled = false;
        btn.textContent = 'Scan for Images';
    }
}

// Show notification
function showNotification(message) {
    // Simple notification (can be enhanced with a proper notification component)
    console.log('[Notification]', message);

    // Create temporary notification element
    const notif = document.createElement('div');
    notif.textContent = message;
    notif.style.cssText = `
        position: fixed;
        top: 80px;
        right: 20px;
        background: var(--accent-green);
        color: #000;
        padding: 1rem 1.5rem;
        border-radius: 4px;
        font-weight: 600;
        z-index: 9999;
        animation: slideIn 0.3s ease;
    `;
    document.body.appendChild(notif);

    setTimeout(() => {
        notif.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notif.remove(), 300);
    }, 3000);
}

// Show error
function showError(message) {
    console.error('[Error]', message);
    alert(message); // Simple for now
}

// Start auto-refresh
function startAutoRefresh(interval) {
    if (AppState.autoRefreshInterval) {
        clearInterval(AppState.autoRefreshInterval);
    }

    AppState.autoRefreshInterval = setInterval(() => {
        checkForUpdates();
    }, interval);
}

// Stop auto-refresh
function stopAutoRefresh() {
    if (AppState.autoRefreshInterval) {
        clearInterval(AppState.autoRefreshInterval);
        AppState.autoRefreshInterval = null;
    }
}

// Save preferences to localStorage
function savePreferences() {
    const prefs = {
        collapsed_sections: AppState.sections
            .filter(s => s.collapsed)
            .map(s => s.id)
    };

    localStorage.setItem('viewer_preferences', JSON.stringify(prefs));
}

// Load preferences from localStorage
function loadPreferences() {
    const saved = localStorage.getItem('viewer_preferences');
    if (!saved) return;

    try {
        const prefs = JSON.parse(saved);

        // Apply collapsed state
        if (prefs.collapsed_sections) {
            AppState.sections.forEach(section => {
                if (prefs.collapsed_sections.includes(section.id)) {
                    section.collapsed = true;
                }
            });
        }
    } catch (error) {
        console.error('Error loading preferences:', error);
    }
}

// Format file size
function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Format timestamp
function formatTimestamp(isoString) {
    const date = new Date(isoString);
    const now = new Date();
    const diff = now - date;

    // Less than 1 minute
    if (diff < 60000) {
        return 'Just now';
    }

    // Less than 1 hour
    if (diff < 3600000) {
        const mins = Math.floor(diff / 60000);
        return `${mins} min${mins > 1 ? 's' : ''} ago`;
    }

    // Less than 1 day
    if (diff < 86400000) {
        const hours = Math.floor(diff / 3600000);
        return `${hours} hour${hours > 1 ? 's' : ''} ago`;
    }

    // Format as date/time
    return date.toLocaleString();
}
