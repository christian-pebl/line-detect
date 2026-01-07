/**
 * Tab system for organizing image processing results
 */

// Category mapping: which sections belong to which tab
const CATEGORY_MAP = {
    'rope-detection': [
        'mussel_rope_steps_streamlined',
        'mussel_rope_steps',
        'mussel_rope_detection'
    ],
    'polar-analysis': [
        'polar_with_reference',
        'polar_gap_filled_rotated',
        'polar_gap_filled_sidebyside',
        'polar_gap_filling',
        'polar_data_comparison',
        'polar_ridge'
    ],
    'ridge-processing': [
        'ridge_optimization',
        'ridge_artifact',
        'ridge_tracing',
        'frangi_ridge',
        'raw_sonar'
    ]
};

// Initialize tabs when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    initializeTabs();
});

function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');

    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            const tabId = button.dataset.tab;
            switchTab(tabId);
        });
    });
}

function switchTab(tabId) {
    // Update button states
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
        if (btn.dataset.tab === tabId) {
            btn.classList.add('active');
        }
    });

    // Update tab content visibility
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });

    const activeTab = document.getElementById(`tab-${tabId}`);
    if (activeTab) {
        activeTab.classList.add('active');
    }
}

// Function to categorize sections
function categorizeSections(sections) {
    const categorized = {
        'all': sections,
        'rope-detection': [],
        'polar-analysis': [],
        'ridge-processing': []
    };

    sections.forEach(section => {
        // Check which category this section belongs to
        for (const [category, patterns] of Object.entries(CATEGORY_MAP)) {
            if (patterns.some(pattern => section.id && section.id.includes(pattern))) {
                categorized[category].push(section);
                break;
            }
        }
    });

    return categorized;
}

// Export for use in app.js
window.categorizeSections = categorizeSections;
window.switchTab = switchTab;
