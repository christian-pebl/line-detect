/**
 * Pipeline Runner - Interactive Mussel Rope Detection
 */

class PipelineManager {
    constructor() {
        this.runs = new Map(); // Map of run_id -> run data
        this.activeRunId = null;
        this.runCounter = 1;
        this.dataSources = [];
        this.selectedDataSource = null;

        this.init();
    }

    async init() {
        // Load data sources
        await this.loadDataSources();

        // Setup event listeners
        this.setupEventListeners();
    }

    async loadDataSources() {
        try {
            const response = await fetch('/api/pipeline/data_sources');
            const data = await response.json();

            this.dataSources = data.data_sources || [];

            // Populate dropdown
            const select = document.getElementById('data-source-select');
            select.innerHTML = '';

            if (this.dataSources.length === 0) {
                select.innerHTML = '<option value="">No data sources found</option>';
                return;
            }

            select.innerHTML = '<option value="">-- Select a data source --</option>';
            this.dataSources.forEach((source, index) => {
                const option = document.createElement('option');
                option.value = index;
                option.textContent = source.name;
                select.appendChild(option);
            });

            // Auto-select first if available
            if (this.dataSources.length > 0) {
                select.selectedIndex = 1;
                this.selectedDataSource = this.dataSources[0];
            }
        } catch (error) {
            console.error('Failed to load data sources:', error);
            alert('Failed to load data sources. Check console for details.');
        }
    }

    setupEventListeners() {
        // Theme toggle
        const themeToggle = document.getElementById('theme-toggle');
        const savedTheme = localStorage.getItem('theme') || 'dark';
        if (savedTheme === 'light') {
            document.body.classList.add('light-mode');
        }

        themeToggle.addEventListener('click', () => {
            document.body.classList.toggle('light-mode');
            const newTheme = document.body.classList.contains('light-mode') ? 'light' : 'dark';
            localStorage.setItem('theme', newTheme);
        });

        // Data source selection
        document.getElementById('data-source-select').addEventListener('change', (e) => {
            const index = parseInt(e.target.value);
            this.selectedDataSource = this.dataSources[index] || null;
        });

        // New run button
        document.getElementById('new-run-btn').addEventListener('click', () => {
            this.createNewRun();
        });

        // Image modal setup
        const modal = document.getElementById('image-modal');
        const modalImg = document.getElementById('modal-image');
        const closeBtn = document.querySelector('.image-modal-close');

        // Close modal on click
        closeBtn.addEventListener('click', () => {
            modal.classList.remove('active');
        });

        // Close modal on background click
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                modal.classList.remove('active');
            }
        });

        // Close modal on Escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && modal.classList.contains('active')) {
                modal.classList.remove('active');
            }
        });

        // Delegate click handler for step images (will work for dynamically added images)
        document.addEventListener('click', (e) => {
            if (e.target.matches('.step-image-container img')) {
                modalImg.src = e.target.src;
                modal.classList.add('active');
            }
        });
    }

    createNewRun() {
        if (!this.selectedDataSource) {
            alert('Please select a data source first');
            return;
        }

        const runId = `run_${this.runCounter++}`;
        const runData = {
            id: runId,
            name: `Run ${this.runCounter - 1}`,
            dataSource: this.selectedDataSource,
            serverRunId: null, // Will be set after first API call
            results: {}
        };

        this.runs.set(runId, runData);
        this.createRunTab(runData);
        this.showRun(runId);
    }

    createRunTab(runData) {
        const tabsContainer = document.getElementById('run-tabs');

        const tab = document.createElement('div');
        tab.className = 'run-tab';
        tab.dataset.runId = runData.id;
        tab.innerHTML = `
            <span class="run-tab-name">${runData.name}</span>
            <button class="run-tab-close" title="Close tab">&times;</button>
        `;

        // Tab click
        tab.querySelector('.run-tab-name').addEventListener('click', () => {
            this.showRun(runData.id);
        });

        // Close button
        tab.querySelector('.run-tab-close').addEventListener('click', (e) => {
            e.stopPropagation();
            this.closeRun(runData.id);
        });

        tabsContainer.appendChild(tab);
    }

    showRun(runId) {
        // Update active tab
        document.querySelectorAll('.run-tab').forEach(tab => {
            tab.classList.toggle('active', tab.dataset.runId === runId);
        });

        this.activeRunId = runId;
        const runData = this.runs.get(runId);

        // Clone pipeline steps template
        const content = document.getElementById('pipeline-content');
        const template = document.getElementById('pipeline-steps-template');

        // Clear and add pipeline steps
        content.innerHTML = '';
        const steps = template.content.cloneNode(true);
        content.appendChild(steps);

        // Restore results if any
        this.restoreRunResults(runData);

        // Setup step buttons
        this.setupStepButtons(runData);
    }

    restoreRunResults(runData) {
        // Restore images and stats from previous runs
        Object.entries(runData.results).forEach(([step, result]) => {
            this.displayStepResult(step, result);
        });
    }

    setupStepButtons(runData) {
        document.querySelectorAll('.btn-run-step').forEach(btn => {
            const stepEl = btn.closest('.pipeline-step');
            const step = parseFloat(stepEl.dataset.step);

            btn.addEventListener('click', async () => {
                await this.runUpToStep(runData, step);
            });
        });
    }

    async runUpToStep(runData, targetStep) {
        try {
            this.showLoading();

            // Gather parameters from all steps up to target
            const params = this.gatherParameters(targetStep);

            console.log(`Running up to step ${targetStep} with params:`, params);

            const response = await fetch('/api/pipeline/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    npz_path: runData.dataSource.npz_path,
                    jpg_path: runData.dataSource.jpg_path,
                    step: targetStep,
                    params: params,
                    run_id: runData.serverRunId
                })
            });

            const data = await response.json();

            if (data.status === 'ok') {
                // Store server run ID
                runData.serverRunId = data.run_id;

                // Display results
                console.log('Processing results:', data.results.length, 'results');
                data.results.forEach(result => {
                    console.log(`Processing step ${result.step}:`, result.title, 'has image:', !!result.image);
                    runData.results[result.step] = result;
                    this.displayStepResult(result.step, result);
                });
            } else {
                alert(`Error: ${data.message}\n\n${data.traceback || ''}`);
            }
        } catch (error) {
            console.error('Pipeline execution failed:', error);
            alert('Pipeline execution failed. Check console for details.');
        } finally {
            this.hideLoading();
        }
    }

    gatherParameters(upToStep) {
        const params = {};

        document.querySelectorAll('.pipeline-step').forEach(stepEl => {
            const step = parseFloat(stepEl.dataset.step);
            if (step > upToStep) return;

            stepEl.querySelectorAll('.param-input').forEach(input => {
                const paramName = input.dataset.param;

                if (input.type === 'checkbox') {
                    params[paramName] = input.checked;
                } else if (input.type === 'number') {
                    params[paramName] = parseFloat(input.value);
                } else {
                    params[paramName] = input.value;
                }
            });
        });

        // Special handling for Step 4: collect selected scales
        if (upToStep >= 4) {
            const scaleCheckboxes = document.querySelectorAll('.scale-checkbox:checked');
            if (scaleCheckboxes.length > 0) {
                const selectedSigmas = Array.from(scaleCheckboxes).map(cb => cb.dataset.sigma);
                params['selected_sigmas'] = selectedSigmas.join(',');
            }
        }

        return params;
    }

    displayStepResult(step, result) {
        console.log(`displayStepResult called for step ${step}`);
        const stepEl = document.querySelector(`.pipeline-step[data-step="${step}"]`);
        if (!stepEl) {
            console.error(`Step element not found for step ${step}`);
            return;
        }
        console.log(`Step element found for step ${step}`);

        const imageContainer = stepEl.querySelector('.step-image-container');
        const statsContainer = stepEl.querySelector('.step-stats');

        // Display image
        if (result.image) {
            console.log(`Inserting image for step ${step}, image length:`, result.image.length);
            // Clear container first to force re-render
            imageContainer.innerHTML = '';
            // Create new image element
            const img = document.createElement('img');
            img.src = `data:image/png;base64,${result.image}`;
            img.alt = result.title;
            // Force browser to re-decode by using a unique key
            img.dataset.updateKey = Date.now();
            imageContainer.appendChild(img);
        } else {
            console.warn(`No image in result for step ${step}`);
        }

        // Display stats
        if (result.stats) {
            // Clear first
            statsContainer.innerHTML = '';
            const grid = document.createElement('div');
            grid.className = 'stats-grid';

            Object.entries(result.stats).forEach(([key, value]) => {
                const stat = document.createElement('div');
                stat.className = 'stat-item';

                // Handle object values (like kept_blob_properties)
                let displayValue = value;
                if (typeof value === 'object' && value !== null) {
                    displayValue = JSON.stringify(value, null, 2);
                }

                stat.innerHTML = `
                    <span class="stat-label">${this.formatLabel(key)}:</span>
                    <span class="stat-value">${displayValue}</span>
                `;
                grid.appendChild(stat);
            });

            statsContainer.appendChild(grid);
        }

        // Special handling for Step 3: populate scale checkboxes in Step 4
        if (step == 3 && result.stats && result.stats.scales) {
            this.populateScaleCheckboxes(result.stats.scales);
        }

        // Mark step as completed
        stepEl.classList.add('completed');
    }

    populateScaleCheckboxes(scalesString) {
        // Parse scales from comma-separated string (e.g., "1.5, 2.0, 2.5, 3.0")
        const scales = scalesString.split(',').map(s => s.trim()).filter(s => s);

        const container = document.getElementById('scale-selection-container');
        if (!container) return;

        // Clear container
        container.innerHTML = '';

        // Add "Select All" checkbox
        const selectAllDiv = document.createElement('div');
        selectAllDiv.style.marginBottom = '10px';
        selectAllDiv.style.paddingBottom = '10px';
        selectAllDiv.style.borderBottom = '1px solid #444';
        selectAllDiv.innerHTML = `
            <label style="color: #06ffa5; font-weight: bold;">
                <input type="checkbox" id="select-all-scales" checked>
                Select All Scales
            </label>
        `;
        container.appendChild(selectAllDiv);

        // Add individual scale checkboxes
        scales.forEach(scale => {
            const div = document.createElement('div');
            div.style.marginBottom = '5px';
            div.innerHTML = `
                <label>
                    <input type="checkbox" class="scale-checkbox" data-sigma="${scale}" checked>
                    σ = ${scale} pixels
                </label>
            `;
            container.appendChild(div);
        });

        // Add "Select All" functionality
        const selectAllCheckbox = document.getElementById('select-all-scales');
        const scaleCheckboxes = container.querySelectorAll('.scale-checkbox');

        selectAllCheckbox.addEventListener('change', function() {
            scaleCheckboxes.forEach(cb => {
                cb.checked = selectAllCheckbox.checked;
            });
        });

        // Update "Select All" when individual boxes change
        scaleCheckboxes.forEach(cb => {
            cb.addEventListener('change', function() {
                const allChecked = Array.from(scaleCheckboxes).every(c => c.checked);
                selectAllCheckbox.checked = allChecked;
            });
        });
    }

    formatLabel(key) {
        return key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    }

    closeRun(runId) {
        if (this.runs.size === 1) {
            // Don't close the last tab
            return;
        }

        // Remove tab
        const tab = document.querySelector(`.run-tab[data-run-id="${runId}"]`);
        if (tab) tab.remove();

        // Remove run data
        this.runs.delete(runId);

        // Show another run
        if (this.activeRunId === runId) {
            const firstRunId = this.runs.keys().next().value;
            this.showRun(firstRunId);
        }
    }

    showLoading() {
        document.getElementById('loading-overlay').style.display = 'flex';
    }

    hideLoading() {
        document.getElementById('loading-overlay').style.display = 'none';
    }
}

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.pipelineManager = new PipelineManager();
});
