// Comparison modal state
const ComparisonState = {
    syncZoom: true,
    zoomLevel: 1
};

// Open comparison modal
function openComparisonModal() {
    if (AppState.selectedImages.size < 2) {
        showNotification('Please select at least 2 images to compare');
        return;
    }

    if (AppState.selectedImages.size > 4) {
        showNotification('Maximum 4 images can be compared at once');
        return;
    }

    const modal = document.getElementById('comparison-modal');
    const grid = document.getElementById('comparison-grid');

    // Clear previous content
    grid.innerHTML = '';

    // Set grid columns based on number of images
    const numImages = AppState.selectedImages.size;
    grid.className = 'comparison-grid';

    if (numImages === 2) {
        grid.classList.add('cols-2');
    } else if (numImages === 3) {
        grid.classList.add('cols-3');
    } else if (numImages === 4) {
        grid.classList.add('cols-4');
    }

    // Create comparison items
    const selectedArray = Array.from(AppState.selectedImages);

    selectedArray.forEach(imageId => {
        const data = getImageById(imageId);
        if (!data) return;

        const { image, section } = data;

        const item = document.createElement('div');
        item.className = 'comparison-item';

        const header = document.createElement('div');
        header.className = 'comparison-item-header';
        header.textContent = `${section.title}: ${image.label}`;

        const imageContainer = document.createElement('div');
        imageContainer.className = 'comparison-item-image';

        const img = document.createElement('img');
        img.src = `/images/${image.filename}`;
        img.alt = image.label;
        img.style.transform = 'scale(1)';
        img.dataset.imageId = imageId;

        imageContainer.appendChild(img);

        item.appendChild(header);
        item.appendChild(imageContainer);

        grid.appendChild(item);
    });

    modal.classList.add('active');

    // Setup comparison event listeners
    setupComparisonEventListeners();
}

// Close comparison modal
function closeComparisonModal() {
    const modal = document.getElementById('comparison-modal');
    modal.classList.remove('active');

    // Reset state
    ComparisonState.zoomLevel = 1;
}

// Setup comparison modal event listeners
function setupComparisonEventListeners() {
    const modal = document.getElementById('comparison-modal');

    // Close button
    const closeBtn = modal.querySelector('.modal-close');
    const newCloseBtn = closeBtn.cloneNode(true);
    closeBtn.replaceWith(newCloseBtn);
    newCloseBtn.addEventListener('click', closeComparisonModal);

    // Backdrop
    const backdrop = modal.querySelector('.modal-backdrop');
    const newBackdrop = backdrop.cloneNode(true);
    backdrop.replaceWith(newBackdrop);
    newBackdrop.addEventListener('click', closeComparisonModal);

    // Sync zoom checkbox
    const syncCheckbox = document.getElementById('sync-zoom-checkbox');
    syncCheckbox.checked = ComparisonState.syncZoom;
    syncCheckbox.addEventListener('change', (e) => {
        ComparisonState.syncZoom = e.target.checked;
    });

    // Keyboard shortcuts
    const keyHandler = (e) => {
        if (!modal.classList.contains('active')) return;

        switch (e.key) {
            case 'Escape':
                closeComparisonModal();
                break;
            case '+':
            case '=':
                zoomComparison(0.1);
                break;
            case '-':
                zoomComparison(-0.1);
                break;
            case '0':
                resetZoomComparison();
                break;
        }
    };

    document.removeEventListener('keydown', keyHandler);
    document.addEventListener('keydown', keyHandler);

    // Mouse wheel zoom
    const images = modal.querySelectorAll('.comparison-item-image img');

    images.forEach(img => {
        const wheelHandler = (e) => {
            if (!modal.classList.contains('active')) return;

            e.preventDefault();

            const delta = e.deltaY > 0 ? -0.1 : 0.1;

            if (ComparisonState.syncZoom) {
                zoomComparison(delta);
            } else {
                // Zoom only this image
                const currentScale = parseFloat(img.style.transform.replace(/[^\d.]/g, '') || 1);
                const newScale = Math.max(0.5, Math.min(3, currentScale + delta));
                img.style.transform = `scale(${newScale})`;
            }
        };

        img.addEventListener('wheel', wheelHandler);
    });

    // Synchronized panning
    if (ComparisonState.syncZoom) {
        setupSynchronizedPanning(modal);
    }
}

// Zoom all comparison images
function zoomComparison(delta) {
    ComparisonState.zoomLevel = Math.max(0.5, Math.min(3, ComparisonState.zoomLevel + delta));

    const modal = document.getElementById('comparison-modal');
    const images = modal.querySelectorAll('.comparison-item-image img');

    images.forEach(img => {
        img.style.transform = `scale(${ComparisonState.zoomLevel})`;
    });
}

// Reset zoom for comparison
function resetZoomComparison() {
    ComparisonState.zoomLevel = 1;

    const modal = document.getElementById('comparison-modal');
    const images = modal.querySelectorAll('.comparison-item-image img');

    images.forEach(img => {
        img.style.transform = 'scale(1)';
    });
}

// Setup synchronized panning
function setupSynchronizedPanning(modal) {
    const containers = modal.querySelectorAll('.comparison-item-image');

    let isPanning = false;
    let startX = 0;
    let startY = 0;
    let scrollLefts = [];
    let scrollTops = [];

    containers.forEach((container, index) => {
        container.style.overflow = 'auto';
        container.style.cursor = 'grab';

        container.addEventListener('mousedown', (e) => {
            if (!ComparisonState.syncZoom) return;

            isPanning = true;
            startX = e.pageX;
            startY = e.pageY;

            // Store initial scroll positions
            scrollLefts = Array.from(containers).map(c => c.scrollLeft);
            scrollTops = Array.from(containers).map(c => c.scrollTop);

            containers.forEach(c => c.style.cursor = 'grabbing');
        });

        container.addEventListener('mousemove', (e) => {
            if (!isPanning || !ComparisonState.syncZoom) return;

            e.preventDefault();

            const walkX = (e.pageX - startX) * 2;
            const walkY = (e.pageY - startY) * 2;

            // Apply same scroll offset to all containers
            containers.forEach((c, i) => {
                c.scrollLeft = scrollLefts[i] - walkX;
                c.scrollTop = scrollTops[i] - walkY;
            });
        });

        container.addEventListener('mouseup', () => {
            isPanning = false;
            containers.forEach(c => c.style.cursor = 'grab');
        });

        container.addEventListener('mouseleave', () => {
            isPanning = false;
            containers.forEach(c => c.style.cursor = 'grab');
        });
    });
}
