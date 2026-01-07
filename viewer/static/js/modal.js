// Modal state
const ModalState = {
    currentSection: null,
    currentIndex: 0,
    zoomLevel: 1,
    isDragging: false,
    startX: 0,
    startY: 0,
    scrollLeft: 0,
    scrollTop: 0
};

// Open modal
function openModal(section, imageIndex) {
    ModalState.currentSection = section;
    ModalState.currentIndex = imageIndex;
    ModalState.zoomLevel = 1;

    const modal = document.getElementById('image-modal');
    const image = section.images[imageIndex];

    // Set image
    const modalImg = document.getElementById('modal-image');
    modalImg.src = `/images/${image.filename}`;
    modalImg.style.transform = 'scale(1)';

    // Set info
    document.getElementById('modal-title').textContent = image.label;
    document.getElementById('modal-description').textContent = image.description || '';

    const dims = image.dimensions && image.dimensions[0] > 0
        ? `${image.dimensions[0]} × ${image.dimensions[1]}`
        : 'Unknown';
    document.getElementById('modal-dimensions').textContent = `📐 ${dims}`;

    const size = image.filesize ? formatFileSize(image.filesize) : 'Unknown';
    document.getElementById('modal-filesize').textContent = `💾 ${size}`;

    // Show/hide navigation buttons
    const prevBtn = modal.querySelector('.modal-prev');
    const nextBtn = modal.querySelector('.modal-next');

    prevBtn.style.display = imageIndex > 0 ? 'flex' : 'none';
    nextBtn.style.display = imageIndex < section.images.length - 1 ? 'flex' : 'none';

    modal.classList.add('active');

    // Setup modal event listeners
    setupModalEventListeners();
}

// Close modal
function closeModal() {
    const modal = document.getElementById('image-modal');
    modal.classList.remove('active');

    // Reset zoom
    ModalState.zoomLevel = 1;
    document.getElementById('modal-image').style.transform = 'scale(1)';
}

// Navigate to previous image
function modalPrev() {
    if (ModalState.currentIndex > 0) {
        ModalState.currentIndex--;
        openModal(ModalState.currentSection, ModalState.currentIndex);
    }
}

// Navigate to next image
function modalNext() {
    if (ModalState.currentIndex < ModalState.currentSection.images.length - 1) {
        ModalState.currentIndex++;
        openModal(ModalState.currentSection, ModalState.currentIndex);
    }
}

// Zoom in
function zoomIn() {
    ModalState.zoomLevel = Math.min(ModalState.zoomLevel + 0.25, 3);
    applyZoom();
}

// Zoom out
function zoomOut() {
    ModalState.zoomLevel = Math.max(ModalState.zoomLevel - 0.25, 0.5);
    applyZoom();
}

// Reset zoom
function zoomReset() {
    ModalState.zoomLevel = 1;
    applyZoom();
}

// Apply zoom
function applyZoom() {
    const img = document.getElementById('modal-image');
    img.style.transformOrigin = 'center center';
    img.style.transform = `scale(${ModalState.zoomLevel})`;

    const modal = document.getElementById('image-modal');
    const container = modal.querySelector('.modal-image-container');
    container.style.cursor = ModalState.zoomLevel > 1 ? 'grab' : 'default';
}

// Setup modal event listeners (called once per modal open)
function setupModalEventListeners() {
    const modal = document.getElementById('image-modal');

    // Remove old listeners by cloning
    const closeBtn = modal.querySelector('.modal-close');
    const newCloseBtn = closeBtn.cloneNode(true);
    closeBtn.replaceWith(newCloseBtn);
    newCloseBtn.addEventListener('click', closeModal);

    const prevBtn = modal.querySelector('.modal-prev');
    const newPrevBtn = prevBtn.cloneNode(true);
    prevBtn.replaceWith(newPrevBtn);
    newPrevBtn.addEventListener('click', modalPrev);

    const nextBtn = modal.querySelector('.modal-next');
    const newNextBtn = nextBtn.cloneNode(true);
    nextBtn.replaceWith(newNextBtn);
    newNextBtn.addEventListener('click', modalNext);

    const backdrop = modal.querySelector('.modal-backdrop');
    const newBackdrop = backdrop.cloneNode(true);
    backdrop.replaceWith(newBackdrop);
    newBackdrop.addEventListener('click', closeModal);

    // Zoom controls
    document.getElementById('zoom-in-btn').onclick = zoomIn;
    document.getElementById('zoom-out-btn').onclick = zoomOut;
    document.getElementById('zoom-reset-btn').onclick = zoomReset;

    // Keyboard navigation
    const keyHandler = (e) => {
        if (!modal.classList.contains('active')) return;

        switch (e.key) {
            case 'Escape':
                closeModal();
                break;
            case 'ArrowLeft':
                modalPrev();
                break;
            case 'ArrowRight':
                modalNext();
                break;
            case '+':
            case '=':
                zoomIn();
                break;
            case '-':
                zoomOut();
                break;
            case '0':
                zoomReset();
                break;
        }
    };

    document.removeEventListener('keydown', keyHandler);
    document.addEventListener('keydown', keyHandler);

    // Mouse wheel zoom - smooth zoom towards cursor
    const img = document.getElementById('modal-image');
    const container = modal.querySelector('.modal-image-container');

    const wheelHandler = (e) => {
        if (!modal.classList.contains('active')) return;

        e.preventDefault();

        // Get mouse position relative to image
        const rect = img.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        // Calculate mouse position as percentage
        const xPercent = (x / rect.width) * 100;
        const yPercent = (y / rect.height) * 100;

        // Smooth zoom based on wheel delta
        const zoomSpeed = 0.001;
        const delta = -e.deltaY * zoomSpeed;
        const oldZoom = ModalState.zoomLevel;
        ModalState.zoomLevel = Math.max(0.5, Math.min(5, ModalState.zoomLevel + delta));

        // Set transform origin to mouse position
        img.style.transformOrigin = `${xPercent}% ${yPercent}%`;

        // Apply zoom
        img.style.transform = `scale(${ModalState.zoomLevel})`;

        // Update cursor
        container.style.cursor = ModalState.zoomLevel > 1 ? 'grab' : 'default';
    };

    img.removeEventListener('wheel', wheelHandler);
    img.addEventListener('wheel', wheelHandler, { passive: false });

    // Drag to pan when zoomed

    container.onmousedown = (e) => {
        if (ModalState.zoomLevel <= 1) return;

        ModalState.isDragging = true;
        ModalState.startX = e.pageX - container.offsetLeft;
        ModalState.startY = e.pageY - container.offsetTop;
        ModalState.scrollLeft = container.scrollLeft;
        ModalState.scrollTop = container.scrollTop;

        container.style.cursor = 'grabbing';
    };

    container.onmouseleave = () => {
        ModalState.isDragging = false;
        container.style.cursor = 'default';
    };

    container.onmouseup = () => {
        ModalState.isDragging = false;
        container.style.cursor = ModalState.zoomLevel > 1 ? 'grab' : 'default';
    };

    container.onmousemove = (e) => {
        if (!ModalState.isDragging) return;

        e.preventDefault();
        const x = e.pageX - container.offsetLeft;
        const y = e.pageY - container.offsetTop;
        const walkX = (x - ModalState.startX) * 2;
        const walkY = (y - ModalState.startY) * 2;

        container.scrollLeft = ModalState.scrollLeft - walkX;
        container.scrollTop = ModalState.scrollTop - walkY;
    };
}
