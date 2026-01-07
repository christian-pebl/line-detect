// Create section element
function createSectionElement(section) {
    const sectionDiv = document.createElement('div');
    sectionDiv.className = `section ${section.collapsed ? 'collapsed' : ''}`;
    sectionDiv.dataset.sectionId = section.id;

    // Header
    const header = document.createElement('div');
    header.className = 'section-header';
    header.innerHTML = `
        <span class="section-toggle">▼</span>
        <div class="section-info">
            <h2 class="section-title">${section.title}</h2>
            <p class="section-description">${section.description}</p>
        </div>
        <div class="section-meta">
            <span>⏱️ ${formatTimestamp(section.timestamp)}</span>
            <span>📸 ${section.images.length} image${section.images.length !== 1 ? 's' : ''}</span>
        </div>
    `;

    header.addEventListener('click', () => {
        toggleSection(section.id);
    });

    // Content
    const content = document.createElement('div');
    content.className = 'section-content';

    const grid = document.createElement('div');
    grid.className = 'image-grid';

    section.images.forEach((image, index) => {
        const tile = createImageTile(image, section, index);
        grid.appendChild(tile);
    });

    content.appendChild(grid);

    sectionDiv.appendChild(header);
    sectionDiv.appendChild(content);

    return sectionDiv;
}

// Create image tile element
function createImageTile(image, section, index) {
    const tile = document.createElement('div');
    tile.className = 'image-tile';
    tile.dataset.imageId = image.id;
    tile.dataset.sectionId = section.id;
    tile.dataset.index = index;

    // Checkbox
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.className = 'tile-checkbox';
    checkbox.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleImageSelection(image.id, tile);
    });

    // Image container
    const imgContainer = document.createElement('div');
    imgContainer.className = 'tile-image-container';

    const img = document.createElement('img');
    img.className = 'tile-image';
    img.src = `/thumbnails/${image.thumbnail.split('/').pop()}`;
    img.alt = image.label;
    img.loading = 'lazy';

    imgContainer.appendChild(img);

    // Info
    const info = document.createElement('div');
    info.className = 'tile-info';

    const label = document.createElement('div');
    label.className = 'tile-label';
    label.textContent = image.label;

    const description = document.createElement('div');
    description.className = 'tile-description';
    description.textContent = image.description || '';

    const metadata = document.createElement('div');
    metadata.className = 'tile-metadata';

    if (image.dimensions && image.dimensions[0] > 0) {
        const dims = document.createElement('span');
        dims.textContent = `${image.dimensions[0]}×${image.dimensions[1]}`;
        metadata.appendChild(dims);
    }

    if (image.filesize) {
        const size = document.createElement('span');
        size.textContent = formatFileSize(image.filesize);
        metadata.appendChild(size);
    }

    info.appendChild(label);
    if (image.description) {
        info.appendChild(description);
    }
    info.appendChild(metadata);

    tile.appendChild(checkbox);
    tile.appendChild(imgContainer);
    tile.appendChild(info);

    // Click to view
    tile.addEventListener('click', (e) => {
        if (e.target !== checkbox) {
            openModal(section, index);
        }
    });

    return tile;
}

// Toggle section collapsed state
function toggleSection(sectionId) {
    const section = AppState.sections.find(s => s.id === sectionId);
    if (!section) return;

    section.collapsed = !section.collapsed;

    const sectionEl = document.querySelector(`[data-section-id="${sectionId}"]`);
    if (sectionEl) {
        sectionEl.classList.toggle('collapsed');
    }

    savePreferences();
}

// Toggle image selection
function toggleImageSelection(imageId, tileElement) {
    if (AppState.selectedImages.has(imageId)) {
        AppState.selectedImages.delete(imageId);
        tileElement.classList.remove('selected');
    } else {
        // Limit to 4 images
        if (AppState.selectedImages.size >= 4) {
            showNotification('Maximum 4 images can be selected for comparison');
            return;
        }

        AppState.selectedImages.add(imageId);
        tileElement.classList.add('selected');
    }

    updateSelectionUI();
}

// Get image data by ID
function getImageById(imageId) {
    for (const section of AppState.sections) {
        const image = section.images.find(img => img.id === imageId);
        if (image) {
            return { image, section };
        }
    }
    return null;
}

// Get all images from a section
function getImagesFromSection(sectionId) {
    const section = AppState.sections.find(s => s.id === sectionId);
    return section ? section.images : [];
}
