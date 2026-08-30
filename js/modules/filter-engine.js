/**
 * filter-engine.js
 * Multi-criteria filter engine (Domain + Tech + Live Search), Dual View switcher, and Project Details modal
 */

export function initProjectSearch(projects, lang = 'es') {
    const searchInput = document.getElementById('project-search');
    const domainFilterBtns = document.querySelectorAll('[data-filter-domain]');
    const techFilterBtns = document.querySelectorAll('[data-filter-tech]');
    const projectCount = document.getElementById('project-count');
    const projectGrid = document.getElementById('project-grid');
    const tableBody = document.getElementById('project-table-body');
    const viewGridBtn = document.getElementById('view-grid-btn');
    const viewTableBtn = document.getElementById('view-table-btn');
    const tableContainer = document.getElementById('project-table-container');

    if (!projectGrid || !projectCount) return;

    let currentDomainFilter = 'all';
    let currentTechFilter = 'all';
    let currentView = 'grid'; // 'grid' | 'table'
    let debounceTimer;

    const i18n = {
        es: {
            showing: (visible, total) => `Mostrando ${visible} de ${total} proyectos`,
            viewDetails: 'Ver Detalles',
            details: 'Detalles',
            codePdf: 'Código / PDF',
            download: 'Descargar',
            downloadCodeFile: 'Descargar Código / Archivo'
        },
        en: {
            showing: (visible, total) => `Showing ${visible} of ${total} projects`,
            viewDetails: 'View Details',
            details: 'Details',
            codePdf: 'Code / PDF',
            download: 'Download',
            downloadCodeFile: 'Download Code / File'
        }
    };

    const text = i18n[lang] || i18n.es;

    // 1. Dual View Switcher Event Handlers
    if (viewGridBtn && viewTableBtn && tableContainer) {
        viewGridBtn.addEventListener('click', () => {
            currentView = 'grid';
            viewGridBtn.classList.add('active');
            viewTableBtn.classList.remove('active');
            projectGrid.style.display = 'grid';
            tableContainer.style.display = 'none';
        });

        viewTableBtn.addEventListener('click', () => {
            currentView = 'table';
            viewTableBtn.classList.add('active');
            viewGridBtn.classList.remove('active');
            projectGrid.style.display = 'none';
            tableContainer.style.display = 'block';
        });
    }

    // 2. Render Projects (Both Card Grid and Analytical Table)
    function renderProjects(filteredProjects) {
        projectGrid.innerHTML = '';
        if (tableBody) tableBody.innerHTML = '';

        filteredProjects.forEach(project => {
            // A. Render Card
            const card = document.createElement('article');
            card.className = 'project-card';
            card.innerHTML = `
                <div class="project-card-category">${project.category}</div>
                <h3 class="project-card-title">${project.title}</h3>
                <p class="project-card-desc">${project.description}</p>
                <div class="project-tag-list">
                    ${project.technologies.map(tech => `<span class="tag-item">${tech}</span>`).join('')}
                </div>
                <div class="project-card-actions">
                    <button class="btn btn-primary" data-action="open-project" data-id="${project.id}">
                        ${text.viewDetails}
                    </button>
                    <a href="${project.github}" class="btn btn-secondary" download>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                        ${text.codePdf}
                    </a>
                </div>
            `;
            projectGrid.appendChild(card);

            // B. Render Table Row (Data Grid)
            if (tableBody) {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><span class="table-id-badge">#${String(project.id).padStart(2, '0')}</span></td>
                    <td>
                        <div class="table-proj-title">${project.title}</div>
                        <div class="table-proj-desc">${project.description}</div>
                    </td>
                    <td><span class="table-domain-tag">${project.category}</span></td>
                    <td>
                        <div style="display: flex; flex-wrap: wrap; gap: 0.3rem; max-width: 260px;">
                            ${project.technologies.slice(0, 3).map(tech => `<span class="tag-item" style="font-size: 0.7rem; padding: 0.1rem 0.4rem;">${tech}</span>`).join('')}
                            ${project.technologies.length > 3 ? `<span class="tag-item" style="font-size: 0.7rem; padding: 0.1rem 0.4rem;">+${project.technologies.length - 3}</span>` : ''}
                        </div>
                    </td>
                    <td>
                        <div class="table-actions">
                            <button class="btn btn-secondary" style="padding: 0.35rem 0.65rem; font-size: 0.78rem;" data-action="open-project" data-id="${project.id}">
                                ${text.details}
                            </button>
                            <a href="${project.github}" class="btn btn-primary" style="padding: 0.35rem 0.65rem; font-size: 0.78rem;" download>
                                ${text.download}
                            </a>
                        </div>
                    </td>
                `;
                tableBody.appendChild(tr);
            }
        });

        projectCount.textContent = text.showing(filteredProjects.length, projects.length);
    }

    renderProjects(projects);

    // 3. Multi-Criteria Combined Filter Logic
    function filterProjects() {
        const searchTerm = (searchInput ? searchInput.value.toLowerCase().trim() : '');
        const filtered = projects.filter(project => {
            // Text Search
            const matchesSearch = !searchTerm || 
                project.title.toLowerCase().includes(searchTerm) ||
                project.description.toLowerCase().includes(searchTerm) ||
                (project.details && project.details.toLowerCase().includes(searchTerm)) ||
                project.technologies.some(tech => tech.toLowerCase().includes(searchTerm)) ||
                project.category.toLowerCase().includes(searchTerm);

            // Domain / Category Filter
            const matchesDomain = currentDomainFilter === 'all' || 
                project.category.toLowerCase().includes(currentDomainFilter.toLowerCase()) ||
                (currentDomainFilter === 'predictivos' && (project.category.includes('Predictivos') || project.category.includes('AutoML') || project.category.includes('Modelos'))) ||
                (currentDomainFilter === 'deep-learning' && project.category.includes('Deep Learning')) ||
                (currentDomainFilter === 'causal' && (project.category.includes('Causal') || project.category.includes('XAI'))) ||
                (currentDomainFilter === 'bi' && project.category.includes('Business Intelligence')) ||
                (currentDomainFilter === 'simulacion' && project.category.includes('Simulación')) ||
                (currentDomainFilter === 'estadistica' && project.category.includes('Estadístico')) ||
                (currentDomainFilter === 'optimizacion' && project.category.includes('Optimización'));

            // Technology Filter
            const matchesTech = currentTechFilter === 'all' || 
                project.technologies.some(t => {
                    const techLower = t.toLowerCase();
                    const filterLower = currentTechFilter.toLowerCase();
                    if (filterLower === 'python') return techLower.includes('python');
                    if (filterLower === 'power-bi') return techLower.includes('power bi') || techLower.includes('dax') || techLower.includes('bi');
                    if (filterLower === 'r') return techLower === 'r' || techLower.startsWith('r ');
                    if (filterLower === 'sql') return techLower.includes('sql');
                    if (filterLower === 'machine-learning') return techLower.includes('ml') || techLower.includes('machine learning') || techLower.includes('xgboost') || techLower.includes('sklearn');
                    if (filterLower === 'javascript') return techLower.includes('javascript') || techLower.includes('react') || techLower.includes('vega');
                    return techLower.includes(filterLower);
                });

            return matchesSearch && matchesDomain && matchesTech;
        });

        renderProjects(filtered);
    }

    if (searchInput) {
        searchInput.addEventListener('input', () => {
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(filterProjects, 250);
        });
    }

    domainFilterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            domainFilterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentDomainFilter = btn.dataset.filterDomain;
            filterProjects();
        });
    });

    techFilterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            techFilterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentTechFilter = btn.dataset.filterTech;
            filterProjects();
        });
    });

    // 4. Modal Event Delegation
    document.addEventListener('click', (e) => {
        const target = e.target.closest('[data-action="open-project"]');
        if (target) {
            const id = parseInt(target.getAttribute('data-id'), 10);
            openProjectModal(id, projects, text);
        }
    });

    const modalCloseBtn = document.getElementById('modal-close');
    if (modalCloseBtn) modalCloseBtn.addEventListener('click', closeProjectModal);

    const projectModal = document.getElementById('project-modal');
    if (projectModal) {
        projectModal.addEventListener('click', (e) => {
            if (e.target.id === 'project-modal') closeProjectModal();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeProjectModal();
    });
}

export function openProjectModal(projectId, projects, text) {
    const project = projects.find(p => p.id === projectId);
    if (!project) return;

    const modal = document.getElementById('project-modal');
    const modalTitle = document.getElementById('modal-title');
    const modalContent = document.getElementById('modal-content');

    if (!modal || !modalTitle || !modalContent) return;

    modalTitle.textContent = project.title;
    modalContent.innerHTML = `
        <div class="project-card-category" style="margin-bottom: 0.8rem;">${project.category}</div>
        <div class="project-tag-list">
            ${project.technologies.map(tech => `<span class="tag-item">${tech}</span>`).join('')}
        </div>
        <p class="modal-desc">${project.details || project.description}</p>
        <div style="margin-top: 1.5rem; display: flex; gap: 0.75rem;">
            <a href="${project.github}" class="btn btn-primary" download>
                ${text.downloadCodeFile}
            </a>
        </div>
    `;

    modal.style.display = 'block';
    document.body.style.overflow = 'hidden';
}

export function closeProjectModal() {
    const modal = document.getElementById('project-modal');
    if (modal) {
        modal.style.display = 'none';
        document.body.style.overflow = 'auto';
    }
}
