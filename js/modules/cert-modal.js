/**
 * cert-modal.js
 * Certification accordion, live search, and fast PDF modal previewer
 */

export function initCertificates(lang = 'es') {
    const certSearchInput = document.getElementById('cert-search');
    const headers = document.querySelectorAll('.cert-header-btn');
    const certModal = document.getElementById('cert-modal');
    const certModalClose = document.getElementById('cert-modal-close');
    let debounceTimer;

    const i18n = {
        es: {
            openNewTab: 'Abrir en pestaña nueva',
            downloadPdf: 'Descargar PDF Oficial'
        },
        en: {
            openNewTab: 'Open in new tab',
            downloadPdf: 'Download Official PDF'
        }
    };

    const text = i18n[lang] || i18n.es;

    // 1. Accordion Toggle
    headers.forEach(header => {
        header.addEventListener('click', () => {
            const block = header.closest('.cert-category-block');
            if (!block) return;
            const isCurrentlyActive = block.classList.contains('active');
            block.classList.toggle('active', !isCurrentlyActive);
            header.setAttribute('aria-expanded', String(!isCurrentlyActive));
        });
    });

    // 2. Certificate Live Search
    if (certSearchInput) {
        certSearchInput.addEventListener('input', () => {
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(() => {
                const query = certSearchInput.value.toLowerCase().trim();
                const blocks = document.querySelectorAll('.cert-category-block');

                blocks.forEach(block => {
                    const cards = block.querySelectorAll('.cert-download-card');
                    let visibleCount = 0;

                    cards.forEach(card => {
                        const title = card.textContent.toLowerCase();
                        if (!query || title.includes(query)) {
                            card.style.display = 'flex';
                            visibleCount++;
                        } else {
                            card.style.display = 'none';
                        }
                    });

                    if (query && visibleCount > 0) {
                        block.classList.add('active');
                    } else if (!query) {
                        block.classList.remove('active');
                    }
                });
            }, 200);
        });
    }

    // 3. Intercept Clicks on All 45 Certificates for Quick Modal Preview
    document.querySelectorAll('.cert-download-card').forEach(card => {
        card.addEventListener('click', (e) => {
            e.preventDefault();
            const pdfUrl = card.getAttribute('href');
            const title = card.querySelector('span') ? card.querySelector('span').textContent.trim() : pdfUrl;
            openCertModal(pdfUrl, title, text);
        });
    });

    if (certModalClose) certModalClose.addEventListener('click', closeCertModal);

    if (certModal) {
        certModal.addEventListener('click', (e) => {
            if (e.target.id === 'cert-modal') closeCertModal();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeCertModal();
    });
}

export function openCertModal(pdfUrl, certTitle, text) {
    const modal = document.getElementById('cert-modal');
    const titleElem = document.getElementById('cert-modal-title');
    const contentElem = document.getElementById('cert-modal-content');
    if (!modal || !titleElem || !contentElem) return;

    titleElem.textContent = certTitle;
    contentElem.innerHTML = `
        <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 0.75rem; word-break: break-all;">
            <strong style="color: var(--text-primary);">${certTitle}</strong>
        </div>
        <iframe class="cert-pdf-iframe" src="${pdfUrl}#toolbar=0&navpanes=0" title="${certTitle}" loading="lazy"></iframe>
        <div class="cert-modal-actions">
            <a href="${pdfUrl}" target="_blank" rel="noopener noreferrer" class="btn btn-secondary">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>
                ${text.openNewTab}
            </a>
            <a href="${pdfUrl}" class="btn btn-primary" download>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                ${text.downloadPdf}
            </a>
        </div>
    `;

    modal.style.display = 'block';
    document.body.style.overflow = 'hidden';
}

export function closeCertModal() {
    const modal = document.getElementById('cert-modal');
    const contentElem = document.getElementById('cert-modal-content');
    if (modal) {
        modal.style.display = 'none';
        document.body.style.overflow = 'auto';
        if (contentElem) {
            // Free iframe memory immediately
            const iframe = contentElem.querySelector('iframe');
            if (iframe) iframe.src = '';
            contentElem.innerHTML = '';
        }
    }
}
