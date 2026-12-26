/**
 * js/app.js
 * Universal portfolio controller for Manuel Verdejo García.
 * Runs seamlessly on both GitHub Pages (HTTPS) and local file:// protocols.
 */
(function () {
    'use strict';

    var EMAIL_ADDRESS = 'manuelverdejo2000@gmail.com';
    var ASSET_VERSION = '20261226c';
    var lastFocusedElement = null;
    var activeCertNav = null;

    function withAssetVersion(url) {
        if (!url) return url;
        if (/^(?:https?:|data:|mailto:|#)/i.test(url)) return url;
        if (url.indexOf('?') !== -1) return url;
        return url + '?v=' + ASSET_VERSION;
    }

    var I18N = {
        es: {
            showing: function (visible, total) { return 'Mostrando ' + visible + ' de ' + total + ' proyectos'; },
            showingCurated: function (applied, academic) { return 'Mostrando ' + applied + ' proyectos aplicados (+ ' + academic + ' prácticas académicas)'; },
            viewDetails: 'Detalles',
            details: 'Detalles',
            liveDemo: 'Ver demo',
            liveBadge: 'Demo',
            viewReport: 'Ver informe',
            downloadPbix: 'Descargar .pbix',
            downloadXlsx: 'Descargar .xlsx',
            github: 'GitHub',
            viewOnGithub: 'Ver en GitHub',
            openDemo: 'Abrir demo',
            viewManualPdf: 'Manual PDF',
            copyLink: 'Copiar enlace',
            linkCopied: 'Enlace del proyecto copiado al portapapeles',
            overviewWhat: 'Resumen',
            overviewHow: 'Cómo está hecho',
            overviewStack: 'Herramientas',
            caseProblem: 'Contexto',
            caseSolution: 'Enfoque',
            caseImpact: 'Resultados',
            emptyProjectsTitle: 'No se encontraron proyectos',
            emptyProjectsDesc: 'Prueba ajustando los filtros de dominio, tecnología o búsqueda.',
            resetFilters: 'Restablecer filtros',
            emptyCertsTitle: 'No hay certificaciones que coincidan',
            emptyCertsDesc: 'Prueba con otro término de búsqueda (ej. Python, Power BI, SQL, Google).',
            certsCount: function (n) { return n === 1 ? '1 certificación' : n + ' certificaciones'; },
            openNewTab: 'Abrir en pestaña nueva',
            downloadPdf: 'Descargar PDF',
            openFullImage: 'Abrir imagen completa',
            prevProject: '← Anterior',
            nextProject: 'Siguiente →',
            expandAll: 'Expandir todo',
            collapseAll: 'Contraer todo',
            showingCerts: function (v, t) { return 'Mostrando ' + v + ' de ' + t + ' certificaciones'; },
            emailCopied: 'Correo copiado al portapapeles: ' + EMAIL_ADDRESS
        },
        en: {
            showing: function (visible, total) { return 'Showing ' + visible + ' of ' + total + ' projects'; },
            showingCurated: function (applied, academic) { return 'Showing ' + applied + ' applied projects (+ ' + academic + ' academic exercises)'; },
            viewDetails: 'Details',
            details: 'Details',
            liveDemo: 'Open demo',
            liveBadge: 'Demo',
            viewReport: 'View report',
            downloadPbix: 'Download .pbix',
            downloadXlsx: 'Download .xlsx',
            github: 'GitHub',
            viewOnGithub: 'View on GitHub',
            openDemo: 'Open demo',
            viewManualPdf: 'PDF manual',
            copyLink: 'Copy link',
            linkCopied: 'Project link copied to clipboard',
            overviewWhat: 'Overview',
            overviewHow: 'Implementation',
            overviewStack: 'Tools',
            caseProblem: 'Context',
            caseSolution: 'Approach',
            caseImpact: 'Results',
            emptyProjectsTitle: 'No matching projects found',
            emptyProjectsDesc: 'Try adjusting the domain, tech stack, or search query.',
            resetFilters: 'Reset filters',
            emptyCertsTitle: 'No matching certifications found',
            emptyCertsDesc: 'Try another keyword (e.g., Python, Power BI, SQL, Google).',
            certsCount: function (n) { return n === 1 ? '1 certification' : n + ' certifications'; },
            openNewTab: 'Open in new tab',
            downloadPdf: 'Download PDF',
            openFullImage: 'Open full image',
            prevProject: '← Previous',
            nextProject: 'Next →',
            expandAll: 'Expand all',
            collapseAll: 'Collapse all',
            showingCerts: function (v, t) { return 'Showing ' + v + ' of ' + t + ' certifications'; },
            emailCopied: 'Email copied to clipboard: ' + EMAIL_ADDRESS
        }
    };

    function escapeHtml(str) {
        return String(str || '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function highlightText(str, query) {
        var raw = String(str || '');
        if (!query) return escapeHtml(raw);
        var escapedQuery = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        var re = new RegExp('(' + escapedQuery + ')', 'ig');
        return raw.split(re).map(function (part, idx) {
            return idx % 2 === 1
                ? '<mark class="search-mark">' + escapeHtml(part) + '</mark>'
                : escapeHtml(part);
        }).join('');
    }

    function showToast(message) {
        var toast = document.getElementById('toast-notification');
        var toastMessage = document.getElementById('toast-message');
        if (!toast || !toastMessage) return;
        toastMessage.textContent = message;
        toast.classList.add('show');
        toast.setAttribute('aria-hidden', 'false');
        if (window.PORTFOLIO_ANIMATE) window.PORTFOLIO_ANIMATE.animateToastCheck();

        clearTimeout(showToast._timer);
        showToast._timer = setTimeout(function () {
            toast.classList.remove('show');
            toast.setAttribute('aria-hidden', 'true');
        }, 3200);
    }

    function copyTextToClipboard(value, successMsg, fallbackHref, triggerBtn) {
        if (navigator.clipboard && window.isSecureContext) {
            navigator.clipboard.writeText(value).then(function () {
                showToast(successMsg);
                if (triggerBtn && window.PORTFOLIO_ANIMATE) window.PORTFOLIO_ANIMATE.animateCopySuccess(triggerBtn);
            }).catch(function () {
                if (fallbackHref) window.location.href = fallbackHref;
            });
            return;
        }
        try {
            var ta = document.createElement('textarea');
            ta.value = value;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            document.execCommand('copy');
            document.body.removeChild(ta);
            showToast(successMsg);
            if (triggerBtn && window.PORTFOLIO_ANIMATE) window.PORTFOLIO_ANIMATE.animateCopySuccess(triggerBtn);
        } catch (err) {
            if (fallbackHref) window.location.href = fallbackHref;
        }
    }

    // 1. Theme & Language Preference Controllers
    var MOON_ICON_SVG = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    var SUN_ICON_SVG = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>';

    function initThemeAndLang(currentLang) {
        var themeToggle = document.getElementById('theme-toggle');
        if (themeToggle) {
            var themeIcon = themeToggle.querySelector('.theme-icon');
            var html = document.documentElement;
            var savedTheme = localStorage.getItem('theme') || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

            html.setAttribute('data-theme', savedTheme);
            themeToggle.setAttribute('aria-pressed', String(savedTheme === 'dark'));
            if (themeIcon) themeIcon.innerHTML = savedTheme === 'dark' ? SUN_ICON_SVG : MOON_ICON_SVG;

            themeToggle.addEventListener('click', function () {
                var currentTheme = html.getAttribute('data-theme');
                var newTheme = currentTheme === 'dark' ? 'light' : 'dark';
                var applyTheme = function () {
                    html.setAttribute('data-theme', newTheme);
                    localStorage.setItem('theme', newTheme);
                    themeToggle.setAttribute('aria-pressed', String(newTheme === 'dark'));
                    if (themeIcon) themeIcon.innerHTML = newTheme === 'dark' ? SUN_ICON_SVG : MOON_ICON_SVG;
                };
                if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.transitionTheme === 'function') {
                    window.PORTFOLIO_ANIMATE.transitionTheme(themeToggle, applyTheme);
                } else {
                    applyTheme();
                }
            });
        }

        var langToggle = document.getElementById('lang-toggle');
        if (langToggle) {
            langToggle.addEventListener('click', function () {
                var nextLang = currentLang === 'es' ? 'en' : 'es';
                try {
                    localStorage.setItem('preferredLanguage', nextLang);
                } catch (err) { /* ignore storage restrictions */ }
                var baseHref = (langToggle.getAttribute('href') || '').split('?')[0].split('#')[0];
                if (baseHref) {
                    langToggle.setAttribute('href', baseHref + window.location.search + window.location.hash);
                }
            });
        }
    }

    // 3. Mobile Nav, Navbar Scroll, Back-to-Top, Smooth Scrolling
    function initNavigation() {
        var navbar = document.getElementById('navbar');
        var navToggle = document.getElementById('nav-toggle');
        var navLinks = document.getElementById('nav-links');
        var backToTopBtn = document.getElementById('back-to-top');

        if (navToggle && navLinks) {
            navToggle.addEventListener('click', function () {
                var isOpen = navLinks.classList.toggle('open');
                navToggle.setAttribute('aria-expanded', String(isOpen));
            });

            navLinks.querySelectorAll('a').forEach(function (link) {
                link.addEventListener('click', function () {
                    navLinks.classList.remove('open');
                    navToggle.setAttribute('aria-expanded', 'false');
                });
            });
        }

        window.addEventListener('scroll', function () {
            if (navbar) {
                navbar.style.boxShadow = window.scrollY > 40 ? 'var(--shadow-sm)' : 'none';
            }
            if (backToTopBtn) {
                backToTopBtn.classList.toggle('visible', window.scrollY > 300);
            }
        });

        if (backToTopBtn) {
            backToTopBtn.addEventListener('click', function () {
                if (window.PORTFOLIO_ANIMATE) {
                    window.PORTFOLIO_ANIMATE.scrollTo(0);
                } else {
                    window.scrollTo({ top: 0, behavior: 'smooth' });
                }
            });
        }

        document.querySelectorAll('a[href^="#"]').forEach(function (anchor) {
            anchor.addEventListener('click', function (e) {
                var targetId = anchor.getAttribute('href');
                if (!targetId || targetId === '#') return;
                var target = document.querySelector(targetId);
                if (target) {
                    e.preventDefault();
                    if (window.PORTFOLIO_ANIMATE) {
                        window.PORTFOLIO_ANIMATE.scrollTo(target);
                    } else {
                        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    }
                }
            });
        });
    }

    // 4. PDF Modal Controller (shared by Certificates, CV Preview & Project Manuals)
    function updateCertModalNavUI() {
        var navEl = document.getElementById('cert-modal-nav');
        var posEl = document.getElementById('cert-modal-pos');
        if (!navEl) return;
        if (activeCertNav && activeCertNav.list && activeCertNav.list.length > 1) {
            navEl.style.display = 'inline-flex';
            if (posEl) posEl.textContent = (activeCertNav.idx + 1) + ' / ' + activeCertNav.list.length;
        } else {
            navEl.style.display = 'none';
        }
    }

    function openPdfModal(pdfUrl, title, text, triggerEl, certList, certIdx, skipOpenAnim) {
        var modal = document.getElementById('cert-modal');
        var titleElem = document.getElementById('cert-modal-title');
        var contentElem = document.getElementById('cert-modal-content');
        if (!modal || !titleElem || !contentElem) return;

        if (certList && certList.length > 1 && typeof certIdx === 'number' && certIdx >= 0) {
            activeCertNav = { list: certList, idx: certIdx, text: text };
        } else {
            activeCertNav = null;
        }
        updateCertModalNavUI();

        var safeTitle = escapeHtml(title);
        var safeUrl = escapeHtml(encodeURI(pdfUrl));
        var fileName = 'document.pdf';
        try {
            fileName = decodeURIComponent(String(pdfUrl || '').split('?')[0].split('#')[0].split('/').pop() || 'document.pdf');
        } catch (err) {
            fileName = String(pdfUrl || '').split('/').pop() || 'document.pdf';
        }
        var safeFileName = escapeHtml(fileName);

        titleElem.textContent = title;
        contentElem.innerHTML =
            '<div class="cert-pdf-stage">' +
                '<div class="pdf-skeleton" aria-hidden="true">' +
                    '<div class="pdf-skel-sheet">' +
                        '<div class="skel-bone pdf-skel-kicker"></div>' +
                        '<div class="skel-bone pdf-skel-title"></div>' +
                        '<div class="skel-bone pdf-skel-line"></div>' +
                        '<div class="skel-bone pdf-skel-line pdf-skel-line-md"></div>' +
                        '<div class="skel-bone pdf-skel-line pdf-skel-line-short"></div>' +
                        '<div class="pdf-skel-divider"></div>' +
                        '<div class="skel-bone pdf-skel-line"></div>' +
                        '<div class="skel-bone pdf-skel-line pdf-skel-line-md"></div>' +
                        '<div class="pdf-skel-footer">' +
                            '<div class="skel-bone pdf-skel-sig"></div>' +
                            '<div class="skel-bone pdf-skel-seal"></div>' +
                        '</div>' +
                    '</div>' +
                '</div>' +
                '<iframe class="cert-pdf-iframe is-loading" src="' + safeUrl + '#toolbar=0&navpanes=0" title="' + safeTitle + '"></iframe>' +
            '</div>' +
            '<div class="cert-modal-actions">' +
                '<a href="' + safeUrl + '" target="_blank" rel="noopener noreferrer" class="btn btn-secondary">' +
                    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>' +
                    text.openNewTab +
                '</a>' +
                '<a href="' + safeUrl + '" class="btn btn-primary" download="' + safeFileName + '">' +
                    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>' +
                    text.downloadPdf +
                '</a>' +
            '</div>';

        if (!skipOpenAnim) {
            lastFocusedElement = document.activeElement;
            modal.style.display = 'block';
            document.body.style.overflow = 'hidden';
            if (window.PORTFOLIO_ANIMATE) window.PORTFOLIO_ANIMATE.openModal(modal, triggerEl);
            var closeBtn = document.getElementById('cert-modal-close');
            if (closeBtn) closeBtn.focus();
        } else {
            var skel = contentElem.querySelector('.pdf-skeleton');
            var iframe = contentElem.querySelector('.cert-pdf-iframe');
            var reveal = function () {
                if (iframe) iframe.classList.remove('is-loading');
                if (skel) skel.classList.add('is-hidden');
            };
            if (iframe) {
                var t = setTimeout(reveal, 700);
                var done = function () { clearTimeout(t); reveal(); };
                iframe.addEventListener('load', done, { once: true });
                iframe.addEventListener('error', done, { once: true });
            }
        }
    }

    function closePdfModal() {
        var modal = document.getElementById('cert-modal');
        var contentElem = document.getElementById('cert-modal-content');
        if (modal && modal.style.display === 'block') {
            var finishPdfClose = function () {
                modal.style.display = 'none';
                document.body.style.overflow = 'auto';
                if (contentElem) {
                    var iframe = contentElem.querySelector('iframe');
                    if (iframe) iframe.src = '';
                    contentElem.innerHTML = '';
                }
                if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
                    lastFocusedElement.focus();
                    lastFocusedElement = null;
                }
            };
            if (window.PORTFOLIO_ANIMATE) {
                window.PORTFOLIO_ANIMATE.closeModal(modal, finishPdfClose);
            } else {
                finishPdfClose();
            }
        }
    }

    // 5. Projects Engine (Featured + Filter + Dual View + Visual Gallery + Shareable URLs)
    function initProjects(projects, text) {
        var searchInput = document.getElementById('project-search');
        var domainFilterBtns = document.querySelectorAll('[data-filter-domain]');
        var techFilterBtns = document.querySelectorAll('[data-filter-tech]');
        var projectCount = document.getElementById('project-count');
        var featuredGrid = document.getElementById('featured-grid');
        var projectGrid = document.getElementById('project-grid');
        var academicArchive = document.getElementById('academic-archive');
        var academicGrid = document.getElementById('academic-project-grid');
        var tableContainer = document.getElementById('project-table-container');
        var tableBody = document.getElementById('project-table-body');
        var viewGridBtn = document.getElementById('view-grid-btn');
        var viewTableBtn = document.getElementById('view-table-btn');
        var emptyState = document.getElementById('projects-empty');

        if (!projectGrid || !projectCount) return;

        var currentDomainFilter = 'all';
        var currentTechFilter = 'all';
        var currentView = 'grid';
        var activeModalProjectId = null;
        var currentOrderedIds = [];
        var lastVisibleCount = null;
        var debounceTimer;

        function buildPrimaryAction(project, extraClass, compactStyle) {
            var styleAttr = compactStyle ? ' style="' + compactStyle + '"' : '';
            var cls = extraClass || 'inline-link';
            if (project.demoUrl) {
                return '<a href="' + escapeHtml(project.demoUrl) + '" target="_blank" rel="noopener noreferrer" class="' + cls + '"' + styleAttr + '>' +
                    text.liveDemo + ' &#8599;</a>';
            }
            if (project.downloadUrl) {
                var dlLabel = project.downloadUrl.slice(-5).toLowerCase() === '.xlsx' ? text.downloadXlsx : text.downloadPbix;
                return '<a href="' + escapeHtml(project.downloadUrl) + '" class="' + cls + '"' + styleAttr + ' download>' +
                    dlLabel + '</a>';
            }
            if (project.docsUrl && project.githubUrl && project.githubUrl.slice(-4).toLowerCase() === '.pdf') {
                return '<button type="button" class="' + cls + '"' + styleAttr + ' data-action="open-pdf" data-pdf-url="' + escapeHtml(project.docsUrl) + '" data-pdf-title="' + escapeHtml(project.title) + '">' +
                    text.viewReport + '</button>';
            }
            return '<a href="' + escapeHtml(project.githubUrl) + '" target="_blank" rel="noopener noreferrer" class="' + cls + '"' + styleAttr + '>' +
                text.github + ' &#8599;</a>';
        }

        function renderFeatured() {
            if (!featuredGrid) return;
            var featuredList = projects
                .filter(function (p) { return p.featured; })
                .sort(function (a, b) { return (a.featuredRank || 99) - (b.featuredRank || 99); });
            featuredGrid.innerHTML = '';

            featuredList.forEach(function (project) {
                var hoverLabel = project.demoUrl ? text.liveBadge : (project.category || text.viewDetails);
                var thumbHtml = project.thumbnail
                    ? '<button type="button" class="project-card-thumb" data-project-id="' + project.id + '" aria-label="' + escapeHtml(project.title) + '"><span class="thumb-hover-badge" aria-hidden="true">' + escapeHtml(hoverLabel) + '</span><img src="' + escapeHtml(withAssetVersion(project.thumbnail)) + '" alt="' + escapeHtml(project.title) + '" loading="lazy"></button>'
                    : '';
                var techInline = (project.technologies || []).slice(0, 3).join(' · ');

                var card = document.createElement('article');
                card.className = 'featured-card';
                card.innerHTML =
                    thumbHtml +
                    '<div class="project-card-body">' +
                        '<h3 class="project-card-title">' + escapeHtml(project.title) + '</h3>' +
                        '<p class="project-tech-inline">' + escapeHtml(techInline) + '</p>' +
                        '<div class="project-card-actions">' +
                            '<button type="button" class="inline-link inline-link-strong" data-project-id="' + project.id + '">' + text.viewDetails + '</button>' +
                            buildPrimaryAction(project, 'inline-link', '') +
                        '</div>' +
                    '</div>';
                featuredGrid.appendChild(card);
            });
        }

        function syncUrlState() {
            try {
                var params = new URLSearchParams();
                if (currentDomainFilter !== 'all') params.set('domain', currentDomainFilter);
                if (currentTechFilter !== 'all') params.set('tech', currentTechFilter);
                var q = searchInput ? searchInput.value.trim() : '';
                if (q) params.set('q', q);
                if (currentView !== 'grid') params.set('view', currentView);
                if (activeModalProjectId !== null) params.set('project', String(activeModalProjectId));

                var qs = params.toString();
                var nextUrl = window.location.pathname + (qs ? '?' + qs : '') + window.location.hash;
                window.history.replaceState(null, '', nextUrl);
            } catch (err) {
                /* Safe no-op under strict file:// origins */
            }
        }

        function buildShareUrl(projectId) {
            try {
                var url = new URL(window.location.href);
                url.searchParams.set('project', String(projectId));
                url.hash = 'proyectos';
                return url.toString();
            } catch (err) {
                return window.location.href.split('?')[0].split('#')[0] + '?project=' + projectId + '#proyectos';
            }
        }

        function syncViewContainers(hasResults) {
            if (!hasResults) {
                projectGrid.style.display = 'none';
                if (tableContainer) tableContainer.style.display = 'none';
                if (emptyState) emptyState.style.display = 'block';
                return;
            }
            if (emptyState) emptyState.style.display = 'none';
            if (currentView === 'table' && tableContainer) {
                projectGrid.style.display = 'none';
                tableContainer.style.display = 'block';
            } else {
                projectGrid.style.display = 'grid';
                if (tableContainer) tableContainer.style.display = 'none';
            }
        }

        function buildProjectCardElement(project) {
            var hoverLabel = project.demoUrl ? text.liveBadge : (project.category || text.viewDetails);
            var thumbHtml = project.thumbnail
                ? '<button type="button" class="project-card-thumb" data-project-id="' + project.id + '" aria-label="' + escapeHtml(project.title) + '"><span class="thumb-hover-badge" aria-hidden="true">' + escapeHtml(hoverLabel) + '</span><img src="' + escapeHtml(withAssetVersion(project.thumbnail)) + '" alt="' + escapeHtml(project.title) + '" loading="lazy"></button>'
                : '';
            var techInline = (project.technologies || []).slice(0, 3).join(' · ');

            var card = document.createElement('article');
            card.className = 'project-card';
            card.innerHTML =
                thumbHtml +
                '<div class="project-card-body">' +
                    '<h3 class="project-card-title">' + escapeHtml(project.title) + '</h3>' +
                    '<p class="project-tech-inline">' + escapeHtml(techInline) + '</p>' +
                    '<div class="project-card-actions">' +
                        '<button type="button" class="inline-link inline-link-strong" data-project-id="' + project.id + '">' +
                            text.viewDetails +
                        '</button>' +
                        buildPrimaryAction(project, 'inline-link', '') +
                    '</div>' +
                '</div>';
            return card;
        }

        function renderProjects(filteredProjects, isUnfiltered, skipAnim) {
            projectGrid.innerHTML = '';
            if (academicGrid) academicGrid.innerHTML = '';
            if (tableBody) tableBody.innerHTML = '';

            var useCuratedSplit = Boolean(isUnfiltered && academicArchive && academicGrid);
            var mainList = useCuratedSplit
                ? filteredProjects.filter(function (p) { return p.tier !== 'academic'; })
                : filteredProjects;
            var academicList = useCuratedSplit
                ? filteredProjects.filter(function (p) { return p.tier === 'academic'; })
                : [];
            currentOrderedIds = mainList.map(function (p) { return p.id; });

            mainList.forEach(function (project) {
                projectGrid.appendChild(buildProjectCardElement(project));

                if (tableBody) {
                    var tr = document.createElement('tr');
                    tr.innerHTML =
                        '<td><span class="table-id-badge">#' + String(project.id).padStart(2, '0') + '</span></td>' +
                        '<td>' +
                            '<div class="table-proj-title">' + escapeHtml(project.title) + '</div>' +
                            '<div class="table-proj-desc">' + escapeHtml(project.description) + '</div>' +
                        '</td>' +
                        '<td><span class="table-domain-tag">' + escapeHtml(project.category) + '</span></td>' +
                        '<td><span class="table-tech-text">' + escapeHtml((project.technologies || []).slice(0, 4).join(', ')) + '</span></td>' +
                        '<td>' +
                            '<div class="table-actions">' +
                                '<button type="button" class="inline-link inline-link-strong" data-project-id="' + project.id + '">' +
                                    text.details +
                                '</button>' +
                                buildPrimaryAction(project, 'inline-link', '') +
                            '</div>' +
                        '</td>';
                    tableBody.appendChild(tr);
                }
            });

            if (useCuratedSplit && academicList.length > 0) {
                academicList.forEach(function (project) {
                    academicGrid.appendChild(buildProjectCardElement(project));
                });
                academicArchive.style.display = 'block';
                if (!skipAnim && window.PORTFOLIO_ANIMATE && lastVisibleCount !== null && lastVisibleCount !== mainList.length) {
                    window.PORTFOLIO_ANIMATE.animateCounter(projectCount, lastVisibleCount, mainList.length, function (n) {
                        return text.showingCurated(n, academicList.length);
                    });
                } else {
                    projectCount.textContent = text.showingCurated(mainList.length, academicList.length);
                }
            } else {
                if (academicArchive) academicArchive.style.display = 'none';
                if (!skipAnim && window.PORTFOLIO_ANIMATE && lastVisibleCount !== null && lastVisibleCount !== mainList.length) {
                    window.PORTFOLIO_ANIMATE.animateCounter(projectCount, lastVisibleCount, mainList.length, function (n) {
                        return text.showing(n, projects.length);
                    });
                } else {
                    projectCount.textContent = text.showing(mainList.length, projects.length);
                }
            }
            lastVisibleCount = mainList.length;
            syncViewContainers(mainList.length > 0);
            if (!skipAnim && window.PORTFOLIO_ANIMATE && mainList.length > 0) {
                if (currentView === 'grid') {
                    window.PORTFOLIO_ANIMATE.staggerCards(projectGrid);
                } else if (tableBody) {
                    window.PORTFOLIO_ANIMATE.staggerTableRows(tableBody);
                }
            }
        }

        function matchesTechFilter(project, filterValue) {
            if (filterValue === 'all') return true;
            var f = filterValue.toLowerCase();
            if (f === 'github') return Boolean(project.githubUrl);
            return project.technologies.some(function (t) {
                var tl = t.toLowerCase();
                if (f === 'python') return tl.indexOf('python') !== -1;
                if (f === 'sql') return tl.indexOf('sql') !== -1 || tl.indexOf('sqlite') !== -1 || tl.indexOf('duckdb') !== -1 || tl.indexOf('dbt') !== -1;
                if (f === 'dbt') return tl.indexOf('dbt') !== -1 || tl.indexOf('duckdb') !== -1;
                if (f === 'excel') return tl.indexOf('excel') !== -1 || tl.indexOf('openpyxl') !== -1 || tl.indexOf('power query') !== -1;
                if (f === 'a/b testing') return tl.indexOf('a/b') !== -1 || tl.indexOf('hypothesis') !== -1 || tl.indexOf('experiment') !== -1;
                if (f === 'r') return tl === 'r' || tl.indexOf('r ') === 0;
                if (f === 'power bi') return tl.indexOf('power bi') !== -1 || tl === 'bi' || tl.indexOf('dax') !== -1 || tl.indexOf('power query') !== -1;
                if (f === 'machine learning') {
                    return tl.indexOf('machine learning') !== -1 || tl === 'ml' ||
                        tl.indexOf('xgboost') !== -1 || tl.indexOf('lightgbm') !== -1 ||
                        tl.indexOf('scikit-learn') !== -1 || tl.indexOf('random forest') !== -1 ||
                        tl.indexOf('deep learning') !== -1;
                }
                if (f === 'xai') return tl === 'xai' || tl === 'shap' || tl === 'lime' || tl === 'dice' || tl.indexOf('causal') !== -1;
                if (f === 'javascript') return tl.indexOf('javascript') !== -1 || tl.indexOf('react') !== -1 || tl.indexOf('vega') !== -1;
                if (f === 'html/css') return tl.indexOf('html') !== -1 || tl.indexOf('css') !== -1;
                if (f === 'plotly') return tl.indexOf('plotly') !== -1;
                if (f === 'matplotlib') return tl.indexOf('matplotlib') !== -1 || tl.indexOf('seaborn') !== -1;
                if (f === 'pandas') return tl.indexOf('pandas') !== -1 || tl.indexOf('numpy') !== -1;
                if (f === 'pytorch') return tl.indexOf('pytorch') !== -1 || tl.indexOf('tabnet') !== -1;
                if (f === 'prophet') return tl.indexOf('prophet') !== -1;
                if (f === 'jax') return tl.indexOf('jax') !== -1 || tl.indexOf('diffrax') !== -1 || tl.indexOf('equinox') !== -1;
                if (f === 'pca & clustering') return tl === 'pca' || tl.indexOf('clustering') !== -1 || tl.indexOf('hdbscan') !== -1 || tl.indexOf('umap') !== -1;
                if (f === 'nlp') return tl === 'nlp' || tl.indexOf('nltk') !== -1;
                if (f === 'umap') return tl.indexOf('umap') !== -1 || tl.indexOf('hdbscan') !== -1;
                if (f === 'or-tools') return tl.indexOf('or-tools') !== -1 || tl.indexOf('milp') !== -1;
                if (f === 'scipy') return tl.indexOf('scipy') !== -1;
                if (f === 'mlflow') return tl.indexOf('mlflow') !== -1;
                if (f === 'targets') return tl.indexOf('targets') !== -1 || tl.indexOf('tidymodels') !== -1;
                if (f === 'plumber / shiny') return tl.indexOf('plumber') !== -1 || tl.indexOf('shiny') !== -1;
                if (f === 'spss') return tl.indexOf('spss') !== -1;
                if (f === 'pytest') return tl.indexOf('pytest') !== -1 || tl.indexOf('testthat') !== -1;
                return tl.indexOf(f) !== -1;
            });
        }

        function filterProjects(skipUrlSync) {
            var searchTerm = searchInput ? searchInput.value.toLowerCase().trim() : '';
            var isUnfiltered = !searchTerm && currentDomainFilter === 'all' && currentTechFilter === 'all';
            var filtered = projects.filter(function (project) {
                var matchesSearch = !searchTerm ||
                    project.title.toLowerCase().indexOf(searchTerm) !== -1 ||
                    project.description.toLowerCase().indexOf(searchTerm) !== -1 ||
                    (project.details && project.details.toLowerCase().indexOf(searchTerm) !== -1) ||
                    (project.overview && (
                        (project.overview.what && project.overview.what.toLowerCase().indexOf(searchTerm) !== -1) ||
                        (project.overview.how && project.overview.how.toLowerCase().indexOf(searchTerm) !== -1) ||
                        (project.overview.stack && project.overview.stack.toLowerCase().indexOf(searchTerm) !== -1)
                    )) ||
                    project.category.toLowerCase().indexOf(searchTerm) !== -1 ||
                    project.technologies.some(function (t) { return t.toLowerCase().indexOf(searchTerm) !== -1; });

                var matchesDomain = currentDomainFilter === 'all' || project.domain === currentDomainFilter;
                var matchesTech = matchesTechFilter(project, currentTechFilter);

                return matchesSearch && matchesDomain && matchesTech;
            });

            var doFilter = function () {
                renderProjects(filtered, isUnfiltered, Boolean(skipUrlSync));
                if (!skipUrlSync) syncUrlState();
            };
            if (!skipUrlSync && window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.runViewTransition === 'function') {
                window.PORTFOLIO_ANIMATE.runViewTransition(doFilter);
            } else {
                doFilter();
            }
        }

        function applyFilterButtonsUI(instant) {
            domainFilterBtns.forEach(function (b) {
                var active = b.dataset.filterDomain === currentDomainFilter;
                b.classList.toggle('active', active);
                b.setAttribute('aria-pressed', String(active));
            });
            techFilterBtns.forEach(function (b) {
                var active = b.dataset.filterTech === currentTechFilter;
                b.classList.toggle('active', active);
                b.setAttribute('aria-pressed', String(active));
            });
            if (viewGridBtn && viewTableBtn) {
                viewGridBtn.classList.toggle('active', currentView === 'grid');
                viewGridBtn.setAttribute('aria-pressed', String(currentView === 'grid'));
                viewTableBtn.classList.toggle('active', currentView === 'table');
                viewTableBtn.setAttribute('aria-pressed', String(currentView === 'table'));
            }
            if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.syncFilterIndicators === 'function') {
                window.PORTFOLIO_ANIMATE.syncFilterIndicators(Boolean(instant));
            }
        }

        function resetAllFilters() {
            currentDomainFilter = 'all';
            currentTechFilter = 'all';
            if (searchInput) searchInput.value = '';
            applyFilterButtonsUI();
            filterProjects();
        }

        // Project Details Modal
        function openProjectModal(projectId, skipUrlSync, triggerEl, swapDirection) {
            var project = projects.find(function (p) { return p.id === projectId; });
            if (!project) return;

            var modal = document.getElementById('project-modal');
            var modalTitle = document.getElementById('modal-title');
            var modalContent = document.getElementById('modal-content');
            if (!modal || !modalTitle || !modalContent) return;

            var navList = currentOrderedIds.indexOf(project.id) !== -1
                ? currentOrderedIds
                : projects.map(function (p) { return p.id; });
            var curPos = navList.indexOf(project.id);
            var prevId = navList.length > 1 ? navList[(curPos - 1 + navList.length) % navList.length] : null;
            var nextId = navList.length > 1 ? navList[(curPos + 1) % navList.length] : null;

            var headerNav = document.getElementById('project-modal-nav');
            var headerPos = document.getElementById('project-modal-pos');
            var headerPrev = document.getElementById('project-modal-prev');
            var headerNext = document.getElementById('project-modal-next');
            if (headerNav) {
                headerNav.style.display = navList.length > 1 ? 'inline-flex' : 'none';
                if (headerPos) headerPos.textContent = (curPos + 1) + ' / ' + navList.length;
                if (headerPrev) headerPrev.setAttribute('data-nav-project-id', String(prevId));
                if (headerNext) headerNext.setAttribute('data-nav-project-id', String(nextId));
            }

            var actions = [];
            if (project.demoUrl) {
                actions.push(
                    '<a href="' + escapeHtml(project.demoUrl) + '" target="_blank" rel="noopener noreferrer" class="btn btn-primary">' +
                        text.openDemo +
                    '</a>'
                );
            }
            if (project.docsUrl) {
                actions.push(
                    '<button type="button" class="btn ' + (project.demoUrl ? 'btn-secondary' : 'btn-primary') + '" data-action="open-pdf" data-pdf-url="' + escapeHtml(project.docsUrl) + '" data-pdf-title="' + escapeHtml(project.title) + '">' +
                        text.viewManualPdf +
                    '</button>'
                );
            }
            if (project.downloadUrl) {
                var modalDlLabel = project.downloadUrl.slice(-5).toLowerCase() === '.xlsx' ? text.downloadXlsx : text.downloadPbix;
                actions.push(
                    '<a href="' + escapeHtml(project.downloadUrl) + '" class="btn btn-primary" download>' +
                        modalDlLabel +
                    '</a>'
                );
            }
            if (project.githubUrl) {
                actions.push(
                    '<a href="' + escapeHtml(project.githubUrl) + '" target="_blank" rel="noopener noreferrer" class="btn ' + (actions.length === 0 ? 'btn-primary' : 'btn-secondary') + '">' +
                        text.viewOnGithub +
                    '</a>'
                );
            }
            actions.push(
                '<button type="button" class="btn btn-secondary" data-action="copy-project-link" data-project-link="' + escapeHtml(buildShareUrl(project.id)) + '">' +
                    text.copyLink +
                '</button>'
            );

            var galleryItems = (project.gallery && project.gallery.length)
                ? project.gallery
                : (project.thumbnail ? [{ src: project.thumbnail, caption: project.title }] : []);
            var galleryHtml = '';
            if (galleryItems.length > 1) {
                var firstItem = galleryItems[0];
                galleryHtml =
                    '<div class="modal-gallery-viewer">' +
                        '<div class="modal-gallery-stage">' +
                            '<div class="modal-gallery-stage-media is-loading">' +
                                '<img class="modal-gallery-main-img" src="' + escapeHtml(withAssetVersion(firstItem.src)) + '" alt="' + escapeHtml(firstItem.caption) + '">' +
                            '</div>' +
                            '<div class="modal-gallery-stage-bar">' +
                                '<span class="modal-gallery-main-caption">' + escapeHtml(firstItem.caption) + '</span>' +
                                '<span class="modal-gallery-stage-meta">' +
                                    '<span class="modal-gallery-counter">1 / ' + galleryItems.length + '</span>' +
                                    '<span class="gallery-kbd-hint" aria-hidden="true">&#8592; &#8594;</span>' +
                                    '<a class="inline-link modal-gallery-full-link" href="' + escapeHtml(firstItem.src) + '" target="_blank" rel="noopener noreferrer">' + text.openFullImage + ' &#8599;</a>' +
                                '</span>' +
                            '</div>' +
                        '</div>' +
                        '<div class="modal-gallery-thumbs">' +
                            galleryItems.map(function (item, idx) {
                                return '<button type="button" class="modal-gallery-thumb-btn' + (idx === 0 ? ' active' : '') + '" data-gallery-idx="' + idx + '" aria-label="' + escapeHtml(item.caption) + '" aria-pressed="' + (idx === 0 ? 'true' : 'false') + '">' +
                                    '<img src="' + escapeHtml(withAssetVersion(item.src)) + '" alt="' + escapeHtml(item.caption) + '" loading="lazy">' +
                                '</button>';
                            }).join('') +
                        '</div>' +
                    '</div>';
            } else if (galleryItems.length === 1) {
                galleryHtml =
                    '<div class="modal-gallery">' +
                        '<a class="modal-gallery-item" href="' + escapeHtml(galleryItems[0].src) + '" target="_blank" rel="noopener noreferrer">' +
                            '<img src="' + escapeHtml(withAssetVersion(galleryItems[0].src)) + '" alt="' + escapeHtml(galleryItems[0].caption) + '" loading="lazy">' +
                            '<div class="modal-gallery-caption">' + escapeHtml(galleryItems[0].caption) + '</div>' +
                        '</a>' +
                    '</div>';
            }

            var caseStudyHtml = '';
            if (project.caseStudy && project.caseStudy.impact) {
                caseStudyHtml =
                    '<div class="project-breakdown-item" style="margin-top:0.65rem;">' +
                        '<div class="project-breakdown-label">' + text.caseImpact + '</div>' +
                        '<p class="project-breakdown-text">' + escapeHtml(project.caseStudy.impact) + '</p>' +
                    '</div>';
            }

            var overviewHtml = '';
            if (project.overview) {
                overviewHtml =
                    '<div class="project-breakdown">' +
                        '<div class="project-breakdown-item">' +
                            '<div class="project-breakdown-label">' + text.overviewWhat + '</div>' +
                            '<p class="project-breakdown-text">' + escapeHtml(project.overview.what) + '</p>' +
                        '</div>' +
                        '<div class="project-breakdown-item">' +
                            '<div class="project-breakdown-label">' + text.overviewHow + '</div>' +
                            '<p class="project-breakdown-text">' + escapeHtml(project.overview.how) + '</p>' +
                        '</div>' +
                        '<div class="project-breakdown-item">' +
                            '<div class="project-breakdown-label">' + text.overviewStack + '</div>' +
                            '<p class="project-breakdown-text">' + escapeHtml(project.overview.stack) + '</p>' +
                        '</div>' +
                    '</div>';
            }

            function populateModalDOM() {
                modalTitle.textContent = project.title;
                modalContent.innerHTML =
                    '<div class="project-card-category" style="margin-bottom:0.35rem;">' + escapeHtml(project.category) + '</div>' +
                    '<p class="modal-tech-line">' + escapeHtml((project.technologies || []).join(', ')) + '</p>' +
                    (overviewHtml || ('<p class="modal-desc">' + escapeHtml(project.details || project.description) + '</p>')) +
                    caseStudyHtml +
                    galleryHtml +
                    '<div class="project-modal-actions">' + actions.join('') + '</div>';

                if (galleryItems.length > 1) {
                    var activeGalleryIdx = 0;
                    var stageMedia = modalContent.querySelector('.modal-gallery-stage-media');
                    var mainImg = modalContent.querySelector('.modal-gallery-main-img');
                    var mainCap = modalContent.querySelector('.modal-gallery-main-caption');
                    var counterEl = modalContent.querySelector('.modal-gallery-counter');
                    var fullLink = modalContent.querySelector('.modal-gallery-full-link');
                    var thumbBtns = modalContent.querySelectorAll('.modal-gallery-thumb-btn');

                    if (stageMedia && mainImg) {
                        var clearStageLoading = function () {
                            stageMedia.classList.remove('is-loading');
                        };
                        if (mainImg.complete && mainImg.naturalWidth > 0) {
                            clearStageLoading();
                        } else {
                            var imgFailsafe = setTimeout(clearStageLoading, 600);
                            var onStageLoad = function () {
                                clearTimeout(imgFailsafe);
                                clearStageLoading();
                            };
                            mainImg.addEventListener('load', onStageLoad, { once: true });
                            mainImg.addEventListener('error', onStageLoad, { once: true });
                        }
                    }

                    thumbBtns.forEach(function (thumbBtn) {
                        thumbBtn.addEventListener('click', function () {
                            var nextIdx = parseInt(thumbBtn.getAttribute('data-gallery-idx'), 10);
                            if (isNaN(nextIdx) || nextIdx === activeGalleryIdx || !galleryItems[nextIdx]) return;
                            var dir = nextIdx > activeGalleryIdx ? 1 : -1;
                            activeGalleryIdx = nextIdx;
                            var nextItem = galleryItems[nextIdx];
                            thumbBtns.forEach(function (b, bi) {
                                var isSel = bi === nextIdx;
                                b.classList.toggle('active', isSel);
                                b.setAttribute('aria-pressed', String(isSel));
                            });
                            if (counterEl) counterEl.textContent = (nextIdx + 1) + ' / ' + galleryItems.length;
                            if (fullLink) fullLink.setAttribute('href', nextItem.src);
                            if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.swapGalleryImage === 'function') {
                                window.PORTFOLIO_ANIMATE.swapGalleryImage(mainImg, mainCap, withAssetVersion(nextItem.src), nextItem.caption, dir);
                            } else if (mainImg) {
                                mainImg.src = withAssetVersion(nextItem.src);
                                mainImg.alt = nextItem.caption;
                                if (mainCap) mainCap.textContent = nextItem.caption;
                            }
                        });
                    });
                }
            }

            if (modal.style.display === 'block' && typeof swapDirection === 'number' && window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.transitionModalBody === 'function') {
                activeModalProjectId = project.id;
                if (!skipUrlSync) syncUrlState();
                window.PORTFOLIO_ANIMATE.transitionModalBody(modalContent, swapDirection, populateModalDOM);
                return;
            }

            populateModalDOM();
            lastFocusedElement = document.activeElement;
            modal.style.display = 'block';
            document.body.style.overflow = 'hidden';
            if (window.PORTFOLIO_ANIMATE) window.PORTFOLIO_ANIMATE.openModal(modal, triggerEl);
            activeModalProjectId = project.id;
            if (!skipUrlSync) syncUrlState();
            var projCloseBtn = document.getElementById('modal-close');
            if (projCloseBtn) projCloseBtn.focus();
        }

        function closeProjectModal(skipUrlSync) {
            var modal = document.getElementById('project-modal');
            if (modal && modal.style.display === 'block') {
                var finishProjectClose = function () {
                    modal.style.display = 'none';
                    document.body.style.overflow = 'auto';
                    activeModalProjectId = null;
                    if (!skipUrlSync) syncUrlState();
                    if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
                        lastFocusedElement.focus();
                        lastFocusedElement = null;
                    }
                };
                if (window.PORTFOLIO_ANIMATE) {
                    window.PORTFOLIO_ANIMATE.closeModal(modal, finishProjectClose);
                } else {
                    finishProjectClose();
                }
            }
        }

        if (viewGridBtn && viewTableBtn && tableContainer) {
            var switchViewTo = function (nextView) {
                if (currentView === nextView) return;
                currentView = nextView;
                applyFilterButtonsUI(false);
                var doSwitch = function () {
                    syncViewContainers(projectGrid.children.length > 0);
                    syncUrlState();
                };
                var afterSwitch = function () {
                    if (!window.PORTFOLIO_ANIMATE) return;
                    if (nextView === 'table' && tableBody) {
                        window.PORTFOLIO_ANIMATE.staggerTableRows(tableBody);
                    } else if (nextView === 'grid') {
                        window.PORTFOLIO_ANIMATE.staggerCards(projectGrid);
                    }
                };
                if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.runViewTransition === 'function') {
                    window.PORTFOLIO_ANIMATE.runViewTransition(doSwitch, afterSwitch);
                } else {
                    doSwitch();
                    afterSwitch();
                }
            };

            viewGridBtn.addEventListener('click', function () { switchViewTo('grid'); });
            viewTableBtn.addEventListener('click', function () { switchViewTo('table'); });
        }

        if (searchInput) {
            searchInput.addEventListener('input', function () {
                clearTimeout(debounceTimer);
                debounceTimer = setTimeout(function () { filterProjects(false); }, 200);
            });
        }

        domainFilterBtns.forEach(function (btn) {
            btn.addEventListener('click', function () {
                currentDomainFilter = btn.dataset.filterDomain || 'all';
                applyFilterButtonsUI();
                filterProjects(false);
            });
        });

        techFilterBtns.forEach(function (btn) {
            btn.addEventListener('click', function () {
                currentTechFilter = btn.dataset.filterTech || 'all';
                applyFilterButtonsUI();
                filterProjects(false);
            });
        });

        var resetBtn = document.getElementById('reset-projects-btn');
        if (resetBtn) resetBtn.addEventListener('click', resetAllFilters);

        document.addEventListener('click', function (e) {
            var projTrigger = e.target.closest('[data-project-id]');
            if (projTrigger) {
                var id = parseInt(projTrigger.getAttribute('data-project-id'), 10);
                var originCard = projTrigger.closest('.project-card, .featured-card, tr') || projTrigger;
                openProjectModal(id, false, originCard);
                return;
            }

            var pdfTrigger = e.target.closest('[data-action="open-pdf"]');
            if (pdfTrigger) {
                e.preventDefault();
                if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.pulseCardTrigger === 'function') {
                    window.PORTFOLIO_ANIMATE.pulseCardTrigger(pdfTrigger);
                }
                closeProjectModal(false);
                var url = pdfTrigger.getAttribute('data-pdf-url');
                var title = pdfTrigger.getAttribute('data-pdf-title') || url;
                openPdfModal(url, title, text, pdfTrigger);
                return;
            }

            var navProjTrigger = e.target.closest('[data-nav-project-id]');
            if (navProjTrigger) {
                var navId = parseInt(navProjTrigger.getAttribute('data-nav-project-id'), 10);
                var navDir = navProjTrigger.id === 'project-modal-prev'
                    ? -1
                    : parseInt(navProjTrigger.getAttribute('data-nav-dir') || '1', 10);
                var pDlg = document.querySelector('#project-modal .modal-dialog');
                if (pDlg) pDlg.scrollTop = 0;
                openProjectModal(navId, false, null, navDir);
                return;
            }

            var jumpTechBtn = e.target.closest('[data-jump-tech]');
            if (jumpTechBtn) {
                var techTarget = jumpTechBtn.getAttribute('data-jump-tech');
                if (techTarget) {
                    currentDomainFilter = 'all';
                    currentTechFilter = techTarget;
                    if (searchInput) searchInput.value = '';
                    var advPanel = document.getElementById('advanced-filters');
                    if (advPanel) advPanel.open = true;
                    applyFilterButtonsUI(false);
                    filterProjects(false);
                    window.requestAnimationFrame(function () {
                        if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.syncFilterIndicators === 'function') {
                            window.PORTFOLIO_ANIMATE.syncFilterIndicators(true);
                        }
                    });
                    var catalogSection = document.getElementById('projects-catalog') || document.getElementById('proyectos');
                    if (catalogSection) {
                        if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.scrollTo === 'function') {
                            window.PORTFOLIO_ANIMATE.scrollTo(catalogSection);
                        } else {
                            catalogSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
                        }
                    }
                }
                return;
            }

            var copyProjTrigger = e.target.closest('[data-action="copy-project-link"]');
            if (copyProjTrigger) {
                e.preventDefault();
                var linkUrl = copyProjTrigger.getAttribute('data-project-link');
                if (linkUrl) copyTextToClipboard(linkUrl, text.linkCopied, null, copyProjTrigger);
            }
        });

        var modalCloseBtn = document.getElementById('modal-close');
        if (modalCloseBtn) modalCloseBtn.addEventListener('click', function () { closeProjectModal(false); });

        var projectModal = document.getElementById('project-modal');
        if (projectModal) {
            projectModal.addEventListener('click', function (e) {
                if (e.target.id === 'project-modal') closeProjectModal(false);
            });
        }

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape') {
                closeProjectModal(false);
                return;
            }
            var pm = document.getElementById('project-modal');
            if (!pm || pm.style.display !== 'block') return;
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
                var thumbs = Array.prototype.slice.call(pm.querySelectorAll('.modal-gallery-thumb-btn'));
                if (thumbs.length > 1) {
                    e.preventDefault();
                    var activeIdx = thumbs.findIndex(function (b) { return b.classList.contains('active'); });
                    if (activeIdx === -1) activeIdx = 0;
                    var delta = e.key === 'ArrowRight' ? 1 : -1;
                    var nextThumb = thumbs[(activeIdx + delta + thumbs.length) % thumbs.length];
                    if (nextThumb) nextThumb.click();
                }
            }
        });

        // Hydrate state from URLSearchParams on initial load
        var initialProjectId = null;
        try {
            var initParams = new URLSearchParams(window.location.search);
            var pDomain = initParams.get('domain');
            var pTech = initParams.get('tech');
            var pQuery = initParams.get('q');
            var pView = initParams.get('view');
            var pProj = initParams.get('project');

            if (pDomain && Array.prototype.some.call(domainFilterBtns, function (b) { return b.dataset.filterDomain === pDomain; })) {
                currentDomainFilter = pDomain;
            }
            if (pTech && Array.prototype.some.call(techFilterBtns, function (b) { return b.dataset.filterTech === pTech; })) {
                currentTechFilter = pTech;
            }
            if (pQuery && searchInput) searchInput.value = pQuery;
            if (pView === 'table') currentView = 'table';
            if (pProj !== null && !isNaN(parseInt(pProj, 10))) initialProjectId = parseInt(pProj, 10);

            var advFilters = document.getElementById('advanced-filters');
            if (advFilters && ((currentTechFilter !== 'all') || (searchInput && searchInput.value.trim()))) {
                advFilters.open = true;
            }
        } catch (err) { /* ignore invalid query strings */ }

        renderFeatured();
        applyFilterButtonsUI(true);
        filterProjects(true);

        if (initialProjectId !== null) {
            openProjectModal(initialProjectId, true);
        }
    }

    // 6. Certifications Featured Grid, Accordion, Dynamic Render & Search
    function initCertificates(categories, text) {
        var featuredHost = document.getElementById('featured-certs-grid');
        var container = document.getElementById('cert-accordion-group');
        var distBlock = document.getElementById('cert-dist-block');
        var matchCountEl = document.getElementById('cert-match-count');
        var toggleAllBtn = document.getElementById('cert-toggle-all');
        var certSearchInput = document.getElementById('cert-search');
        var emptyCerts = document.getElementById('certs-empty');
        var certModal = document.getElementById('cert-modal');
        var certModalClose = document.getElementById('cert-modal-close');
        var debounceTimer;
        var totalCerts = categories.reduce(function (sum, cat) { return sum + cat.items.length; }, 0);

        if (matchCountEl) {
            matchCountEl.textContent = text.showingCerts(totalCerts, totalCerts);
        }

        if (distBlock && totalCerts > 0) {
            var segsHtml = categories.map(function (cat, idx) {
                var pct = (cat.items.length / totalCerts) * 100;
                return '<button type="button" class="cert-dist-seg cert-seg-' + (idx % 7) + '" style="flex:' + pct.toFixed(2) + ' 0 0%;" data-jump-cert-cat="' + escapeHtml(cat.id) + '" aria-label="' + escapeHtml(cat.title + ' (' + cat.items.length + ')') + '" title="' + escapeHtml(cat.title + ' · ' + cat.items.length) + '"></button>';
            }).join('');
            var legendHtml = categories.map(function (cat, idx) {
                var shortTitle = cat.title.split(',')[0];
                return '<button type="button" class="cert-dist-chip" data-jump-cert-cat="' + escapeHtml(cat.id) + '">' +
                    '<span class="cert-dist-swatch cert-seg-' + (idx % 7) + '" aria-hidden="true"></span>' +
                    '<span>' + escapeHtml(shortTitle) + '</span>' +
                    '<span class="cert-dist-num">' + cat.items.length + '</span>' +
                '</button>';
            }).join('');
            distBlock.innerHTML =
                '<div class="cert-dist-bar" role="group" aria-label="Distribución de certificaciones">' + segsHtml + '</div>' +
                '<div class="cert-dist-legend">' + legendHtml + '</div>';

            distBlock.addEventListener('click', function (e) {
                var btn = e.target.closest('[data-jump-cert-cat]');
                if (!btn || !container) return;
                var catId = btn.getAttribute('data-jump-cert-cat');
                var contentEl = document.getElementById('cert-cat-' + catId);
                var block = contentEl ? contentEl.closest('.cert-category-block') : null;
                if (!block) return;
                block.style.display = 'block';
                block.classList.add('active');
                var hBtn = block.querySelector('.cert-header-btn');
                if (hBtn) hBtn.setAttribute('aria-expanded', 'true');
                distBlock.querySelectorAll('.cert-dist-chip').forEach(function (c) {
                    c.classList.toggle('is-active', c.getAttribute('data-jump-cert-cat') === catId);
                });
                if (window.PORTFOLIO_ANIMATE) {
                    window.PORTFOLIO_ANIMATE.animateCertAccordion(contentEl);
                    window.PORTFOLIO_ANIMATE.scrollTo(block);
                } else {
                    block.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
                syncToggleAllState();
            });
        }

        if (featuredHost) {
            var featuredItems = [];
            categories.forEach(function (cat) {
                cat.items.forEach(function (item) {
                    if (item.featured) featuredItems.push(item);
                });
            });
            featuredHost.innerHTML = featuredItems.map(function (item) {
                return '<a href="' + escapeHtml(item.url) + '" class="featured-cert-card" data-cert-title="' + escapeHtml(item.title) + '">' +
                    '<div class="featured-cert-top">' +
                        (item.issuer ? '<span class="cert-issuer-tag">' + escapeHtml(item.issuer) + '</span>' : '') +
                        '<svg class="cert-pdf-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
                    '</div>' +
                    '<div class="featured-cert-title">' + escapeHtml(item.title) + '</div>' +
                '</a>';
            }).join('');

            featuredHost.addEventListener('click', function (e) {
                var card = e.target.closest('.featured-cert-card');
                if (card) {
                    e.preventDefault();
                    if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.pulseCardTrigger === 'function') {
                        window.PORTFOLIO_ANIMATE.pulseCardTrigger(card);
                    }
                    var featCards = Array.prototype.slice.call(featuredHost.querySelectorAll('.featured-cert-card'));
                    var list = featCards.map(function (c) {
                        return { url: c.getAttribute('href'), title: c.getAttribute('data-cert-title') || c.getAttribute('href') };
                    });
                    var idx = featCards.indexOf(card);
                    openPdfModal(card.getAttribute('href'), card.getAttribute('data-cert-title') || card.getAttribute('href'), text, card, list, idx);
                }
            });
        }

        if (!container) return;

        function syncToggleAllState() {
            if (!toggleAllBtn || !container) return;
            var visibleBlocks = Array.prototype.filter.call(
                container.querySelectorAll('.cert-category-block'),
                function (b) { return b.style.display !== 'none'; }
            );
            var allExpanded = visibleBlocks.length > 0 && visibleBlocks.every(function (b) { return b.classList.contains('active'); });
            toggleAllBtn.setAttribute('aria-expanded', String(allExpanded));
            toggleAllBtn.textContent = allExpanded ? text.collapseAll : text.expandAll;
        }

        function renderAccordion() {
            container.innerHTML = '';
            categories.forEach(function (cat) {
                var block = document.createElement('div');
                block.className = 'cert-category-block';
                var contentId = 'cert-cat-' + cat.id;

                block.innerHTML =
                    '<button type="button" class="cert-header-btn" aria-expanded="false" aria-controls="' + escapeHtml(contentId) + '">' +
                        '<div class="cert-header-left">' +
                            '<span class="cert-header-title">' + escapeHtml(cat.title) + '</span>' +
                            '<span class="cert-count-pill">' + text.certsCount(cat.items.length) + '</span>' +
                        '</div>' +
                        '<svg class="cert-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>' +
                    '</button>' +
                    '<div class="cert-content-wrapper" id="' + escapeHtml(contentId) + '">' +
                        '<div class="cert-content-inner">' +
                            '<div class="cert-list-grid">' +
                                cat.items.map(function (item) {
                                    return '<a href="' + escapeHtml(item.url) + '" class="cert-download-card" data-cert-title="' + escapeHtml(item.title) + '">' +
                                        '<span>' + escapeHtml(item.title) + '</span>' +
                                        '<svg class="cert-pdf-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
                                    '</a>';
                                }).join('') +
                            '</div>' +
                        '</div>' +
                    '</div>';

                container.appendChild(block);
            });
        }

        renderAccordion();

        if (toggleAllBtn) {
            toggleAllBtn.addEventListener('click', function () {
                var visibleBlocks = Array.prototype.filter.call(
                    container.querySelectorAll('.cert-category-block'),
                    function (b) { return b.style.display !== 'none'; }
                );
                var expand = !(visibleBlocks.length > 0 && visibleBlocks.every(function (b) { return b.classList.contains('active'); }));
                visibleBlocks.forEach(function (block) {
                    block.classList.toggle('active', expand);
                    var hBtn = block.querySelector('.cert-header-btn');
                    if (hBtn) hBtn.setAttribute('aria-expanded', String(expand));
                });
                syncToggleAllState();
            });
        }

        container.addEventListener('click', function (e) {
            var headerBtn = e.target.closest('.cert-header-btn');
            if (headerBtn) {
                var block = headerBtn.closest('.cert-category-block');
                if (!block) return;
                var isActive = block.classList.contains('active');
                block.classList.toggle('active', !isActive);
                headerBtn.setAttribute('aria-expanded', String(!isActive));
                if (!isActive && window.PORTFOLIO_ANIMATE) {
                    window.PORTFOLIO_ANIMATE.animateCertAccordion(block.querySelector('.cert-content-wrapper'));
                }
                syncToggleAllState();
                return;
            }

            var card = e.target.closest('.cert-download-card');
            if (card) {
                e.preventDefault();
                if (window.PORTFOLIO_ANIMATE && typeof window.PORTFOLIO_ANIMATE.pulseCardTrigger === 'function') {
                    window.PORTFOLIO_ANIMATE.pulseCardTrigger(card);
                }
                var allVisible = Array.prototype.filter.call(
                    container.querySelectorAll('.cert-download-card'),
                    function (c) { return c.style.display !== 'none'; }
                );
                var certList = allVisible.map(function (c) {
                    return { url: c.getAttribute('href'), title: c.getAttribute('data-cert-title') || c.getAttribute('href') };
                });
                var certIdx = allVisible.indexOf(card);
                var pdfUrl = card.getAttribute('href');
                var certTitle = card.getAttribute('data-cert-title') || pdfUrl;
                openPdfModal(pdfUrl, certTitle, text, card, certList, certIdx);
            }
        });

        if (certSearchInput) {
            certSearchInput.addEventListener('input', function () {
                clearTimeout(debounceTimer);
                debounceTimer = setTimeout(function () {
                    var query = certSearchInput.value.toLowerCase().trim();
                    var blocks = container.querySelectorAll('.cert-category-block');
                    var totalMatches = 0;

                    blocks.forEach(function (block) {
                        var cards = block.querySelectorAll('.cert-download-card');
                        var headerBtn = block.querySelector('.cert-header-btn');
                        var visibleCount = 0;

                        cards.forEach(function (card) {
                            var rawTitle = card.getAttribute('data-cert-title') || card.textContent;
                            var match = !query || rawTitle.toLowerCase().indexOf(query) !== -1;
                            card.style.display = match ? 'flex' : 'none';
                            var labelSpan = card.querySelector('span');
                            if (labelSpan) {
                                labelSpan.innerHTML = match ? highlightText(rawTitle, query) : escapeHtml(rawTitle);
                            }
                            if (match) visibleCount++;
                        });

                        if (query) {
                            block.style.display = visibleCount > 0 ? 'block' : 'none';
                            block.classList.toggle('active', visibleCount > 0);
                            if (headerBtn) headerBtn.setAttribute('aria-expanded', String(visibleCount > 0));
                        } else {
                            block.style.display = 'block';
                            block.classList.remove('active');
                            if (headerBtn) headerBtn.setAttribute('aria-expanded', 'false');
                        }
                        totalMatches += visibleCount;
                    });

                    if (matchCountEl) {
                        matchCountEl.textContent = text.showingCerts(totalMatches, totalCerts);
                    }
                    syncToggleAllState();

                    if (emptyCerts) {
                        emptyCerts.style.display = (query && totalMatches === 0) ? 'block' : 'none';
                    }
                }, 180);
            });
        }

        function stepCertModal(delta) {
            if (!activeCertNav || !activeCertNav.list || activeCertNav.list.length < 2) return;
            var nextIdx = (activeCertNav.idx + delta + activeCertNav.list.length) % activeCertNav.list.length;
            var item = activeCertNav.list[nextIdx];
            openPdfModal(item.url, item.title, activeCertNav.text || text, null, activeCertNav.list, nextIdx, true);
        }

        var certPrevBtn = document.getElementById('cert-modal-prev');
        var certNextBtn = document.getElementById('cert-modal-next');
        if (certPrevBtn) certPrevBtn.addEventListener('click', function () { stepCertModal(-1); });
        if (certNextBtn) certNextBtn.addEventListener('click', function () { stepCertModal(1); });

        if (certModalClose) certModalClose.addEventListener('click', closePdfModal);
        if (certModal) {
            certModal.addEventListener('click', function (e) {
                if (e.target.id === 'cert-modal') closePdfModal();
            });
        }
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape') {
                closePdfModal();
                return;
            }
            if (certModal && certModal.style.display === 'block' && activeCertNav) {
                if (e.key === 'ArrowLeft') { e.preventDefault(); stepCertModal(-1); }
                else if (e.key === 'ArrowRight') { e.preventDefault(); stepCertModal(1); }
            }
        });
    }

    // 7. Contact Actions (One-Click Email Copy + Toast)
    function initContact(text) {
        var emailButtons = document.querySelectorAll('[data-action="copy-email"]');
        emailButtons.forEach(function (btn) {
            btn.addEventListener('click', function (e) {
                e.preventDefault();
                copyTextToClipboard(EMAIL_ADDRESS, text.emailCopied, 'mailto:' + EMAIL_ADDRESS, btn);
            });
        });
    }

    // 8. Interactive Hero Particle Network (yan-holtz.com inspired)
    function initHeroNetwork() {
        var canvas = document.getElementById('hero-network-canvas');
        var hero = document.getElementById('home');
        if (!canvas || !hero || !canvas.getContext) return;

        var ctx = canvas.getContext('2d');
        var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        var width = 0;
        var height = 0;
        var dpr = Math.min(window.devicePixelRatio || 1, 2);
        var nodes = [];
        var mouse = { x: -9999, y: -9999, active: false };
        var rafId = null;
        var isVisible = true;
        var isPageVisible = !document.hidden;

        function seedNodes() {
            nodes = [];
            var count = width < 640 ? 28 : 56;
            for (var i = 0; i < count; i++) {
                // Bias particles gently toward the sides so the centered hero stays crisp
                var side = Math.random();
                var x;
                if (side < 0.4) {
                    x = Math.random() * width * 0.34;
                } else if (side < 0.8) {
                    x = width * 0.66 + Math.random() * width * 0.34;
                } else {
                    x = width * 0.25 + Math.random() * width * 0.5;
                }
                var y = Math.random() * height;
                nodes.push({
                    x: x,
                    y: y,
                    vx: (Math.random() - 0.5) * 0.26,
                    vy: (Math.random() - 0.5) * 0.22,
                    r: 1.8 + Math.random() * 2.1
                });
            }
        }

        function resize() {
            var rect = hero.getBoundingClientRect();
            width = Math.max(rect.width, 300);
            height = Math.max(rect.height, 300);
            dpr = Math.min(window.devicePixelRatio || 1, 2);
            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            seedNodes();
        }

        function drawFrame() {
            var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
            var nodeColor = isDark ? 'rgba(148, 163, 184, 0.36)' : 'rgba(100, 116, 139, 0.30)';
            var lineBase = isDark ? '148, 163, 184' : '100, 116, 139';
            var maxDist = width < 640 ? 110 : 145;

            ctx.clearRect(0, 0, width, height);

            for (var i = 0; i < nodes.length; i++) {
                var a = nodes[i];
                if (!reducedMotion) {
                    a.x += a.vx;
                    a.y += a.vy;
                    if (a.x < 0 || a.x > width) a.vx *= -1;
                    if (a.y < 0 || a.y > height) a.vy *= -1;
                }

                for (var j = i + 1; j < nodes.length; j++) {
                    var b = nodes[j];
                    var dx = a.x - b.x;
                    var dy = a.y - b.y;
                    var dist = Math.sqrt(dx * dx + dy * dy);
                    if (dist < maxDist) {
                        var alpha = (1 - dist / maxDist) * (isDark ? 0.19 : 0.18);
                        ctx.strokeStyle = 'rgba(' + lineBase + ', ' + alpha.toFixed(3) + ')';
                        ctx.lineWidth = 0.8;
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.stroke();
                    }
                }

                if (mouse.active) {
                    var mdx = a.x - mouse.x;
                    var mdy = a.y - mouse.y;
                    var mdist = Math.sqrt(mdx * mdx + mdy * mdy);
                    if (mdist < 155) {
                        var ma = (1 - mdist / 155) * (isDark ? 0.32 : 0.25);
                        ctx.strokeStyle = 'rgba(' + lineBase + ', ' + ma.toFixed(3) + ')';
                        ctx.lineWidth = 0.9;
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(mouse.x, mouse.y);
                        ctx.stroke();

                        // Subtle translucent triangle when two nearby nodes surround the cursor
                        for (var k = i + 1; k < nodes.length; k++) {
                            var c = nodes[k];
                            var cdx = c.x - mouse.x;
                            var cdy = c.y - mouse.y;
                            if (cdx * cdx + cdy * cdy < 155 * 155) {
                                var acdx = a.x - c.x;
                                var acdy = a.y - c.y;
                                if (acdx * acdx + acdy * acdy < maxDist * maxDist) {
                                    ctx.fillStyle = 'rgba(' + lineBase + ', 0.032)';
                                    ctx.beginPath();
                                    ctx.moveTo(mouse.x, mouse.y);
                                    ctx.lineTo(a.x, a.y);
                                    ctx.lineTo(c.x, c.y);
                                    ctx.closePath();
                                    ctx.fill();
                                    break;
                                }
                            }
                        }
                    }
                }

                ctx.fillStyle = nodeColor;
                ctx.beginPath();
                ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        function tick() {
            if (!isVisible || !isPageVisible || reducedMotion) {
                rafId = null;
                return;
            }
            drawFrame();
            rafId = window.requestAnimationFrame(tick);
        }

        function startLoop() {
            if (reducedMotion || rafId !== null || !isVisible || !isPageVisible) return;
            tick();
        }

        function stopLoop() {
            if (rafId !== null) {
                window.cancelAnimationFrame(rafId);
                rafId = null;
            }
        }

        resize();
        if (reducedMotion) {
            drawFrame();
        } else {
            startLoop();
            hero.addEventListener('mousemove', function (e) {
                var r = hero.getBoundingClientRect();
                mouse.x = e.clientX - r.left;
                mouse.y = e.clientY - r.top;
                mouse.active = true;
            });
            hero.addEventListener('mouseleave', function () {
                mouse.active = false;
            });

            if (typeof window.IntersectionObserver === 'function') {
                var heroIo = new window.IntersectionObserver(function (entries) {
                    entries.forEach(function (entry) {
                        isVisible = entry.isIntersecting;
                        if (isVisible) startLoop();
                        else stopLoop();
                    });
                }, { threshold: 0.01 });
                heroIo.observe(hero);
            }

            document.addEventListener('visibilitychange', function () {
                isPageVisible = !document.hidden;
                if (isPageVisible) startLoop();
                else stopLoop();
            });
        }

        var resizeTimer;
        window.addEventListener('resize', function () {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(function () {
                resize();
                if (reducedMotion || !isVisible || !isPageVisible) drawFrame();
            }, 150);
        });

        window.addEventListener('portfolio:themechange', function () {
            drawFrame();
        });

        var themeBtn = document.getElementById('theme-toggle');
        if (themeBtn && reducedMotion) {
            themeBtn.addEventListener('click', function () {
                setTimeout(drawFrame, 0);
            });
        }

        window.addEventListener('beforeunload', stopLoop);
    }

    // 9. Master Initialization
    document.addEventListener('DOMContentLoaded', function () {
        var lang = document.documentElement.getAttribute('data-current-lang') || 'es';
        var text = I18N[lang] || I18N.es;
        var projects = (window.PORTFOLIO_PROJECTS && window.PORTFOLIO_PROJECTS[lang]) || [];
        var certificates = (window.PORTFOLIO_CERTIFICATES && window.PORTFOLIO_CERTIFICATES[lang]) || [];

        initThemeAndLang(lang);
        initNavigation();
        initProjects(projects, text);
        initCertificates(certificates, text);
        initContact(text);
        initHeroNetwork();
    });
})();
