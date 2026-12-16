/**
 * js/app.js
 * Universal portfolio controller for Manuel Verdejo García.
 * Runs seamlessly on both GitHub Pages (HTTPS) and local file:// protocols.
 */
(function () {
    'use strict';

    var EMAIL_ADDRESS = 'manuelverdejo2000@gmail.com';

    var I18N = {
        es: {
            showing: function (visible, total) { return 'Mostrando ' + visible + ' de ' + total + ' proyectos'; },
            viewDetails: 'Ver Detalles',
            details: 'Detalles',
            liveDemo: 'Demo Live',
            liveBadge: 'Demo',
            viewReport: 'Ver Informe',
            downloadPbix: 'Descargar .pbix',
            github: 'GitHub',
            viewOnGithub: 'Ver en GitHub',
            openDemo: 'Abrir Demo / Informe',
            viewManualPdf: 'Ver Manual PDF',
            copyLink: 'Copiar enlace',
            linkCopied: 'Enlace del proyecto copiado al portapapeles',
            caseProblem: 'Problema de negocio',
            caseSolution: 'Solución técnica',
            caseImpact: 'Impacto y resultados',
            emptyProjectsTitle: 'No se encontraron proyectos',
            emptyProjectsDesc: 'Prueba ajustando los filtros de dominio, tecnología o búsqueda.',
            resetFilters: 'Restablecer filtros',
            emptyCertsTitle: 'No hay certificaciones que coincidan',
            emptyCertsDesc: 'Prueba con otro término de búsqueda (ej. Python, Power BI, SQL, Google).',
            certsCount: function (n) { return n === 1 ? '1 certificación' : n + ' certificaciones'; },
            openNewTab: 'Abrir en pestaña nueva',
            downloadPdf: 'Descargar PDF Oficial',
            emailCopied: 'Correo copiado al portapapeles: ' + EMAIL_ADDRESS
        },
        en: {
            showing: function (visible, total) { return 'Showing ' + visible + ' of ' + total + ' projects'; },
            viewDetails: 'View Details',
            details: 'Details',
            liveDemo: 'Live Demo',
            liveBadge: 'Live',
            viewReport: 'View Report',
            downloadPbix: 'Download .pbix',
            github: 'GitHub',
            viewOnGithub: 'View on GitHub',
            openDemo: 'Open Demo / Report',
            viewManualPdf: 'View Manual PDF',
            copyLink: 'Copy link',
            linkCopied: 'Project link copied to clipboard',
            caseProblem: 'Business Problem',
            caseSolution: 'Technical Solution',
            caseImpact: 'Impact & Results',
            emptyProjectsTitle: 'No matching projects found',
            emptyProjectsDesc: 'Try adjusting the domain, tech stack, or search query.',
            resetFilters: 'Reset filters',
            emptyCertsTitle: 'No matching certifications found',
            emptyCertsDesc: 'Try another keyword (e.g., Python, Power BI, SQL, Google).',
            certsCount: function (n) { return n === 1 ? '1 certification' : n + ' certifications'; },
            openNewTab: 'Open in new tab',
            downloadPdf: 'Download Official PDF',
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

    function showToast(message) {
        var toast = document.getElementById('toast-notification');
        var toastMessage = document.getElementById('toast-message');
        if (!toast || !toastMessage) return;
        toastMessage.textContent = message;
        toast.classList.add('show');
        toast.setAttribute('aria-hidden', 'false');

        clearTimeout(showToast._timer);
        showToast._timer = setTimeout(function () {
            toast.classList.remove('show');
            toast.setAttribute('aria-hidden', 'true');
        }, 3200);
    }

    function copyTextToClipboard(value, successMsg, fallbackHref) {
        if (navigator.clipboard && window.isSecureContext) {
            navigator.clipboard.writeText(value).then(function () {
                showToast(successMsg);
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
        } catch (err) {
            if (fallbackHref) window.location.href = fallbackHref;
        }
    }

    // 1. Vector Field & Gradient Flow Background Canvas
    function initVectorField() {
        var canvas = document.getElementById('vector-field-bg');
        if (!canvas) return;

        var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        var ctx = canvas.getContext('2d');
        if (!ctx) return;

        var width, height, cols, rows;
        var animationFrameId = null;
        var isPaused = false;
        var spacing = 42;
        var mouse = { x: -1000, y: -1000, targetX: -1000, targetY: -1000, active: false };
        var particles = [];
        var particleCount = 40;
        var time = 0;

        function resize() {
            width = canvas.width = window.innerWidth;
            height = canvas.height = window.innerHeight;
            cols = Math.ceil(width / spacing) + 1;
            rows = Math.ceil(height / spacing) + 1;

            particles = [];
            for (var i = 0; i < particleCount; i++) {
                particles.push({
                    x: Math.random() * width,
                    y: Math.random() * height,
                    vx: 0,
                    vy: 0,
                    speed: 0.8 + Math.random() * 0.9,
                    life: Math.random() * 100,
                    maxLife: 90 + Math.random() * 90
                });
            }
        }

        function drawFrame() {
            ctx.clearRect(0, 0, width, height);

            var isDark = document.documentElement.getAttribute('data-theme') !== 'light';
            var baseColor = isDark ? 'rgba(234, 88, 12, ' : 'rgba(194, 65, 12, ';
            var activeColor = isDark ? 'rgba(251, 146, 60, ' : 'rgba(154, 52, 18, ';

            for (var i = 0; i < cols; i++) {
                for (var j = 0; j < rows; j++) {
                    var x = i * spacing;
                    var y = j * spacing;
                    var angle = Math.sin(x * 0.0032 + time * 0.35) * Math.cos(y * 0.0032 + time * 0.25) * Math.PI * 1.5;

                    var dx = mouse.x - x;
                    var dy = mouse.y - y;
                    var dist = Math.sqrt(dx * dx + dy * dy);
                    var influenceRadius = 240;

                    var alpha = isDark ? 0.085 : 0.065;
                    var strokeColor = baseColor + alpha + ')';
                    var lineLength = 11;

                    if (!reducedMotion && dist < influenceRadius && mouse.active) {
                        var factor = 1 - dist / influenceRadius;
                        var mouseAngle = Math.atan2(dy, dx) + Math.PI / 2;
                        angle = angle * (1 - factor) + mouseAngle * factor;
                        alpha = (isDark ? 0.09 : 0.07) + factor * (isDark ? 0.42 : 0.35);
                        strokeColor = activeColor + alpha.toFixed(3) + ')';
                        lineLength = 11 + factor * 7;
                    }

                    var vx = Math.cos(angle) * lineLength;
                    var vy = Math.sin(angle) * lineLength;

                    ctx.strokeStyle = strokeColor;
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(x - vx * 0.5, y - vy * 0.5);
                    ctx.lineTo(x + vx * 0.5, y + vy * 0.5);
                    ctx.stroke();
                }
            }

            if (reducedMotion) return;

            for (var k = 0; k < particles.length; k++) {
                var p = particles[k];
                p.life++;

                if (p.life > p.maxLife || p.x < 0 || p.x > width || p.y < 0 || p.y > height) {
                    p.x = Math.random() * width;
                    p.y = Math.random() * height;
                    p.life = 0;
                    p.maxLife = 80 + Math.random() * 100;
                }

                var pAngle = Math.sin(p.x * 0.0032 + time * 0.35) * Math.cos(p.y * 0.0032 + time * 0.25) * Math.PI * 1.5;
                var pdx = mouse.x - p.x;
                var pdy = mouse.y - p.y;
                var pDist = Math.sqrt(pdx * pdx + pdy * pdy);

                if (pDist < 200 && mouse.active) {
                    var pFactor = 1 - pDist / 200;
                    var pMouseAngle = Math.atan2(pdy, pdx) + Math.PI / 2;
                    pAngle = pAngle * (1 - pFactor) + pMouseAngle * pFactor;
                }

                p.vx = Math.cos(pAngle) * p.speed;
                p.vy = Math.sin(pAngle) * p.speed;
                p.x += p.vx;
                p.y += p.vy;

                var progress = p.life / p.maxLife;
                var pAlpha = Math.sin(progress * Math.PI) * (isDark ? 0.35 : 0.28);

                ctx.fillStyle = activeColor + pAlpha.toFixed(3) + ')';
                ctx.beginPath();
                ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        function animate() {
            if (isPaused || reducedMotion) return;
            time += 0.007;
            mouse.x += (mouse.targetX - mouse.x) * 0.08;
            mouse.y += (mouse.targetY - mouse.y) * 0.08;
            drawFrame();
            animationFrameId = requestAnimationFrame(animate);
        }

        window.addEventListener('resize', function () {
            resize();
            if (reducedMotion) drawFrame();
        });
        resize();

        if (reducedMotion) {
            drawFrame();
            return;
        }

        window.addEventListener('mousemove', function (e) {
            mouse.targetX = e.clientX;
            mouse.targetY = e.clientY;
            mouse.active = true;
        });

        window.addEventListener('mouseleave', function () {
            mouse.active = false;
            mouse.targetX = -1000;
            mouse.targetY = -1000;
        });

        document.addEventListener('visibilitychange', function () {
            if (document.hidden) {
                isPaused = true;
                if (animationFrameId) cancelAnimationFrame(animationFrameId);
            } else {
                isPaused = false;
                animationFrameId = requestAnimationFrame(animate);
            }
        });

        animationFrameId = requestAnimationFrame(animate);
    }

    // 2. Theme & Language Preference Controllers
    function initThemeAndLang(currentLang) {
        var themeToggle = document.getElementById('theme-toggle');
        if (themeToggle) {
            var themeIcon = themeToggle.querySelector('.theme-icon');
            var html = document.documentElement;
            var savedTheme = localStorage.getItem('theme') || 'dark';

            html.setAttribute('data-theme', savedTheme);
            if (themeIcon) themeIcon.textContent = savedTheme === 'dark' ? '🌙' : '☀️';

            themeToggle.addEventListener('click', function () {
                var currentTheme = html.getAttribute('data-theme');
                var newTheme = currentTheme === 'dark' ? 'light' : 'dark';
                html.setAttribute('data-theme', newTheme);
                localStorage.setItem('theme', newTheme);
                if (themeIcon) themeIcon.textContent = newTheme === 'dark' ? '🌙' : '☀️';
            });
        }

        var langToggle = document.getElementById('lang-toggle');
        if (langToggle) {
            langToggle.addEventListener('click', function () {
                var nextLang = currentLang === 'es' ? 'en' : 'es';
                try {
                    localStorage.setItem('preferredLanguage', nextLang);
                } catch (err) { /* ignore storage restrictions */ }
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
                window.scrollTo({ top: 0, behavior: 'smooth' });
            });
        }

        document.querySelectorAll('a[href^="#"]').forEach(function (anchor) {
            anchor.addEventListener('click', function (e) {
                var targetId = anchor.getAttribute('href');
                if (!targetId || targetId === '#') return;
                var target = document.querySelector(targetId);
                if (target) {
                    e.preventDefault();
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            });
        });
    }

    // 4. PDF Modal Controller (shared by Certificates, CV Preview & Project Manuals)
    function openPdfModal(pdfUrl, title, text) {
        var modal = document.getElementById('cert-modal');
        var titleElem = document.getElementById('cert-modal-title');
        var contentElem = document.getElementById('cert-modal-content');
        if (!modal || !titleElem || !contentElem) return;

        var safeTitle = escapeHtml(title);
        var safeUrl = escapeHtml(pdfUrl);

        titleElem.textContent = title;
        contentElem.innerHTML =
            '<iframe class="cert-pdf-iframe" src="' + safeUrl + '#toolbar=0&navpanes=0" title="' + safeTitle + '" loading="lazy"></iframe>' +
            '<div class="cert-modal-actions">' +
                '<a href="' + safeUrl + '" target="_blank" rel="noopener noreferrer" class="btn btn-secondary">' +
                    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>' +
                    text.openNewTab +
                '</a>' +
                '<a href="' + safeUrl + '" class="btn btn-primary" download>' +
                    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>' +
                    text.downloadPdf +
                '</a>' +
            '</div>';

        modal.style.display = 'block';
        document.body.style.overflow = 'hidden';
    }

    function closePdfModal() {
        var modal = document.getElementById('cert-modal');
        var contentElem = document.getElementById('cert-modal-content');
        if (modal && modal.style.display === 'block') {
            modal.style.display = 'none';
            document.body.style.overflow = 'auto';
            if (contentElem) {
                var iframe = contentElem.querySelector('iframe');
                if (iframe) iframe.src = '';
                contentElem.innerHTML = '';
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
        var debounceTimer;

        function buildPrimaryAction(project, extraClass, compactStyle) {
            var styleAttr = compactStyle ? ' style="' + compactStyle + '"' : '';
            if (project.demoUrl) {
                return '<a href="' + escapeHtml(project.demoUrl) + '" target="_blank" rel="noopener noreferrer" class="btn ' + extraClass + '"' + styleAttr + '>' +
                    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>' +
                    text.liveDemo +
                '</a>';
            }
            if (project.downloadUrl) {
                return '<a href="' + escapeHtml(project.downloadUrl) + '" class="btn ' + extraClass + '"' + styleAttr + ' download>' +
                    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>' +
                    text.downloadPbix +
                '</a>';
            }
            if (project.docsUrl && project.githubUrl && project.githubUrl.slice(-4).toLowerCase() === '.pdf') {
                return '<button type="button" class="btn ' + extraClass + '"' + styleAttr + ' data-action="open-pdf" data-pdf-url="' + escapeHtml(project.docsUrl) + '" data-pdf-title="' + escapeHtml(project.title) + '">' +
                    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
                    text.viewReport +
                '</button>';
            }
            return '<a href="' + escapeHtml(project.githubUrl) + '" target="_blank" rel="noopener noreferrer" class="btn ' + extraClass + '"' + styleAttr + '>' +
                '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"/></svg>' +
                text.github +
            '</a>';
        }

        function renderFeatured() {
            if (!featuredGrid) return;
            var featuredList = projects
                .filter(function (p) { return p.featured; })
                .sort(function (a, b) { return (a.featuredRank || 99) - (b.featuredRank || 99); });
            featuredGrid.innerHTML = '';

            featuredList.forEach(function (project) {
                var thumbHtml = project.thumbnail
                    ? '<div class="project-card-thumb"><img src="' + escapeHtml(project.thumbnail) + '" alt="' + escapeHtml(project.title) + '" loading="lazy"></div>'
                    : '';
                var highlightsHtml = (project.highlights && project.highlights.length)
                    ? '<div class="featured-highlights">' + project.highlights.map(function (h) {
                        return '<span class="highlight-pill">' + escapeHtml(h) + '</span>';
                    }).join('') + '</div>'
                    : '';

                var card = document.createElement('article');
                card.className = 'featured-card';
                card.innerHTML =
                    thumbHtml +
                    '<div class="project-card-header">' +
                        '<div class="project-card-category">' + escapeHtml(project.category) + '</div>' +
                        (project.demoUrl ? '<span class="badge-live">' + text.liveBadge + '</span>' : '') +
                    '</div>' +
                    '<h3 class="project-card-title">' + escapeHtml(project.title) + '</h3>' +
                    highlightsHtml +
                    '<p class="project-card-desc">' + escapeHtml(project.description) + '</p>' +
                    '<div class="project-card-actions">' +
                        '<button type="button" class="btn btn-primary" data-project-id="' + project.id + '">' + text.viewDetails + '</button>' +
                        buildPrimaryAction(project, 'btn-secondary', '') +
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

        function renderProjects(filteredProjects) {
            projectGrid.innerHTML = '';
            if (tableBody) tableBody.innerHTML = '';

            filteredProjects.forEach(function (project) {
                var liveBadgeHtml = project.demoUrl
                    ? '<span class="badge-live">' + text.liveBadge + '</span>'
                    : '';
                var thumbHtml = project.thumbnail
                    ? '<div class="project-card-thumb"><img src="' + escapeHtml(project.thumbnail) + '" alt="' + escapeHtml(project.title) + '" loading="lazy"></div>'
                    : '';

                var card = document.createElement('article');
                card.className = 'project-card';
                card.innerHTML =
                    thumbHtml +
                    '<div class="project-card-header">' +
                        '<div class="project-card-category">' + escapeHtml(project.category) + '</div>' +
                        liveBadgeHtml +
                    '</div>' +
                    '<h3 class="project-card-title">' + escapeHtml(project.title) + '</h3>' +
                    '<p class="project-card-desc">' + escapeHtml(project.description) + '</p>' +
                    '<div class="project-tag-list">' +
                        project.technologies.map(function (tech) {
                            return '<span class="tag-item">' + escapeHtml(tech) + '</span>';
                        }).join('') +
                    '</div>' +
                    '<div class="project-card-actions">' +
                        '<button type="button" class="btn btn-primary" data-project-id="' + project.id + '">' +
                            text.viewDetails +
                        '</button>' +
                        buildPrimaryAction(project, 'btn-secondary', '') +
                    '</div>';
                projectGrid.appendChild(card);

                if (tableBody) {
                    var tr = document.createElement('tr');
                    tr.innerHTML =
                        '<td><span class="table-id-badge">#' + String(project.id).padStart(2, '0') + '</span></td>' +
                        '<td>' +
                            '<div class="table-proj-title">' + escapeHtml(project.title) + liveBadgeHtml + '</div>' +
                            '<div class="table-proj-desc">' + escapeHtml(project.description) + '</div>' +
                        '</td>' +
                        '<td><span class="table-domain-tag">' + escapeHtml(project.category) + '</span></td>' +
                        '<td>' +
                            '<div style="display:flex;flex-wrap:wrap;gap:0.3rem;max-width:260px;">' +
                                project.technologies.slice(0, 3).map(function (tech) {
                                    return '<span class="tag-item" style="font-size:0.7rem;padding:0.1rem 0.4rem;">' + escapeHtml(tech) + '</span>';
                                }).join('') +
                                (project.technologies.length > 3
                                    ? '<span class="tag-item" style="font-size:0.7rem;padding:0.1rem 0.4rem;">+' + (project.technologies.length - 3) + '</span>'
                                    : '') +
                            '</div>' +
                        '</td>' +
                        '<td>' +
                            '<div class="table-actions">' +
                                '<button type="button" class="btn btn-secondary" style="padding:0.35rem 0.65rem;font-size:0.78rem;" data-project-id="' + project.id + '">' +
                                    text.details +
                                '</button>' +
                                buildPrimaryAction(project, 'btn-primary', 'padding:0.35rem 0.65rem;font-size:0.78rem;') +
                            '</div>' +
                        '</td>';
                    tableBody.appendChild(tr);
                }
            });

            projectCount.textContent = text.showing(filteredProjects.length, projects.length);
            syncViewContainers(filteredProjects.length > 0);
        }

        function matchesTechFilter(project, filterValue) {
            if (filterValue === 'all') return true;
            var f = filterValue.toLowerCase();
            return project.technologies.some(function (t) {
                var tl = t.toLowerCase();
                if (f === 'python') return tl.indexOf('python') !== -1;
                if (f === 'sql') return tl.indexOf('sql') !== -1 || tl.indexOf('sqlite') !== -1;
                if (f === 'r') return tl === 'r' || tl.indexOf('r ') === 0;
                if (f === 'power bi') return tl.indexOf('power bi') !== -1 || tl === 'bi' || tl.indexOf('dax') !== -1;
                if (f === 'machine learning') {
                    return tl.indexOf('machine learning') !== -1 || tl === 'ml' ||
                        tl.indexOf('xgboost') !== -1 || tl.indexOf('lightgbm') !== -1 ||
                        tl.indexOf('scikit-learn') !== -1 || tl.indexOf('random forest') !== -1 ||
                        tl.indexOf('deep learning') !== -1;
                }
                if (f === 'xai') return tl === 'xai' || tl === 'shap' || tl === 'lime' || tl === 'dice' || tl.indexOf('causal') !== -1;
                if (f === 'javascript') return tl.indexOf('javascript') !== -1 || tl.indexOf('react') !== -1 || tl.indexOf('vega') !== -1;
                return tl.indexOf(f) !== -1;
            });
        }

        function filterProjects(skipUrlSync) {
            var searchTerm = searchInput ? searchInput.value.toLowerCase().trim() : '';
            var filtered = projects.filter(function (project) {
                var matchesSearch = !searchTerm ||
                    project.title.toLowerCase().indexOf(searchTerm) !== -1 ||
                    project.description.toLowerCase().indexOf(searchTerm) !== -1 ||
                    (project.details && project.details.toLowerCase().indexOf(searchTerm) !== -1) ||
                    project.category.toLowerCase().indexOf(searchTerm) !== -1 ||
                    project.technologies.some(function (t) { return t.toLowerCase().indexOf(searchTerm) !== -1; });

                var matchesDomain = currentDomainFilter === 'all' || project.domain === currentDomainFilter;
                var matchesTech = matchesTechFilter(project, currentTechFilter);

                return matchesSearch && matchesDomain && matchesTech;
            });

            renderProjects(filtered);
            if (!skipUrlSync) syncUrlState();
        }

        function applyFilterButtonsUI() {
            domainFilterBtns.forEach(function (b) {
                b.classList.toggle('active', b.dataset.filterDomain === currentDomainFilter);
            });
            techFilterBtns.forEach(function (b) {
                b.classList.toggle('active', b.dataset.filterTech === currentTechFilter);
            });
            if (viewGridBtn && viewTableBtn) {
                viewGridBtn.classList.toggle('active', currentView === 'grid');
                viewTableBtn.classList.toggle('active', currentView === 'table');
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
        function openProjectModal(projectId, skipUrlSync) {
            var project = projects.find(function (p) { return p.id === projectId; });
            if (!project) return;

            var modal = document.getElementById('project-modal');
            var modalTitle = document.getElementById('modal-title');
            var modalContent = document.getElementById('modal-content');
            if (!modal || !modalTitle || !modalContent) return;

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
                actions.push(
                    '<a href="' + escapeHtml(project.downloadUrl) + '" class="btn btn-primary" download>' +
                        text.downloadPbix +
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

            var galleryHtml = '';
            if (project.gallery && project.gallery.length) {
                galleryHtml =
                    '<div class="modal-gallery">' +
                        project.gallery.map(function (item) {
                            return '<a class="modal-gallery-item" href="' + escapeHtml(item.src) + '" target="_blank" rel="noopener noreferrer">' +
                                '<img src="' + escapeHtml(item.src) + '" alt="' + escapeHtml(item.caption) + '" loading="lazy">' +
                                '<div class="modal-gallery-caption">' + escapeHtml(item.caption) + '</div>' +
                            '</a>';
                        }).join('') +
                    '</div>';
            }

            var caseStudyHtml = '';
            if (project.caseStudy) {
                caseStudyHtml =
                    '<div class="case-study-grid">' +
                        '<div class="case-study-box"><div class="case-study-label">' + text.caseProblem + '</div><div class="case-study-text">' + escapeHtml(project.caseStudy.problem) + '</div></div>' +
                        '<div class="case-study-box"><div class="case-study-label">' + text.caseSolution + '</div><div class="case-study-text">' + escapeHtml(project.caseStudy.solution) + '</div></div>' +
                        '<div class="case-study-box"><div class="case-study-label">' + text.caseImpact + '</div><div class="case-study-text">' + escapeHtml(project.caseStudy.impact) + '</div></div>' +
                    '</div>';
            }

            modalTitle.textContent = project.title;
            modalContent.innerHTML =
                '<div class="project-card-category" style="margin-bottom:0.8rem;">' + escapeHtml(project.category) + '</div>' +
                '<div class="project-tag-list">' +
                    project.technologies.map(function (tech) {
                        return '<span class="tag-item">' + escapeHtml(tech) + '</span>';
                    }).join('') +
                '</div>' +
                caseStudyHtml +
                '<p class="modal-desc">' + escapeHtml(project.details || project.description) + '</p>' +
                galleryHtml +
                '<div class="project-modal-actions">' + actions.join('') + '</div>';

            modal.style.display = 'block';
            document.body.style.overflow = 'hidden';
            activeModalProjectId = project.id;
            if (!skipUrlSync) syncUrlState();
        }

        function closeProjectModal(skipUrlSync) {
            var modal = document.getElementById('project-modal');
            if (modal && modal.style.display === 'block') {
                modal.style.display = 'none';
                document.body.style.overflow = 'auto';
                activeModalProjectId = null;
                if (!skipUrlSync) syncUrlState();
            }
        }

        if (viewGridBtn && viewTableBtn && tableContainer) {
            viewGridBtn.addEventListener('click', function () {
                currentView = 'grid';
                applyFilterButtonsUI();
                syncViewContainers(projectGrid.children.length > 0);
                syncUrlState();
            });

            viewTableBtn.addEventListener('click', function () {
                currentView = 'table';
                applyFilterButtonsUI();
                syncViewContainers(projectGrid.children.length > 0);
                syncUrlState();
            });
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
                openProjectModal(id, false);
                return;
            }

            var pdfTrigger = e.target.closest('[data-action="open-pdf"]');
            if (pdfTrigger) {
                e.preventDefault();
                closeProjectModal(false);
                var url = pdfTrigger.getAttribute('data-pdf-url');
                var title = pdfTrigger.getAttribute('data-pdf-title') || url;
                openPdfModal(url, title, text);
                return;
            }

            var copyProjTrigger = e.target.closest('[data-action="copy-project-link"]');
            if (copyProjTrigger) {
                e.preventDefault();
                var linkUrl = copyProjTrigger.getAttribute('data-project-link');
                if (linkUrl) copyTextToClipboard(linkUrl, text.linkCopied);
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
            if (e.key === 'Escape') closeProjectModal(false);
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
        } catch (err) { /* ignore invalid query strings */ }

        renderFeatured();
        applyFilterButtonsUI();
        filterProjects(true);

        if (initialProjectId !== null) {
            openProjectModal(initialProjectId, true);
        }
    }

    // 6. Certifications Featured Grid, Accordion, Dynamic Render & Search
    function initCertificates(categories, text) {
        var featuredHost = document.getElementById('featured-certs-grid');
        var container = document.getElementById('cert-accordion-group');
        var certSearchInput = document.getElementById('cert-search');
        var emptyCerts = document.getElementById('certs-empty');
        var certModal = document.getElementById('cert-modal');
        var certModalClose = document.getElementById('cert-modal-close');
        var debounceTimer;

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
                        '<span class="cert-issuer-tag">' + escapeHtml(item.issuer || 'Verified') + '</span>' +
                        '<svg class="cert-pdf-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
                    '</div>' +
                    '<div class="featured-cert-title">' + escapeHtml(item.title) + '</div>' +
                '</a>';
            }).join('');

            featuredHost.addEventListener('click', function (e) {
                var card = e.target.closest('.featured-cert-card');
                if (card) {
                    e.preventDefault();
                    openPdfModal(card.getAttribute('href'), card.getAttribute('data-cert-title') || card.getAttribute('href'), text);
                }
            });
        }

        if (!container) return;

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
                        '<div class="cert-list-grid">' +
                            cat.items.map(function (item) {
                                return '<a href="' + escapeHtml(item.url) + '" class="cert-download-card" data-cert-title="' + escapeHtml(item.title) + '">' +
                                    '<span>' + escapeHtml(item.title) + '</span>' +
                                    '<svg class="cert-pdf-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
                                '</a>';
                            }).join('') +
                        '</div>' +
                    '</div>';

                container.appendChild(block);
            });
        }

        renderAccordion();

        container.addEventListener('click', function (e) {
            var headerBtn = e.target.closest('.cert-header-btn');
            if (headerBtn) {
                var block = headerBtn.closest('.cert-category-block');
                if (!block) return;
                var isActive = block.classList.contains('active');
                block.classList.toggle('active', !isActive);
                headerBtn.setAttribute('aria-expanded', String(!isActive));
                return;
            }

            var card = e.target.closest('.cert-download-card');
            if (card) {
                e.preventDefault();
                var pdfUrl = card.getAttribute('href');
                var certTitle = card.getAttribute('data-cert-title') || pdfUrl;
                openPdfModal(pdfUrl, certTitle, text);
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
                            var title = card.textContent.toLowerCase();
                            var match = !query || title.indexOf(query) !== -1;
                            card.style.display = match ? 'flex' : 'none';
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

                    if (emptyCerts) {
                        emptyCerts.style.display = (query && totalMatches === 0) ? 'block' : 'none';
                    }
                }, 180);
            });
        }

        if (certModalClose) certModalClose.addEventListener('click', closePdfModal);
        if (certModal) {
            certModal.addEventListener('click', function (e) {
                if (e.target.id === 'cert-modal') closePdfModal();
            });
        }
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape') closePdfModal();
        });
    }

    // 7. Contact Actions (One-Click Email Copy + Toast)
    function initContact(text) {
        var emailButtons = document.querySelectorAll('[data-action="copy-email"]');
        emailButtons.forEach(function (btn) {
            btn.addEventListener('click', function (e) {
                e.preventDefault();
                copyTextToClipboard(EMAIL_ADDRESS, text.emailCopied, 'mailto:' + EMAIL_ADDRESS);
            });
        });
    }

    // 8. Master Initialization
    document.addEventListener('DOMContentLoaded', function () {
        var lang = document.documentElement.getAttribute('data-current-lang') || 'es';
        var text = I18N[lang] || I18N.es;
        var projects = (window.PORTFOLIO_PROJECTS && window.PORTFOLIO_PROJECTS[lang]) || [];
        var certificates = (window.PORTFOLIO_CERTIFICATES && window.PORTFOLIO_CERTIFICATES[lang]) || [];

        initVectorField();
        initThemeAndLang(lang);
        initNavigation();
        initProjects(projects, text);
        initCertificates(certificates, text);
        initContact(text);
    });
})();
