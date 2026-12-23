/**
 * js/animations.js
 * Progressive-enhancement motion layer powered by Motion (motion.dev),
 * Anime.js, Lenis smooth scrolling, and the View Transitions API.
 * Fully respects prefers-reduced-motion and degrades gracefully offline.
 */
(function () {
    'use strict';

    var reducedMotion = Boolean(
        window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
    var lenis = null;
    var rafId = null;
    var navIndicatorState = { el: null, activeLink: null };
    var CHECK_ICON_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';

    function getMotion() {
        return (window.Motion && typeof window.Motion.animate === 'function') ? window.Motion : null;
    }

    function getAnime() {
        return typeof window.anime === 'function' ? window.anime : null;
    }

    function delay(ms) {
        return new Promise(function (resolve) { setTimeout(resolve, ms); });
    }

    /* ------------------------------------------------------------------
     * Lenis Smooth Scroll
     * ------------------------------------------------------------------ */
    function initLenis() {
        if (reducedMotion || typeof window.Lenis !== 'function') return;
        try {
            lenis = new window.Lenis({
                duration: 0.95,
                easing: function (t) {
                    return Math.min(1, 1.001 - Math.pow(2, -10 * t));
                },
                smoothWheel: true
            });

            function raf(time) {
                if (lenis) lenis.raf(time);
                rafId = window.requestAnimationFrame(raf);
            }
            rafId = window.requestAnimationFrame(raf);

            window.addEventListener('beforeunload', function () {
                if (rafId !== null) window.cancelAnimationFrame(rafId);
                if (lenis && typeof lenis.destroy === 'function') lenis.destroy();
            });
        } catch (err) {
            lenis = null;
        }
    }

    function scrollToTarget(target) {
        if (lenis) {
            if (target === 0 || target === 'top') {
                lenis.scrollTo(0, { immediate: reducedMotion });
            } else {
                lenis.scrollTo(target, { offset: -76, immediate: reducedMotion });
            }
            return;
        }
        if (target === 0 || target === 'top') {
            window.scrollTo({ top: 0, behavior: reducedMotion ? 'auto' : 'smooth' });
        } else if (target && typeof target.scrollIntoView === 'function') {
            target.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
        }
    }

    function setScrollLocked(locked) {
        if (!lenis) return;
        try {
            if (locked) lenis.stop();
            else lenis.start();
        } catch (err) { /* safe no-op */ }
    }

    /* ------------------------------------------------------------------
     * Skeleton Loading Screen
     * ------------------------------------------------------------------ */
    function initSkeletonAndReveal(onReady) {
        var skel = document.getElementById('skeleton-loader');
        var called = false;
        function release() {
            if (called) return;
            called = true;
            if (typeof onReady === 'function') onReady();
        }

        if (!skel || reducedMotion) {
            if (skel) skel.classList.add('is-hidden');
            release();
            return;
        }

        var dismissed = false;
        var startTime = Date.now();
        var minMs = 260;

        function dismiss() {
            if (dismissed) return;
            dismissed = true;
            var elapsed = Date.now() - startTime;
            var waitMore = Math.max(0, minMs - elapsed);

            setTimeout(function () {
                var motion = getMotion();
                var finished = false;
                function finishHide() {
                    if (finished) return;
                    finished = true;
                    skel.classList.add('is-hidden');
                    skel.style.opacity = '';
                    skel.style.transform = '';
                    release();
                }

                if (motion) {
                    try {
                        motion.animate(
                            skel,
                            { opacity: [1, 0], scale: [1, 1.008] },
                            { duration: 0.34, ease: [0.22, 1, 0.36, 1] }
                        );
                        setTimeout(finishHide, 350);
                        return;
                    } catch (err) { /* fallback below */ }
                }

                skel.style.transition = 'opacity 0.28s ease, transform 0.28s ease';
                skel.style.opacity = '0';
                skel.style.transform = 'scale(1.006)';
                setTimeout(finishHide, 300);
            }, waitMore);
        }

        // Hard failsafe so skeleton never blocks the page
        var failsafe = setTimeout(dismiss, 1100);

        if (document.fonts && document.fonts.ready && typeof Promise === 'function') {
            Promise.race([document.fonts.ready, delay(420)]).then(function () {
                clearTimeout(failsafe);
                dismiss();
            }).catch(function () {
                clearTimeout(failsafe);
                dismiss();
            });
        } else {
            setTimeout(function () {
                clearTimeout(failsafe);
                dismiss();
            }, minMs);
        }
    }

    /* ------------------------------------------------------------------
     * Staggers (Cards, Table Rows, Cert Accordions)
     * ------------------------------------------------------------------ */
    function staggerCards(container) {
        if (reducedMotion || !container) return;
        var allCards = container.querySelectorAll('.project-card');
        if (!allCards.length) return;
        var targets = Array.prototype.slice.call(allCards, 0, 16);
        var animeLib = getAnime();

        if (animeLib) {
            animeLib.remove(targets);
            animeLib({
                targets: targets,
                opacity: [0, 1],
                translateY: [12, 0],
                scale: [0.985, 1],
                duration: 380,
                delay: animeLib.stagger(24),
                easing: 'easeOutCubic',
                complete: function () {
                    targets.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
            return;
        }

        targets.forEach(function (el, idx) {
            if (typeof el.animate === 'function') {
                el.animate(
                    [
                        { opacity: 0, transform: 'translateY(10px) scale(0.99)' },
                        { opacity: 1, transform: 'translateY(0) scale(1)' }
                    ],
                    { duration: 320, delay: idx * 20, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'backwards' }
                );
            }
        });
    }

    function staggerTableRows(tableBody) {
        if (reducedMotion || !tableBody) return;
        var rows = Array.prototype.slice.call(tableBody.querySelectorAll('tr'), 0, 14);
        if (!rows.length) return;
        var animeLib = getAnime();

        if (animeLib) {
            animeLib.remove(rows);
            animeLib({
                targets: rows,
                opacity: [0, 1],
                translateY: [8, 0],
                duration: 300,
                delay: animeLib.stagger(20),
                easing: 'easeOutCubic',
                complete: function () {
                    rows.forEach(function (row) {
                        row.style.opacity = '';
                        row.style.transform = '';
                    });
                }
            });
            return;
        }

        rows.forEach(function (row, idx) {
            if (typeof row.animate === 'function') {
                row.animate(
                    [
                        { opacity: 0, transform: 'translateY(6px)' },
                        { opacity: 1, transform: 'translateY(0)' }
                    ],
                    { duration: 260, delay: idx * 18, easing: 'ease-out', fill: 'backwards' }
                );
            }
        });
    }

    function animateCertAccordion(wrapperEl) {
        if (reducedMotion || !wrapperEl) return;
        var cards = Array.prototype.filter.call(
            wrapperEl.querySelectorAll('.cert-download-card'),
            function (el) { return el.style.display !== 'none'; }
        );
        if (!cards.length) return;
        var targets = cards.slice(0, 20);
        var animeLib = getAnime();

        if (animeLib) {
            animeLib.remove(targets);
            animeLib({
                targets: targets,
                opacity: [0, 1],
                translateY: [8, 0],
                duration: 280,
                delay: animeLib.stagger(18),
                easing: 'easeOutQuad',
                complete: function () {
                    targets.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }
    }

    /* ------------------------------------------------------------------
     * Modals (Origin-Aware Spring, Internal Cascades, PDF Skeleton)
     * ------------------------------------------------------------------ */
    function animateProjectModalContent(modalEl) {
        if (reducedMotion || !modalEl) return;
        var animeLib = getAnime();
        if (!animeLib) return;

        var blocks = modalEl.querySelectorAll(
            '.project-card-category, .modal-tech-line, .project-breakdown-item, .modal-desc, .modal-gallery-viewer, .modal-gallery, .project-modal-actions'
        );
        if (blocks.length) {
            animeLib.remove(blocks);
            animeLib({
                targets: blocks,
                opacity: [0, 1],
                translateY: [10, 0],
                duration: 320,
                delay: animeLib.stagger(35, { start: 70 }),
                easing: 'easeOutCubic',
                complete: function () {
                    blocks.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }

        var thumbs = modalEl.querySelectorAll('.modal-gallery-thumb-btn');
        if (thumbs.length) {
            animeLib.remove(thumbs);
            animeLib({
                targets: thumbs,
                opacity: [0, 1],
                scale: [0.94, 1],
                translateY: [6, 0],
                duration: 280,
                delay: animeLib.stagger(32, { start: 180 }),
                easing: 'easeOutCubic',
                complete: function () {
                    thumbs.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }
    }

    function animatePdfModalContent(modalEl) {
        if (!modalEl) return;
        var skel = modalEl.querySelector('.pdf-skeleton');
        var iframe = modalEl.querySelector('.cert-pdf-iframe');

        function revealIframe() {
            if (iframe) iframe.classList.remove('is-loading');
            if (!skel || skel.classList.contains('is-hidden')) return;
            if (reducedMotion) {
                skel.classList.add('is-hidden');
                return;
            }
            skel.style.opacity = '0';
            setTimeout(function () {
                skel.classList.add('is-hidden');
                skel.style.opacity = '';
            }, 220);
        }

        if (iframe && skel) {
            if (reducedMotion) {
                revealIframe();
            } else {
                var failsafeTimer = setTimeout(revealIframe, 1400);
                var onDoneLoad = function () {
                    clearTimeout(failsafeTimer);
                    revealIframe();
                };
                iframe.addEventListener('load', onDoneLoad, { once: true });
                iframe.addEventListener('error', onDoneLoad, { once: true });
            }
        }

        if (reducedMotion) return;
        var animeLib = getAnime();
        if (!animeLib) return;

        var iconShapes = modalEl.querySelectorAll('.modal-header svg path, .modal-header svg polyline');
        if (iconShapes.length) {
            animeLib.remove(iconShapes);
            animeLib({
                targets: iconShapes,
                strokeDashoffset: [animeLib.setDashoffset, 0],
                duration: 560,
                delay: animeLib.stagger(90),
                easing: 'easeInOutCubic',
                complete: function () {
                    iconShapes.forEach(function (el) {
                        el.style.strokeDasharray = '';
                        el.style.strokeDashoffset = '';
                    });
                }
            });
        }

        var actionBtns = modalEl.querySelectorAll('.cert-modal-actions .btn');
        if (actionBtns.length) {
            animeLib.remove(actionBtns);
            animeLib({
                targets: actionBtns,
                opacity: [0, 1],
                translateY: [8, 0],
                duration: 300,
                delay: animeLib.stagger(55, { start: 110 }),
                easing: 'easeOutCubic',
                complete: function () {
                    actionBtns.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }
    }

    function pulseCardTrigger(cardEl) {
        if (reducedMotion || !cardEl) return;
        var animeLib = getAnime();
        if (!animeLib) return;

        animeLib.remove(cardEl);
        animeLib({
            targets: cardEl,
            scale: [1, 0.982, 1],
            duration: 180,
            easing: 'easeOutQuad',
            complete: function () {
                cardEl.style.transform = '';
            }
        });

        var iconShapes = cardEl.querySelectorAll('.cert-pdf-icon path, .cert-pdf-icon polyline');
        if (iconShapes.length) {
            animeLib.remove(iconShapes);
            animeLib({
                targets: iconShapes,
                strokeDashoffset: [animeLib.setDashoffset, 0],
                duration: 360,
                easing: 'easeOutCubic',
                complete: function () {
                    iconShapes.forEach(function (el) {
                        el.style.strokeDasharray = '';
                        el.style.strokeDashoffset = '';
                    });
                }
            });
        }
    }

    function openModal(modalEl, triggerEl) {
        setScrollLocked(true);
        if (!modalEl) return;

        if (reducedMotion) {
            modalEl.classList.add('is-open');
            if (modalEl.id === 'cert-modal') animatePdfModalContent(modalEl);
            return;
        }

        var dx = 0;
        var dy = 18;
        if (triggerEl && typeof triggerEl.getBoundingClientRect === 'function') {
            var r = triggerEl.getBoundingClientRect();
            if (r.width > 0 || r.height > 0) {
                var cx = r.left + r.width / 2;
                var cy = r.top + r.height / 2;
                var rawDx = (cx - window.innerWidth / 2) * 0.22;
                var rawDy = (cy - window.innerHeight / 2) * 0.22;
                dx = Math.max(-90, Math.min(90, Math.round(rawDx)));
                dy = Math.max(-70, Math.min(70, Math.round(rawDy)));
            }
        }
        modalEl.dataset.originDx = String(dx);
        modalEl.dataset.originDy = String(dy);

        document.body.classList.add('modal-open-depth');
        window.requestAnimationFrame(function () {
            modalEl.classList.add('is-open');
        });

        var dialog = modalEl.querySelector('.modal-dialog');
        var motion = getMotion();

        if (motion) {
            motion.animate(modalEl, { opacity: [0, 1] }, { duration: 0.2, ease: 'easeOut' });
            if (dialog) {
                motion.animate(
                    dialog,
                    { opacity: [0, 1], x: [dx, 0], y: [dy, 0], scale: [0.955, 1] },
                    { type: 'spring', stiffness: 390, damping: 32 }
                );
                setTimeout(function () {
                    dialog.style.opacity = '';
                    dialog.style.transform = '';
                }, 420);
            }
        } else if (dialog && typeof dialog.animate === 'function') {
            dialog.animate(
                [
                    { opacity: 0, transform: 'translate3d(' + dx + 'px, ' + dy + 'px, 0) scale(0.955)' },
                    { opacity: 1, transform: 'translate3d(0, 0, 0) scale(1)' }
                ],
                { duration: 280, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
            );
        }

        if (modalEl.id === 'project-modal') {
            animateProjectModalContent(modalEl);
        } else if (modalEl.id === 'cert-modal') {
            animatePdfModalContent(modalEl);
        }
    }

    function closeModal(modalEl, onDone) {
        setScrollLocked(false);
        document.body.classList.remove('modal-open-depth');
        if (modalEl) modalEl.classList.remove('is-open');

        if (reducedMotion || !modalEl || modalEl.style.display !== 'block') {
            if (typeof onDone === 'function') onDone();
            return;
        }
        if (modalEl.dataset.closing === '1') return;
        modalEl.dataset.closing = '1';

        var dx = parseFloat(modalEl.dataset.originDx || '0') * 0.55;
        var dy = parseFloat(modalEl.dataset.originDy || '18') * 0.55;
        var dialog = modalEl.querySelector('.modal-dialog');
        var finished = false;
        function done() {
            if (finished) return;
            finished = true;
            delete modalEl.dataset.closing;
            modalEl.style.opacity = '';
            if (dialog) {
                dialog.style.opacity = '';
                dialog.style.transform = '';
            }
            if (typeof onDone === 'function') onDone();
        }

        var motion = getMotion();
        if (motion) {
            try {
                motion.animate(modalEl, { opacity: [1, 0] }, { duration: 0.16, ease: 'easeIn' });
                if (dialog) {
                    motion.animate(
                        dialog,
                        { opacity: [1, 0], x: [0, dx], y: [0, dy], scale: [1, 0.97] },
                        { duration: 0.16, ease: 'easeIn' }
                    );
                }
                setTimeout(done, 175);
                return;
            } catch (err) {
                done();
                return;
            }
        }
        done();
    }

    /* ------------------------------------------------------------------
     * View Transitions API Wrapper (Grid <-> Table & Filters)
     * ------------------------------------------------------------------ */
    function runViewTransition(updateFn, onAfter) {
        var grid = document.getElementById('project-grid');
        var table = document.getElementById('project-table-container');

        function applyVtn() {
            var gridVisible = grid && grid.style.display !== 'none';
            var tableVisible = table && table.style.display !== 'none';
            if (grid) grid.style.viewTransitionName = gridVisible ? 'project-results' : '';
            if (table) table.style.viewTransitionName = tableVisible ? 'project-results' : '';
        }

        function clearVtn() {
            if (grid) grid.style.viewTransitionName = '';
            if (table) table.style.viewTransitionName = '';
        }

        if (reducedMotion || typeof document.startViewTransition !== 'function') {
            if (typeof updateFn === 'function') updateFn();
            if (typeof onAfter === 'function') onAfter();
            return;
        }

        try {
            applyVtn();
            var transition = document.startViewTransition(function () {
                if (typeof updateFn === 'function') updateFn();
                applyVtn();
            });
            if (transition && transition.finished && typeof transition.finished.then === 'function') {
                transition.finished.then(function () {
                    clearVtn();
                    if (typeof onAfter === 'function') onAfter();
                }).catch(function () {
                    clearVtn();
                });
            } else {
                clearVtn();
                if (typeof onAfter === 'function') onAfter();
            }
        } catch (err) {
            clearVtn();
            if (typeof updateFn === 'function') updateFn();
            if (typeof onAfter === 'function') onAfter();
        }
    }

    /* ------------------------------------------------------------------
     * Hero Entrance & MV Waveform SVG Trace
     * ------------------------------------------------------------------ */
    function traceSvgMark(svgEl, durationMs) {
        var animeLib = getAnime();
        if (!animeLib || !svgEl || svgEl.dataset.tracing === '1') return;
        var shapes = svgEl.querySelectorAll('polyline');
        if (!shapes.length) return;
        svgEl.dataset.tracing = '1';
        animeLib({
            targets: shapes,
            strokeDashoffset: [animeLib.setDashoffset, 0],
            duration: durationMs || 620,
            easing: 'easeInOutCubic',
            complete: function () {
                shapes.forEach(function (el) {
                    el.style.strokeDasharray = '';
                    el.style.strokeDashoffset = '';
                });
                delete svgEl.dataset.tracing;
            }
        });
    }

    function initHeroEntrance() {
        var animeLib = getAnime();
        if (!animeLib) return;

        var emblemShapes = document.querySelectorAll('.hero-emblem circle, .hero-emblem polyline');
        if (emblemShapes.length) {
            animeLib({
                targets: emblemShapes,
                strokeDashoffset: [animeLib.setDashoffset, 0],
                duration: 950,
                delay: animeLib.stagger(120),
                easing: 'easeInOutCubic',
                complete: function () {
                    emblemShapes.forEach(function (el) {
                        el.style.strokeDasharray = '';
                        el.style.strokeDashoffset = '';
                    });
                }
            });
        }

        var divider = document.querySelector('.hero-divider');
        if (divider) {
            animeLib({
                targets: divider,
                scaleX: [0, 1],
                duration: 520,
                delay: 180,
                easing: 'easeOutCubic',
                complete: function () { divider.style.transform = ''; }
            });
        }

        var heroSeq = document.querySelectorAll(
            '.hero-name-part, .hero-title, .hero-description, .hero-actions, .hero-social-row'
        );
        if (heroSeq.length) {
            animeLib({
                targets: heroSeq,
                opacity: [0, 1],
                translateY: [14, 0],
                duration: 560,
                delay: animeLib.stagger(75, { start: 80 }),
                easing: 'easeOutCubic',
                complete: function () {
                    heroSeq.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }

        var navBrand = document.querySelector('.nav-brand');
        if (navBrand) {
            var navSvg = navBrand.querySelector('.brand-mark');
            navBrand.addEventListener('mouseenter', function () {
                traceSvgMark(navSvg, 560);
            });
        }
        var heroEmblem = document.querySelector('.hero-emblem');
        if (heroEmblem) {
            heroEmblem.addEventListener('mouseenter', function () {
                traceSvgMark(heroEmblem, 620);
            });
        }
    }

    /* ------------------------------------------------------------------
     * Scroll Progress Hairline & Back-to-Top SVG Reading Ring
     * ------------------------------------------------------------------ */
    function initScrollProgress() {
        var bar = document.getElementById('scroll-progress');
        if (!bar) return;
        var motion = getMotion();

        if (motion && typeof motion.scroll === 'function') {
            try {
                motion.scroll(motion.animate(bar, { scaleX: [0, 1] }, { ease: 'linear' }));
                return;
            } catch (err) { /* fallback below */ }
        }

        function update() {
            var max = document.documentElement.scrollHeight - window.innerHeight;
            var ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
            bar.style.transform = 'scaleX(' + ratio.toFixed(4) + ')';
        }
        window.addEventListener('scroll', update, { passive: true });
        window.addEventListener('resize', update, { passive: true });
        update();
    }

    function initBackToTopRing() {
        var circle = document.getElementById('back-to-top-progress');
        if (!circle) return;
        var circumference = 119.38;

        function update() {
            var max = document.documentElement.scrollHeight - window.innerHeight;
            var ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
            circle.style.strokeDashoffset = (circumference * (1 - ratio)).toFixed(2);
        }

        window.addEventListener('scroll', update, { passive: true });
        window.addEventListener('resize', update, { passive: true });
        update();
    }

    /* ------------------------------------------------------------------
     * Sliding Indicators (Navbar Underline & Filter/ViewSwitch Spring Pills)
     * ------------------------------------------------------------------ */
    function moveNavIndicator(linkEl, instant) {
        var indicator = navIndicatorState.el;
        if (!indicator) return;

        if (!linkEl || window.innerWidth <= 768 || linkEl.classList.contains('nav-cta') || window.scrollY < 160) {
            indicator.style.opacity = '0';
            navIndicatorState.activeLink = linkEl || null;
            return;
        }

        navIndicatorState.activeLink = linkEl;
        var x = linkEl.offsetLeft;
        var w = linkEl.offsetWidth;
        var motion = getMotion();

        if (instant || reducedMotion) {
            indicator.style.transition = '';
            indicator.style.transform = 'translateX(' + x + 'px)';
            indicator.style.width = w + 'px';
            indicator.style.opacity = '1';
            return;
        }

        if (motion) {
            try {
                motion.animate(
                    indicator,
                    { x: x, width: w, opacity: 1 },
                    { type: 'spring', stiffness: 420, damping: 34 }
                );
                return;
            } catch (err) { /* fallback below */ }
        }

        indicator.style.transition = 'transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), width 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.18s ease';
        indicator.style.transform = 'translateX(' + x + 'px)';
        indicator.style.width = w + 'px';
        indicator.style.opacity = '1';
    }

    function initActiveNavHighlight() {
        var navLinksEl = document.getElementById('nav-links');
        var links = document.querySelectorAll('.nav-links a[href^="#"]');
        if (!links.length) return;
        var map = {};
        var sections = [];

        if (navLinksEl && !reducedMotion) {
            var indicator = navLinksEl.querySelector('.nav-active-indicator');
            if (!indicator) {
                indicator = document.createElement('span');
                indicator.className = 'nav-active-indicator';
                indicator.setAttribute('aria-hidden', 'true');
                navLinksEl.appendChild(indicator);
            }
            navLinksEl.classList.add('has-indicator');
            navIndicatorState.el = indicator;
        }

        links.forEach(function (a) {
            var id = (a.getAttribute('href') || '').slice(1);
            var sec = id ? document.getElementById(id) : null;
            if (sec) {
                map[id] = a;
                sections.push(sec);
            }
        });
        if (!sections.length) return;

        function setActive(id) {
            var activeLink = (id && map[id] && !map[id].classList.contains('nav-cta')) ? map[id] : null;
            links.forEach(function (a) { a.classList.remove('is-active'); });
            if (activeLink && window.scrollY >= 160) {
                activeLink.classList.add('is-active');
            }
            moveNavIndicator(activeLink, false);
        }

        if (typeof window.IntersectionObserver === 'function') {
            var observer = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) setActive(entry.target.id);
                });
            }, { rootMargin: '-38% 0px -52% 0px', threshold: 0.01 });
            sections.forEach(function (sec) { observer.observe(sec); });
        }

        window.addEventListener('scroll', function () {
            if (window.scrollY < 160) {
                links.forEach(function (a) { a.classList.remove('is-active'); });
                moveNavIndicator(null, false);
            }
        }, { passive: true });

        var resizeTimer;
        window.addEventListener('resize', function () {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(function () {
                moveNavIndicator(navIndicatorState.activeLink, true);
                syncFilterIndicators(true);
            }, 100);
        });
    }

    function syncSlidingPill(groupEl, activeSelector, instant) {
        if (!groupEl) return;
        var pill = groupEl.querySelector('.sliding-pill');
        if (!pill) {
            pill = document.createElement('span');
            pill.className = 'sliding-pill';
            pill.setAttribute('aria-hidden', 'true');
            groupEl.insertBefore(pill, groupEl.firstChild);
        }
        groupEl.classList.add('has-pill-indicator');

        if (!groupEl.offsetParent) return;
        var activeBtn = groupEl.querySelector(activeSelector);
        if (!activeBtn) {
            pill.style.opacity = '0';
            return;
        }

        var x = activeBtn.offsetLeft;
        var y = activeBtn.offsetTop;
        var w = activeBtn.offsetWidth;
        var h = activeBtn.offsetHeight;
        var hasBeenPlaced = pill.dataset.placed === '1';
        var useInstant = Boolean(instant || reducedMotion || !hasBeenPlaced);
        pill.dataset.placed = '1';

        if (useInstant) {
            pill.style.transition = '';
            pill.style.transform = 'translate3d(' + x + 'px, ' + y + 'px, 0)';
            pill.style.width = w + 'px';
            pill.style.height = h + 'px';
            pill.style.opacity = '1';
            return;
        }

        var motion = getMotion();
        if (motion) {
            try {
                motion.animate(
                    pill,
                    { x: x, y: y, width: w, height: h, opacity: 1 },
                    { type: 'spring', stiffness: 460, damping: 36 }
                );
                return;
            } catch (err) { /* fallback below */ }
        }

        pill.style.transition = 'transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), width 0.26s cubic-bezier(0.22, 1, 0.36, 1), height 0.22s ease, opacity 0.16s ease';
        pill.style.transform = 'translate3d(' + x + 'px, ' + y + 'px, 0)';
        pill.style.width = w + 'px';
        pill.style.height = h + 'px';
        pill.style.opacity = '1';
    }

    function syncFilterIndicators(instant) {
        syncSlidingPill(document.getElementById('domain-filters'), '.filter-btn.active', instant);
        syncSlidingPill(document.getElementById('tech-filters'), '.filter-btn.active', instant);
        syncSlidingPill(document.querySelector('.view-switch-group'), '.view-switch-btn.active', instant);
    }

    /* ------------------------------------------------------------------
     * Scroll-Linked Experience Timeline
     * ------------------------------------------------------------------ */
    function initExperienceTimeline() {
        var expList = document.getElementById('experience-list');
        var fill = document.getElementById('experience-timeline-fill');
        if (!expList || !fill) return;
        var items = Array.prototype.slice.call(expList.querySelectorAll('.experience-item'));

        if (reducedMotion) {
            fill.style.transform = 'scaleY(1)';
            items.forEach(function (item) { item.classList.add('is-reached'); });
            return;
        }

        var motion = getMotion();
        var usedMotionScroll = false;
        if (motion && typeof motion.scroll === 'function') {
            try {
                motion.scroll(
                    motion.animate(fill, { scaleY: [0, 1] }, { ease: 'linear' }),
                    { target: expList, offset: ['start 0.82', 'end 0.55'] }
                );
                usedMotionScroll = true;
            } catch (err) {
                usedMotionScroll = false;
            }
        }

        function updateDotsAndFallback() {
            var vh = window.innerHeight || 800;
            var triggerY = vh * 0.82;

            if (!usedMotionScroll) {
                var rect = expList.getBoundingClientRect();
                var start = vh * 0.82;
                var end = vh * 0.55;
                var total = Math.max(1, rect.height + (start - end));
                var progress = Math.min(1, Math.max(0, (start - rect.top) / total));
                fill.style.transform = 'scaleY(' + progress.toFixed(4) + ')';
            }

            items.forEach(function (item) {
                var r = item.getBoundingClientRect();
                item.classList.toggle('is-reached', r.top <= triggerY);
            });
        }

        window.addEventListener('scroll', updateDotsAndFallback, { passive: true });
        window.addEventListener('resize', updateDotsAndFallback, { passive: true });
        updateDotsAndFallback();
    }

    /* ------------------------------------------------------------------
     * Theme Transition (Circular View Transition + Icon Rotation)
     * ------------------------------------------------------------------ */
    function transitionTheme(toggleBtn, applyThemeFn) {
        function finishWithEvent() {
            if (typeof applyThemeFn === 'function') applyThemeFn();
            try {
                window.dispatchEvent(new CustomEvent('portfolio:themechange'));
            } catch (err) { /* IE/old fallback not needed */ }
        }

        var icon = toggleBtn ? toggleBtn.querySelector('.theme-icon') : null;
        var animeLib = getAnime();
        function animateIcon() {
            if (!icon || reducedMotion || !animeLib) return;
            animeLib.remove(icon);
            animeLib({
                targets: icon,
                rotate: [-90, 0],
                scale: [0.68, 1],
                opacity: [0.35, 1],
                duration: 380,
                easing: 'easeOutBack',
                complete: function () {
                    icon.style.transform = '';
                    icon.style.opacity = '';
                }
            });
        }

        if (reducedMotion || typeof document.startViewTransition !== 'function' || !toggleBtn) {
            finishWithEvent();
            animateIcon();
            return;
        }

        var rect = toggleBtn.getBoundingClientRect();
        var cx = rect.left + rect.width / 2;
        var cy = rect.top + rect.height / 2;
        var maxR = Math.hypot(
            Math.max(cx, window.innerWidth - cx),
            Math.max(cy, window.innerHeight - cy)
        );
        var root = document.documentElement;
        root.classList.add('theme-transitioning');

        try {
            var transition = document.startViewTransition(function () {
                finishWithEvent();
            });
            if (transition && transition.ready && typeof transition.ready.then === 'function') {
                transition.ready.then(function () {
                    animateIcon();
                    root.animate(
                        {
                            clipPath: [
                                'circle(0px at ' + cx + 'px ' + cy + 'px)',
                                'circle(' + maxR + 'px at ' + cx + 'px ' + cy + 'px)'
                            ]
                        },
                        {
                            duration: 420,
                            easing: 'cubic-bezier(0.22, 1, 0.36, 1)',
                            pseudoElement: '::view-transition-new(root)'
                        }
                    );
                }).catch(function () { /* ignore */ });
            }
            if (transition && transition.finished && typeof transition.finished.then === 'function') {
                transition.finished.then(function () {
                    root.classList.remove('theme-transitioning');
                }).catch(function () {
                    root.classList.remove('theme-transitioning');
                });
            } else {
                root.classList.remove('theme-transitioning');
            }
        } catch (err) {
            root.classList.remove('theme-transitioning');
            finishWithEvent();
            animateIcon();
        }
    }

    /* ------------------------------------------------------------------
     * Micro-Interactions (Copy Check, Toast Check, Counters, Gallery Swap)
     * ------------------------------------------------------------------ */
    function animateCopySuccess(triggerBtn) {
        if (!triggerBtn) return;
        var svg = triggerBtn.querySelector('svg');
        if (!svg) return;

        if (!triggerBtn.dataset.origIconHtml) {
            triggerBtn.dataset.origIconHtml = svg.outerHTML;
        }
        if (triggerBtn.dataset.copyRestoreTimer) {
            clearTimeout(parseInt(triggerBtn.dataset.copyRestoreTimer, 10));
        }

        triggerBtn.classList.add('is-copied');
        svg.outerHTML = CHECK_ICON_SVG;
        var newSvg = triggerBtn.querySelector('svg');
        var poly = newSvg ? newSvg.querySelector('polyline') : null;
        var animeLib = getAnime();

        if (!reducedMotion && animeLib && poly) {
            animeLib({
                targets: poly,
                strokeDashoffset: [animeLib.setDashoffset, 0],
                duration: 360,
                easing: 'easeOutCubic'
            });
        }

        var timerId = setTimeout(function () {
            var currentSvg = triggerBtn.querySelector('svg');
            if (currentSvg && triggerBtn.dataset.origIconHtml) {
                currentSvg.outerHTML = triggerBtn.dataset.origIconHtml;
            }
            triggerBtn.classList.remove('is-copied');
            delete triggerBtn.dataset.copyRestoreTimer;
        }, 1800);
        triggerBtn.dataset.copyRestoreTimer = String(timerId);
    }

    function animateToastCheck() {
        var toast = document.getElementById('toast-notification');
        if (!toast || reducedMotion) return;
        var poly = toast.querySelector('.toast-icon polyline');
        var animeLib = getAnime();
        if (!poly || !animeLib) return;
        animeLib.remove(poly);
        animeLib({
            targets: poly,
            strokeDashoffset: [animeLib.setDashoffset, 0],
            duration: 320,
            easing: 'easeOutCubic'
        });
    }

    function animateCounter(el, fromVal, toVal, formatFn) {
        if (!el || typeof formatFn !== 'function') return;
        var animeLib = getAnime();
        if (reducedMotion || !animeLib || fromVal === toVal) {
            el.textContent = formatFn(toVal);
            return;
        }
        var obj = { val: fromVal };
        animeLib({
            targets: obj,
            val: toVal,
            round: 1,
            duration: 340,
            easing: 'easeOutCubic',
            update: function () {
                el.textContent = formatFn(Math.round(obj.val));
            }
        });
    }

    function initCertCountUp() {
        var el = document.getElementById('cert-total-count');
        if (!el) return;
        var target = parseInt(el.textContent, 10);
        if (isNaN(target) || target <= 0 || reducedMotion) return;
        var done = false;

        function run() {
            if (done) return;
            done = true;
            var animeLib = getAnime();
            if (!animeLib) {
                el.textContent = String(target);
                return;
            }
            var obj = { val: 0 };
            animeLib({
                targets: obj,
                val: target,
                round: 1,
                duration: 520,
                easing: 'easeOutCubic',
                update: function () {
                    el.textContent = String(Math.round(obj.val));
                }
            });
        }

        var motion = getMotion();
        if (motion && typeof motion.inView === 'function') {
            try {
                motion.inView(el, run, { margin: '0px 0px -30px 0px' });
                return;
            } catch (err) { /* fallback below */ }
        }
        if (typeof window.IntersectionObserver === 'function') {
            var io = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        run();
                        io.unobserve(el);
                    }
                });
            }, { threshold: 0.2 });
            io.observe(el);
        }
    }

    function swapGalleryImage(imgEl, captionEl, nextSrc, nextCaption, direction) {
        if (!imgEl) return;
        var dir = direction >= 0 ? 1 : -1;

        function commitSwap() {
            imgEl.src = nextSrc;
            imgEl.alt = nextCaption || '';
            if (captionEl) captionEl.textContent = nextCaption || '';
        }

        if (reducedMotion) {
            commitSwap();
            return;
        }

        var motion = getMotion();
        if (motion) {
            try {
                motion.animate(
                    imgEl,
                    { opacity: [1, 0], x: [0, -10 * dir] },
                    { duration: 0.11, ease: 'easeIn' }
                );
                setTimeout(function () {
                    commitSwap();
                    motion.animate(
                        imgEl,
                        { opacity: [0, 1], x: [12 * dir, 0] },
                        { duration: 0.22, ease: [0.22, 1, 0.36, 1] }
                    );
                }, 115);
                return;
            } catch (err) { /* fallback below */ }
        }

        var animeLib = getAnime();
        if (animeLib) {
            animeLib.remove(imgEl);
            animeLib({
                targets: imgEl,
                opacity: [1, 0],
                translateX: [0, -10 * dir],
                duration: 110,
                easing: 'easeInQuad',
                complete: function () {
                    commitSwap();
                    animeLib({
                        targets: imgEl,
                        opacity: [0, 1],
                        translateX: [12 * dir, 0],
                        duration: 220,
                        easing: 'easeOutCubic',
                        complete: function () {
                            imgEl.style.opacity = '';
                            imgEl.style.transform = '';
                        }
                    });
                }
            });
            return;
        }

        commitSwap();
    }

    /* ------------------------------------------------------------------
     * Below-Fold Editorial Scroll Reveals
     * ------------------------------------------------------------------ */
    function initScrollReveals() {
        var selector = '.section-header, .about-card, .stack-card, .featured-card, .featured-cert-card, .cert-category-block, .contact-card';
        var els = document.querySelectorAll(selector);
        if (!els.length) return;

        var motion = getMotion();
        var pending = [];
        var thresholdY = window.innerHeight * 0.95;

        els.forEach(function (el) {
            var rect = el.getBoundingClientRect();
            if (rect.top > thresholdY) {
                el.style.opacity = '0';
                el.style.transform = 'translateY(16px)';
                pending.push(el);
            }
        });

        function revealElement(el) {
            if (el.dataset.revealed === '1') return;
            el.dataset.revealed = '1';
            if (motion) {
                try {
                    motion.animate(
                        el,
                        { opacity: [0, 1], y: [16, 0] },
                        { duration: 0.46, ease: [0.22, 1, 0.36, 1] }
                    );
                    setTimeout(function () {
                        el.style.opacity = '';
                        el.style.transform = '';
                    }, 520);
                    return;
                } catch (err) { /* fallback below */ }
            }
            el.style.transition = 'opacity 0.42s ease, transform 0.42s cubic-bezier(0.22, 1, 0.36, 1)';
            el.style.opacity = '1';
            el.style.transform = 'translateY(0)';
            setTimeout(function () {
                el.style.transition = '';
                el.style.opacity = '';
                el.style.transform = '';
            }, 480);
        }

        if (!pending.length) return;

        if (motion && typeof motion.inView === 'function') {
            pending.forEach(function (el) {
                try {
                    motion.inView(el, function () {
                        revealElement(el);
                    }, { margin: '0px 0px -48px 0px' });
                } catch (err) {
                    revealElement(el);
                }
            });
        } else if (typeof window.IntersectionObserver === 'function') {
            var io = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        revealElement(entry.target);
                        io.unobserve(entry.target);
                    }
                });
            }, { rootMargin: '0px 0px -48px 0px', threshold: 0.05 });
            pending.forEach(function (el) { io.observe(el); });
        } else {
            pending.forEach(revealElement);
        }

        window.addEventListener('scroll', function () {
            var vh = window.innerHeight || 800;
            pending.forEach(function (el) {
                if (el.dataset.revealed === '1') return;
                if (el.getBoundingClientRect().top < vh * 1.02) revealElement(el);
            });
        }, { passive: true });
    }

    /* ------------------------------------------------------------------
     * Disclosures (Academic Archive & Advanced Filters)
     * ------------------------------------------------------------------ */
    function initDisclosures() {
        var academicDetails = document.getElementById('academic-archive');
        if (academicDetails) {
            academicDetails.addEventListener('toggle', function () {
                if (academicDetails.open) {
                    staggerCards(document.getElementById('academic-project-grid'));
                }
            });
        }

        var advDetails = document.getElementById('advanced-filters');
        if (advDetails) {
            advDetails.addEventListener('toggle', function () {
                var body = advDetails.querySelector('.filters-disclosure-body');
                var animeLib = getAnime();
                if (advDetails.open) {
                    syncSlidingPill(document.getElementById('tech-filters'), '.filter-btn.active', true);
                }
                if (advDetails.open && body && animeLib) {
                    animeLib.remove(body);
                    animeLib({
                        targets: body,
                        opacity: [0, 1],
                        translateY: [-6, 0],
                        duration: 240,
                        easing: 'easeOutCubic',
                        complete: function () {
                            body.style.opacity = '';
                            body.style.transform = '';
                        }
                    });
                }
            });
        }
    }

    /* ------------------------------------------------------------------
     * Card Perimeter Spotlight, Skill Chips & Cert Distribution Bar
     * ------------------------------------------------------------------ */
    function initCardSpotlight() {
        if (reducedMotion) return;
        var grids = [
            document.getElementById('featured-grid'),
            document.getElementById('project-grid'),
            document.getElementById('academic-project-grid')
        ];
        grids.forEach(function (grid) {
            if (!grid) return;
            grid.addEventListener('pointermove', function (e) {
                if (e.pointerType === 'touch') return;
                var card = e.target.closest('.project-card, .featured-card');
                if (!card) return;
                var r = card.getBoundingClientRect();
                card.style.setProperty('--mx', Math.round(e.clientX - r.left) + 'px');
                card.style.setProperty('--my', Math.round(e.clientY - r.top) + 'px');
            });
        });
    }

    function initSkillChipReveals() {
        var cards = document.querySelectorAll('.stack-card');
        if (!cards.length || reducedMotion) return;
        var animeLib = getAnime();
        if (!animeLib) return;

        function animateChips(card) {
            if (card.dataset.chipsAnimated === '1') return;
            card.dataset.chipsAnimated = '1';
            var chips = card.querySelectorAll('.skill-chip');
            if (!chips.length) return;
            animeLib.remove(chips);
            animeLib({
                targets: chips,
                opacity: [0, 1],
                translateY: [6, 0],
                duration: 260,
                delay: animeLib.stagger(24, { start: 80 }),
                easing: 'easeOutCubic',
                complete: function () {
                    chips.forEach(function (el) {
                        el.style.opacity = '';
                        el.style.transform = '';
                    });
                }
            });
        }

        var motion = getMotion();
        if (motion && typeof motion.inView === 'function') {
            cards.forEach(function (card) {
                try {
                    motion.inView(card, function () { animateChips(card); }, { margin: '0px 0px -30px 0px' });
                } catch (err) {
                    animateChips(card);
                }
            });
        } else if (typeof window.IntersectionObserver === 'function') {
            var io = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        animateChips(entry.target);
                        io.unobserve(entry.target);
                    }
                });
            }, { threshold: 0.15 });
            cards.forEach(function (card) { io.observe(card); });
        }
    }

    function initCertDistBarAnim() {
        var block = document.getElementById('cert-dist-block');
        if (!block || reducedMotion) return;
        var bar = block.querySelector('.cert-dist-bar');
        if (!bar) return;

        var done = false;
        function run() {
            if (done) return;
            done = true;
            var motion = getMotion();
            if (motion) {
                try {
                    motion.animate(bar, { scaleX: [0, 1] }, { duration: 0.62, ease: [0.22, 1, 0.36, 1] });
                    setTimeout(function () { bar.style.transform = ''; }, 680);
                    return;
                } catch (err) { /* fallback below */ }
            }
            var animeLib = getAnime();
            if (animeLib) {
                animeLib({
                    targets: bar,
                    scaleX: [0, 1],
                    duration: 620,
                    easing: 'easeOutCubic',
                    complete: function () { bar.style.transform = ''; }
                });
            }
        }

        var motion = getMotion();
        if (motion && typeof motion.inView === 'function') {
            try {
                motion.inView(bar, run, { margin: '0px 0px -30px 0px' });
                return;
            } catch (err) { /* fallback below */ }
        }
        if (typeof window.IntersectionObserver === 'function') {
            var io = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        run();
                        io.unobserve(bar);
                    }
                });
            }, { threshold: 0.15 });
            io.observe(bar);
        }
    }

    function transitionModalBody(bodyEl, direction, updateFn) {
        if (!bodyEl || reducedMotion) {
            if (typeof updateFn === 'function') updateFn();
            return;
        }
        var dir = direction >= 0 ? 1 : -1;
        var modalEl = bodyEl.closest('.modal');
        var motion = getMotion();

        if (motion) {
            try {
                motion.animate(
                    bodyEl,
                    { opacity: [1, 0], x: [0, -14 * dir] },
                    { duration: 0.11, ease: 'easeIn' }
                );
                setTimeout(function () {
                    if (typeof updateFn === 'function') updateFn();
                    motion.animate(
                        bodyEl,
                        { opacity: [0, 1], x: [14 * dir, 0] },
                        { duration: 0.22, ease: [0.22, 1, 0.36, 1] }
                    );
                    setTimeout(function () {
                        bodyEl.style.opacity = '';
                        bodyEl.style.transform = '';
                    }, 260);
                    if (modalEl && modalEl.id === 'project-modal') {
                        animateProjectModalContent(modalEl);
                    }
                }, 115);
                return;
            } catch (err) { /* fallback below */ }
        }

        if (typeof updateFn === 'function') updateFn();
        if (modalEl && modalEl.id === 'project-modal') {
            animateProjectModalContent(modalEl);
        }
    }

    // Public controller API for js/app.js
    window.PORTFOLIO_ANIMATE = {
        scrollTo: scrollToTarget,
        setScrollLocked: setScrollLocked,
        staggerCards: staggerCards,
        staggerTableRows: staggerTableRows,
        animateCertAccordion: animateCertAccordion,
        openModal: openModal,
        closeModal: closeModal,
        pulseCardTrigger: pulseCardTrigger,
        transitionModalBody: transitionModalBody,
        syncFilterIndicators: syncFilterIndicators,
        runViewTransition: runViewTransition,
        transitionTheme: transitionTheme,
        animateCopySuccess: animateCopySuccess,
        animateToastCheck: animateToastCheck,
        animateCounter: animateCounter,
        swapGalleryImage: swapGalleryImage
    };

    document.addEventListener('DOMContentLoaded', function () {
        initActiveNavHighlight();
        initExperienceTimeline();
        initBackToTopRing();
        syncFilterIndicators(true);

        if (reducedMotion) {
            var skel = document.getElementById('skeleton-loader');
            if (skel) skel.classList.add('is-hidden');
            return;
        }

        initSkeletonAndReveal(function () {
            initLenis();
            initHeroEntrance();
            initScrollProgress();
            initScrollReveals();
            initDisclosures();
            initCertCountUp();
            initCardSpotlight();
            initSkillChipReveals();
            initCertDistBarAnim();
            syncFilterIndicators(true);
        });
    });
})();
