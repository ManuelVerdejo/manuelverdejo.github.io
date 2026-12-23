/**
 * js/animations.js
 * Progressive-enhancement motion layer powered by Motion (motion.dev),
 * Anime.js, and Lenis smooth scrolling. Fully respects prefers-reduced-motion
 * and degrades gracefully if any CDN script is blocked or offline.
 */
(function () {
    'use strict';

    var reducedMotion = Boolean(
        window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
    var lenis = null;
    var rafId = null;

    function getMotion() {
        return (window.Motion && typeof window.Motion.animate === 'function') ? window.Motion : null;
    }

    function getAnime() {
        return typeof window.anime === 'function' ? window.anime : null;
    }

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

    function openModal(modalEl) {
        setScrollLocked(true);
        if (reducedMotion || !modalEl) return;
        var dialog = modalEl.querySelector('.modal-dialog');
        var motion = getMotion();

        if (motion) {
            motion.animate(modalEl, { opacity: [0, 1] }, { duration: 0.18, ease: 'easeOut' });
            if (dialog) {
                motion.animate(
                    dialog,
                    { opacity: [0, 1], y: [14, 0], scale: [0.975, 1] },
                    { duration: 0.24, ease: [0.22, 1, 0.36, 1] }
                );
            }
            return;
        }

        if (dialog && typeof dialog.animate === 'function') {
            dialog.animate(
                [
                    { opacity: 0, transform: 'translateY(12px) scale(0.98)' },
                    { opacity: 1, transform: 'translateY(0) scale(1)' }
                ],
                { duration: 220, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
            );
        }
    }

    function closeModal(modalEl, onDone) {
        setScrollLocked(false);
        if (reducedMotion || !modalEl || modalEl.style.display !== 'block') {
            if (typeof onDone === 'function') onDone();
            return;
        }
        if (modalEl.dataset.closing === '1') return;
        modalEl.dataset.closing = '1';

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
                motion.animate(modalEl, { opacity: [1, 0] }, { duration: 0.15, ease: 'easeIn' });
                if (dialog) {
                    motion.animate(
                        dialog,
                        { opacity: [1, 0], y: [0, 8], scale: [1, 0.985] },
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

        // Subtle hover re-trace on MV waveform marks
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

    function initActiveNavHighlight() {
        var links = document.querySelectorAll('.nav-links a[href^="#"]');
        if (!links.length) return;
        var map = {};
        var sections = [];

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
            links.forEach(function (a) { a.classList.remove('is-active'); });
            if (id && map[id] && !map[id].classList.contains('nav-cta')) {
                map[id].classList.add('is-active');
            }
        }

        if (typeof window.IntersectionObserver === 'function') {
            var observer = new window.IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) setActive(entry.target.id);
                });
            }, { rootMargin: '-38% 0px -52% 0px', threshold: 0.01 });
            sections.forEach(function (sec) { observer.observe(sec); });
        }
    }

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

        // Failsafe: never leave any element invisible after scroll/jump
        window.addEventListener('scroll', function () {
            var vh = window.innerHeight || 800;
            pending.forEach(function (el) {
                if (el.dataset.revealed === '1') return;
                if (el.getBoundingClientRect().top < vh * 1.02) revealElement(el);
            });
        }, { passive: true });
    }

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

    // Public controller API for js/app.js
    window.PORTFOLIO_ANIMATE = {
        scrollTo: scrollToTarget,
        setScrollLocked: setScrollLocked,
        staggerCards: staggerCards,
        animateCertAccordion: animateCertAccordion,
        openModal: openModal,
        closeModal: closeModal
    };

    document.addEventListener('DOMContentLoaded', function () {
        initActiveNavHighlight();
        if (reducedMotion) return;
        initLenis();
        initHeroEntrance();
        initScrollProgress();
        initScrollReveals();
        initDisclosures();
    });
})();
