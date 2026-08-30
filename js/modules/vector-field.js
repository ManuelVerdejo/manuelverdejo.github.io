/**
 * vector-field.js
 * Interactive Mathematical Vector Field (\nabla f) & Particle Flow Canvas
 * Includes visibility lifecycle optimization (pauses RAF when tab is hidden).
 */

export function initVectorField() {
    const canvas = document.getElementById('vector-field-bg');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    let width, height;
    let animationFrameId;
    let isPaused = false;

    let mouse = { x: -1000, y: -1000, targetX: -1000, targetY: -1000, active: false };
    const spacing = 42; // Grid vector step
    let cols, rows;
    let particles = [];
    const particleCount = 40;

    function resize() {
        width = canvas.width = window.innerWidth;
        height = canvas.height = window.innerHeight;
        cols = Math.ceil(width / spacing) + 1;
        rows = Math.ceil(height / spacing) + 1;

        particles = [];
        for (let i = 0; i < particleCount; i++) {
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

    window.addEventListener('resize', resize);
    resize();

    window.addEventListener('mousemove', (e) => {
        mouse.targetX = e.clientX;
        mouse.targetY = e.clientY;
        mouse.active = true;
    });

    window.addEventListener('mouseleave', () => {
        mouse.active = false;
        mouse.targetX = -1000;
        mouse.targetY = -1000;
    });

    let time = 0;

    function draw() {
        if (isPaused) return;

        time += 0.007;

        // Smooth mouse lerp
        mouse.x += (mouse.targetX - mouse.x) * 0.08;
        mouse.y += (mouse.targetY - mouse.y) * 0.08;

        ctx.clearRect(0, 0, width, height);

        const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
        const baseColor = isDark ? 'rgba(234, 88, 12, ' : 'rgba(194, 65, 12, ';
        const activeColor = isDark ? 'rgba(251, 146, 60, ' : 'rgba(154, 52, 18, ';

        // 1. Draw mathematical grid vectors
        for (let i = 0; i < cols; i++) {
            for (let j = 0; j < rows; j++) {
                const x = i * spacing;
                const y = j * spacing;

                let angle = Math.sin(x * 0.0032 + time * 0.35) * Math.cos(y * 0.0032 + time * 0.25) * Math.PI * 1.5;

                let dx = mouse.x - x;
                let dy = mouse.y - y;
                let dist = Math.sqrt(dx * dx + dy * dy);
                let influenceRadius = 240;

                let alpha = isDark ? 0.085 : 0.065;
                let strokeColor = `${baseColor}${alpha})`;
                let lineLength = 11;

                if (dist < influenceRadius && mouse.active) {
                    let factor = 1 - dist / influenceRadius;
                    let mouseAngle = Math.atan2(dy, dx) + Math.PI / 2;
                    angle = angle * (1 - factor) + mouseAngle * factor;
                    alpha = (isDark ? 0.09 : 0.07) + factor * (isDark ? 0.42 : 0.35);
                    strokeColor = `${activeColor}${alpha.toFixed(3)})`;
                    lineLength = 11 + factor * 7;
                }

                const vx = Math.cos(angle) * lineLength;
                const vy = Math.sin(angle) * lineLength;

                ctx.strokeStyle = strokeColor;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(x - vx * 0.5, y - vy * 0.5);
                ctx.lineTo(x + vx * 0.5, y + vy * 0.5);
                ctx.stroke();
            }
        }

        // 2. Draw streamline particles
        for (let i = 0; i < particles.length; i++) {
            let p = particles[i];
            p.life++;

            if (p.life > p.maxLife || p.x < 0 || p.x > width || p.y < 0 || p.y > height) {
                p.x = Math.random() * width;
                p.y = Math.random() * height;
                p.life = 0;
                p.maxLife = 80 + Math.random() * 100;
            }

            let angle = Math.sin(p.x * 0.0032 + time * 0.35) * Math.cos(p.y * 0.0032 + time * 0.25) * Math.PI * 1.5;
            let dx = mouse.x - p.x;
            let dy = mouse.y - p.y;
            let dist = Math.sqrt(dx * dx + dy * dy);

            if (dist < 200 && mouse.active) {
                let factor = 1 - dist / 200;
                let mouseAngle = Math.atan2(dy, dx) + Math.PI / 2;
                angle = angle * (1 - factor) + mouseAngle * factor;
            }

            p.vx = Math.cos(angle) * p.speed;
            p.vy = Math.sin(angle) * p.speed;
            p.x += p.vx;
            p.y += p.vy;

            const progress = p.life / p.maxLife;
            const pAlpha = Math.sin(progress * Math.PI) * (isDark ? 0.35 : 0.28);

            ctx.fillStyle = `${activeColor}${pAlpha.toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
            ctx.fill();
        }

        animationFrameId = requestAnimationFrame(draw);
    }

    // Visibility lifecycle listener
    document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
            isPaused = true;
            if (animationFrameId) cancelAnimationFrame(animationFrameId);
        } else {
            isPaused = false;
            animationFrameId = requestAnimationFrame(draw);
        }
    });

    animationFrameId = requestAnimationFrame(draw);
}
