/**
 * main.js
 * Master Application Entry Point
 */

import { getProjects } from './data/projects.js';
import { initVectorField } from './modules/vector-field.js';
import { 
    initThemeToggle, 
    initLanguageToggle, 
    initNavbarScroll, 
    initBackToTop, 
    initSmoothScrolling 
} from './modules/theme-lang.js';
import { initProjectSearch } from './modules/filter-engine.js';
import { initCertificates } from './modules/cert-modal.js';
import { initContact } from './modules/contact.js';

document.addEventListener('DOMContentLoaded', () => {
    const currentLang = document.documentElement.getAttribute('data-current-lang') || 'es';
    const projects = getProjects(currentLang);

    // Initialize core systems
    initVectorField();
    initThemeToggle();
    initLanguageToggle();
    initNavbarScroll();
    initBackToTop();
    initSmoothScrolling();

    // Initialize interactive components
    initProjectSearch(projects, currentLang);
    initCertificates(currentLang);
    initContact(currentLang);
});
