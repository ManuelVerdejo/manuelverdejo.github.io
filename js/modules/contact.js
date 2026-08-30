/**
 * contact.js
 * Contact actions: One-click email copying to clipboard and toast feedback notification
 */

export function initContact(lang = 'es') {
    const emailButtons = document.querySelectorAll('[data-action="copy-email"]');
    const toast = document.getElementById('toast-notification');
    const toastMessage = document.getElementById('toast-message');
    let toastTimeout;

    const email = 'manuelverdejo2000@gmail.com';

    const messages = {
        es: '✓ Correo copiado al portapapeles: ' + email,
        en: '✓ Email copied to clipboard: ' + email
    };

    const text = messages[lang] || messages.es;

    function showToast(message) {
        if (!toast || !toastMessage) return;
        toastMessage.textContent = message;
        toast.classList.add('show');
        toast.setAttribute('aria-hidden', 'false');

        clearTimeout(toastTimeout);
        toastTimeout = setTimeout(() => {
            toast.classList.remove('show');
            toast.setAttribute('aria-hidden', 'true');
        }, 3200);
    }

    emailButtons.forEach(btn => {
        btn.addEventListener('click', async (e) => {
            e.preventDefault();
            try {
                if (navigator.clipboard && window.isSecureContext) {
                    await navigator.clipboard.writeText(email);
                } else {
                    // Fallback for non-https or older browsers
                    const textArea = document.createElement('textarea');
                    textArea.value = email;
                    textArea.style.position = 'fixed';
                    textArea.style.opacity = '0';
                    document.body.appendChild(textArea);
                    textArea.focus();
                    textArea.select();
                    document.execCommand('copy');
                    document.body.removeChild(textArea);
                }
                showToast(text);
            } catch (err) {
                // In case of permission issues, fallback to mailto
                window.location.href = `mailto:${email}`;
            }
        });
    });
}
