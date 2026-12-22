/* Minimal client-side UX helpers for Citizen Rights Guide (no external deps). */
(() => {
    const THEME_KEY = "crg-theme";

    const getPreferredTheme = () => {
        try {
            const saved = localStorage.getItem(THEME_KEY);
            if (saved === "light" || saved === "dark") return saved;
        } catch (_) {}
        return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches
            ? "light"
            : "dark";
    };

    const applyTheme = (theme) => {
        const isDark = theme === "dark";
        const root = document.documentElement;
        root.classList.toggle("dark", isDark);
        root.classList.toggle("light", !isDark);
        root.setAttribute("data-theme", theme);
        root.style.colorScheme = theme;
        if (document.body) {
            document.body.classList.toggle("dark", isDark);
            document.body.classList.toggle("light", !isDark);
            document.body.style.colorScheme = theme;
        }
        try {
            localStorage.setItem(THEME_KEY, theme);
        } catch (_) {}
    };

    window.crgToggleTheme = () => {
        const isDark = document.documentElement.classList.contains("dark");
        applyTheme(isDark ? "light" : "dark");
    };

    // Apply immediately to avoid flash of wrong theme.
    applyTheme(getPreferredTheme());
    document.addEventListener("DOMContentLoaded", () => applyTheme(getPreferredTheme()));

    // Keep Gradio from overriding our theme class.
    const themeObserver = new MutationObserver(() => {
        const saved = getPreferredTheme();
        const shouldBeDark = saved === "dark";
        if (document.documentElement.classList.contains("dark") !== shouldBeDark) {
            applyTheme(saved);
        }
    });
    themeObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["class"],
    });

    // Composer: delegated auto-grow, send-button disable sync, Enter-to-submit
    // (Shift+Enter newline, IME-safe for Hindi input). Uses capture-phase delegation
    // so it always works regardless of when Gradio mounts/re-renders the textarea.
    const getComposerElements = () => ({
        textarea: document.querySelector(".crg-composer-input textarea"),
        sendBtn: document.querySelector("button.crg-send-btn, .crg-send-btn button"),
    });

    const autoResizeTextarea = (textarea) => {
        if (!textarea) return;
        textarea.style.height = "auto";
        const next = Math.min(Math.max(textarea.scrollHeight, 82), 200);
        textarea.style.height = `${next}px`;
    };

    const syncComposer = () => {
        const { textarea, sendBtn } = getComposerElements();
        if (!textarea) return;
        autoResizeTextarea(textarea);
        if (sendBtn) {
            const busy = sendBtn.dataset.crgBusy === "1";
            sendBtn.disabled = busy || textarea.value.trim().length === 0;
        }
    };

    document.addEventListener("input", (evt) => {
        const target = evt.target;
        if (!(target instanceof HTMLTextAreaElement)) return;
        if (!target.closest(".crg-composer-input")) return;
        autoResizeTextarea(target);
        const { sendBtn } = getComposerElements();
        if (sendBtn) {
            const busy = sendBtn.dataset.crgBusy === "1";
            sendBtn.disabled = busy || target.value.trim().length === 0;
        }
    });

    document.addEventListener(
        "keydown",
        (evt) => {
            const target = evt.target;
            if (!(target instanceof HTMLTextAreaElement)) return;
            if (!target.closest(".crg-composer-input")) return;
            if (evt.key !== "Enter") return;

            // Never intercept IME composition (e.g. Hindi transliteration/typing).
            if (evt.isComposing || evt.keyCode === 229) return;
            // Shift+Enter always inserts a newline.
            if (evt.shiftKey) return;

            // Plain Enter submits instead of inserting a newline.
            evt.preventDefault();
            evt.stopPropagation();

            const text = target.value.trim();
            if (!text) return;

            const { sendBtn } = getComposerElements();
            if (!sendBtn || sendBtn.disabled || sendBtn.dataset.crgBusy === "1") return;
            sendBtn.click();
        },
        true
    );

    // Smart auto-scroll: follow stream only when user is already near bottom.
    let lastScrollHeight = 0;
    const smartScroll = () => {
        const scroller =
            document.querySelector(".crg-chatbot .bubble-wrap") ||
            document.querySelector(".crg-chatbot");
        if (!scroller) return;
        const distanceFromBottom =
            scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
        if (scroller.scrollHeight > lastScrollHeight && distanceFromBottom < 140) {
            scroller.scrollTop = scroller.scrollHeight;
        }
        lastScrollHeight = scroller.scrollHeight;
    };

    // Sidebar smooth CSS toggle (keeps sidebar mounted so slide transitions work smoothly).
    const setSidebarCollapsed = (collapsed) => {
        const shell = document.getElementById("crg-app-shell");
        if (!shell) return;
        shell.classList.toggle("crg-sidebar-collapsed", collapsed);
        const toggleBtn = document.getElementById("crg-sidebar-toggle");
        if (toggleBtn) {
            toggleBtn.setAttribute("aria-expanded", String(!collapsed));
            toggleBtn.setAttribute("aria-label", collapsed ? "Open sidebar" : "Close sidebar");
        }
    };

    window.crgToggleSidebar = () => {
        const shell = document.getElementById("crg-app-shell");
        if (!shell) return;
        setSidebarCollapsed(!shell.classList.contains("crg-sidebar-collapsed"));
    };

    document.addEventListener("click", (evt) => {
        const target = evt.target;
        if (!(target instanceof Element)) return;
        if (target.closest("#crg-sidebar-toggle")) {
            evt.preventDefault();
            window.crgToggleSidebar();
        } else if (target.closest("button.crg-sidebar-close-btn")) {
            evt.preventDefault();
            setSidebarCollapsed(true);
        }
    });

    const domObserver = new MutationObserver(() => {
        syncComposer();
        smartScroll();
    });
    const initObservers = () => {
        syncComposer();
        // Sync initial accessibility attribute on the sidebar toggle button.
        setSidebarCollapsed(false);
        if (document.body) {
            domObserver.observe(document.body, { childList: true, subtree: true });
        }
    };
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initObservers);
    } else {
        initObservers();
    }
})();
