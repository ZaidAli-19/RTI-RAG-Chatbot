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

    // Composer: auto-grow, instant send-button disable sync, Enter-to-submit (Shift+Enter newline).
    const syncComposer = () => {
        const textarea = document.querySelector(".crg-composer-input textarea");
        const sendBtn = document.querySelector("button.crg-send-btn, .crg-send-btn button");
        if (!textarea) return;

        if (!textarea.dataset.crgBound) {
            textarea.dataset.crgBound = "1";

            const autoResize = () => {
                textarea.style.height = "auto";
                const next = Math.min(Math.max(textarea.scrollHeight, 82), 200);
                textarea.style.height = `${next}px`;
            };

            const syncDisabled = () => {
                if (!sendBtn) return;
                const busy = sendBtn.dataset.crgBusy === "1";
                sendBtn.disabled = busy || textarea.value.trim().length === 0;
            };

            textarea.addEventListener("input", () => {
                autoResize();
                syncDisabled();
            });

            textarea.addEventListener("keydown", (evt) => {
                if (evt.key === "Enter" && !evt.shiftKey && !evt.isComposing) {
                    const text = textarea.value.trim();
                    evt.preventDefault();
                    if (!text) return;
                    const activeSend = document.querySelector(
                        "button.crg-send-btn, .crg-send-btn button"
                    );
                    if (activeSend && !activeSend.disabled) {
                        activeSend.click();
                    }
                }
            });

            autoResize();
            syncDisabled();
        } else if (sendBtn) {
            const busy = sendBtn.dataset.crgBusy === "1";
            if (!busy && textarea.value.trim().length === 0) {
                sendBtn.disabled = true;
            }
        }
    };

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

    const domObserver = new MutationObserver(() => {
        syncComposer();
        smartScroll();
    });
    document.addEventListener("DOMContentLoaded", () => {
        syncComposer();
        domObserver.observe(document.body, { childList: true, subtree: true });
    });
})();
