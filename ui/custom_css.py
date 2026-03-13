"""
ui/custom_css.py — Glassmorphism Streamlit CSS Enhancement
===========================================================
Mission 4: Deep-navy/slate gradient background, semi-transparent glassmorphic
chat bubbles (backdrop-filter: blur), custom blue scrollbars, and padded LaTeX
blocks.

Usage
-----
    from ui.custom_css import inject_glassmorphism_css
    inject_glassmorphism_css()          # call once, right after st.set_page_config

Or inject the raw string directly:
    import streamlit as st
    from ui.custom_css import GLASSMORPHIC_CSS
    st.markdown(GLASSMORPHIC_CSS, unsafe_allow_html=True)
"""

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
#  FULL CSS STRING
# ─────────────────────────────────────────────────────────────────────────────

GLASSMORPHIC_CSS: str = """
<style>
/* ═══════════════════════════════════════════════════════════════════════════
   TYPOGRAPHY — Google Fonts
═══════════════════════════════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ═══════════════════════════════════════════════════════════════════════════
   GLOBAL RESET / BODY
═══════════════════════════════════════════════════════════════════════════ */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    box-sizing: border-box;
}

/* ─── Deep-Navy / Slate Gradient Background ─────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #0c1225 40%, #020617 100%) !important;
    min-height: 100vh;
}

/* Subtle animated star-field overlay */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(1px 1px at 15% 25%, rgba(148,163,184,0.18) 0%, transparent 100%),
        radial-gradient(1px 1px at 70% 60%, rgba(99,102,241,0.12) 0%, transparent 100%),
        radial-gradient(1px 1px at 40% 80%, rgba(56,189,248,0.10) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

/* Main content sits above overlay */
.stApp > * { position: relative; z-index: 1; }

/* Sidebar glass pane */
[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.72) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
}

/* ═══════════════════════════════════════════════════════════════════════════
   CUSTOM SCROLLBAR — blue accent
═══════════════════════════════════════════════════════════════════════════ */
::-webkit-scrollbar              { width: 6px; height: 6px; }
::-webkit-scrollbar-track        { background: rgba(15,23,42,0.6); border-radius: 999px; }
::-webkit-scrollbar-thumb        { background: linear-gradient(180deg, #3b82f6, #6366f1);
                                   border-radius: 999px; }
::-webkit-scrollbar-thumb:hover  { background: linear-gradient(180deg, #60a5fa, #818cf8); }

/* ═══════════════════════════════════════════════════════════════════════════
   APP HEADER / TITLE
═══════════════════════════════════════════════════════════════════════════ */
.app-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.3px;
}
.app-sub {
    font-size: 0.76rem;
    color: #64748b;
    margin-bottom: 0.8rem;
    letter-spacing: 0.4px;
}

/* ═══════════════════════════════════════════════════════════════════════════
   CHAT BUBBLES — Glassmorphic
═══════════════════════════════════════════════════════════════════════════ */

/* User message (right-aligned) */
.user-row {
    display: flex;
    justify-content: flex-end;
    margin: 1rem 0 0.3rem;
}
.user-msg {
    background: rgba(59, 130, 246, 0.22);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(99, 162, 255, 0.35);
    border-radius: 18px 18px 4px 18px;
    padding: 0.65rem 1.1rem;
    max-width: 76%;
    font-size: 0.88rem;
    color: #e0f2fe;
    font-weight: 500;
    box-shadow: 0 4px 24px rgba(59,130,246,0.18),
                inset 0 1px 0 rgba(255,255,255,0.08);
    transition: box-shadow 0.2s ease;
}
.user-msg:hover {
    box-shadow: 0 6px 32px rgba(59,130,246,0.28),
                inset 0 1px 0 rgba(255,255,255,0.12);
}

/* Assistant answer card */
.answer-text {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-left: 3px solid #3b82f6;
    border-radius: 0 14px 14px 0;
    padding: 1.1rem 1.4rem;
    color: #e2e8f0;
    line-height: 1.85;
    font-size: 0.90rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.28),
                inset 0 1px 0 rgba(255,255,255,0.04);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.answer-text:hover {
    border-left-color: #60a5fa;
    box-shadow: 0 6px 32px rgba(0,0,0,0.36),
                inset 0 1px 0 rgba(255,255,255,0.06);
}

/* ═══════════════════════════════════════════════════════════════════════════
   EQUATION CARDS — glass variant
═══════════════════════════════════════════════════════════════════════════ */
.eq-card {
    background: rgba(15, 30, 60, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1.5px solid rgba(99, 162, 255, 0.30);
    border-radius: 14px;
    padding: 1.3rem 1.6rem 1.5rem;
    margin: 0.9rem 0;
    box-shadow: 0 4px 20px rgba(59,130,246,0.12),
                inset 0 1px 0 rgba(255,255,255,0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.eq-card:hover {
    transform: translateY(-3px);
    border-color: rgba(99,162,255,0.55);
    box-shadow: 0 8px 32px rgba(59,130,246,0.22),
                inset 0 1px 0 rgba(255,255,255,0.08);
}
.eq-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid rgba(148,163,184,0.14);
}
.eq-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: #60a5fa;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
}
.eq-page {
    font-size: 0.68rem;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
    margin-left: auto;
    background: rgba(99,102,241,0.14);
    padding: 0.1rem 0.45rem;
    border-radius: 4px;
}
.eq-display {
    background: rgba(2, 6, 23, 0.50);
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    min-height: 52px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow-x: auto;
}

/* ═══════════════════════════════════════════════════════════════════════════
   LATEX / MATH BLOCKS — extra padding to prevent clipping
═══════════════════════════════════════════════════════════════════════════ */
.math-block, .stMarkdown .katex-display, .stMarkdown .katex {
    padding: 1.4rem 1.2rem !important;
    overflow-x: auto !important;
    overflow-y: visible !important;
    border-radius: 10px;
    background: rgba(2, 6, 23, 0.55);
    margin: 0.6rem 0 !important;
    line-height: 2.0 !important;
}

/* Fix Streamlit st.latex wrapping */
[data-testid="stMarkdownContainer"] .katex-html {
    padding: 0.8rem 0.6rem;
    overflow-x: auto;
    display: block;
}

/* ═══════════════════════════════════════════════════════════════════════════
   TABLE STYLING
═══════════════════════════════════════════════════════════════════════════ */
.tbl-cap {
    font-size: 0.78rem;
    color: #94a3b8;
    font-style: italic;
    margin-bottom: 0.35rem;
}

/* Streamlit dataframe within glass context */
[data-testid="stDataFrame"] > div {
    background: rgba(15,23,42,0.65) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(148,163,184,0.15) !important;
}

/* ═══════════════════════════════════════════════════════════════════════════
   STATUS CHIPS / BADGES
═══════════════════════════════════════════════════════════════════════════ */
.chip {
    display: inline-block;
    background: rgba(59,130,246,0.18);
    border: 1px solid rgba(99,162,255,0.30);
    color: #93c5fd;
    border-radius: 5px;
    padding: 0.12rem 0.55rem;
    font-size: 0.72rem;
    margin: 0.1rem;
    font-family: 'JetBrains Mono', monospace;
    transition: background 0.15s ease;
}
.chip:hover { background: rgba(59,130,246,0.30); }

.badge {
    background: rgba(15,23,42,0.80);
    color: #e2e8f0;
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 5px;
    padding: 0.24rem 0.6rem;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
}
.badge span { color: #38bdf8; font-weight: 700; }
.badges { display: flex; gap: 0.4rem; flex-wrap: wrap; margin: 0.35rem 0; }

/* ═══════════════════════════════════════════════════════════════════════════
   VALIDATION BANNERS
═══════════════════════════════════════════════════════════════════════════ */
.v-pass {
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(52,211,153,0.35);
    border-radius: 6px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #6ee7b7;
    margin-bottom: 0.45rem;
}
.v-warn {
    background: rgba(245,158,11,0.12);
    border: 1px solid rgba(251,191,36,0.35);
    border-radius: 6px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #fcd34d;
    margin-bottom: 0.45rem;
}
.v-verify {
    background: rgba(239,68,68,0.10);
    border: 1px solid rgba(252,165,165,0.30);
    border-radius: 6px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #fca5a5;
    margin-bottom: 0.45rem;
}

/* ═══════════════════════════════════════════════════════════════════════════
   MICRO SECTION LABELS
═══════════════════════════════════════════════════════════════════════════ */
.micro {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.6px;
    margin: 0.85rem 0 0.3rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.micro-eq  { color: #60a5fa; }
.micro-tbl { color: #34d399; }
.micro-fig { color: #fbbf24; }
.micro-src { color: #a78bfa; }

/* ═══════════════════════════════════════════════════════════════════════════
   INTENT HEADER (EXPLANATION / ANALYSIS mode)
═══════════════════════════════════════════════════════════════════════════ */
.intent-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: linear-gradient(90deg, rgba(99,102,241,0.25), rgba(139,92,246,0.20));
    border: 1px solid rgba(139,92,246,0.40);
    border-radius: 20px;
    padding: 0.22rem 0.75rem;
    font-size: 0.70rem;
    color: #c4b5fd;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* ═══════════════════════════════════════════════════════════════════════════
   QUERY DECOMPOSITION
═══════════════════════════════════════════════════════════════════════════ */
.query-decomp {
    background: rgba(14,165,233,0.10);
    border-left: 3px solid #0ea5e9;
    border-radius: 0 6px 6px 0;
    padding: 0.65rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.81rem;
    color: #7dd3fc;
}
.sub-query {
    background: rgba(15,23,42,0.60);
    border-radius: 5px;
    padding: 0.42rem 0.85rem;
    margin: 0.3rem 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #94a3b8;
    border-left: 2px solid rgba(99,162,255,0.30);
}

/* ═══════════════════════════════════════════════════════════════════════════
   BOTTOM INPUT BAR
═══════════════════════════════════════════════════════════════════════════ */
.bottom-wrap {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background: rgba(9, 14, 30, 0.90);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-top: 1px solid rgba(148,163,184,0.12);
    padding: 0.7rem 1.6rem 0.9rem;
    z-index: 9999;
    box-shadow: 0 -6px 32px rgba(0,0,0,0.40);
}

/* Streamlit text input inside bottom bar */
.bottom-wrap input[type="text"],
.bottom-wrap .stTextInput input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(148,163,184,0.20) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    padding: 0.6rem 1rem !important;
    font-size: 0.90rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.bottom-wrap input[type="text"]:focus,
.bottom-wrap .stTextInput input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.20) !important;
    outline: none !important;
}

/* ═══════════════════════════════════════════════════════════════════════════
   STREAMLIT COMPONENT OVERRIDES
═══════════════════════════════════════════════════════════════════════════ */

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #4f46e5) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(59,130,246,0.35) !important;
}

/* Divider */
hr, .turn-sep {
    border: none !important;
    border-top: 1px solid rgba(148,163,184,0.10) !important;
    margin: 1.2rem 0 !important;
}

/* Info / Warning banners */
.no-equations {
    background: rgba(217,119,6,0.15);
    border: 1px solid rgba(251,191,36,0.30);
    border-radius: 7px;
    padding: 0.75rem 1rem;
    color: #fcd34d;
    font-size: 0.84rem;
    text-align: center;
    margin: 0.5rem 0;
}

/* Main area bottom padding so content isn't hidden under the fixed bar */
section.main > div { padding-bottom: 92px; }

/* Markdown body text */
[data-testid="stMarkdownContainer"] p {
    color: #cbd5e1;
    line-height: 1.80;
}
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #e2e8f0;
    border-bottom: 1px solid rgba(148,163,184,0.12);
    padding-bottom: 0.3rem;
    margin-top: 1.2rem;
}
[data-testid="stMarkdownContainer"] code {
    background: rgba(99,102,241,0.18);
    color: #c4b5fd;
    border-radius: 4px;
    padding: 0.1rem 0.35rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85em;
}

/* Scroll anchor */
#chat-bottom { height: 1px; }
</style>

<script>
function scrollToBottom() {
    var el = document.getElementById('chat-bottom');
    if (el) el.scrollIntoView({ behavior: 'smooth' });
}
window.addEventListener('load', scrollToBottom);
</script>
"""


def inject_glassmorphism_css() -> None:
    """
    Inject the full glassmorphism CSS into the current Streamlit page.

    Call this once, right after ``st.set_page_config()``.
    """
    st.markdown(GLASSMORPHIC_CSS, unsafe_allow_html=True)
