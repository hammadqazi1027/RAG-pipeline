"""
app.py — Landing page + session router for the RAG Pipeline.

This is the main entry point. It:
  1. Initialises databases (SQLite for users + docs)
  2. Routes authenticated users to their dashboards
  3. Shows a landing page with login CTAs for unauthenticated visitors

Run with:
  streamlit run app.py
"""

# ── Suppress warnings BEFORE heavy imports ────────────────────────────────────
import os
import warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", message=".*position_ids.*")
# ─────────────────────────────────────────────────────────────────────────────

import logging
import streamlit as st

# ── Page config — MUST be first Streamlit call ────────────────────────────────
# Sidebar should be expanded when authenticated (dashboards), collapsed on landing
_sidebar_state = "expanded" if st.session_state.get("authenticated") else "collapsed"
st.set_page_config(
    page_title="RAG Pipeline",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state=_sidebar_state,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ── Init databases on first load ──────────────────────────────────────────────
from auth import init_auth_db, seed_default_admin
from db import init_docs_db

init_auth_db()
seed_default_admin()
init_docs_db()


# ── Global CSS ────────────────────────────────────────────────────────────────
def inject_global_css():
    st.markdown("""
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Root tokens ── */
    :root {
        --bg-primary:    #0a0b10;
        --bg-secondary:  #11131a;
        --bg-card:       rgba(255,255,255,0.03);
        --bg-card-hover: rgba(255,255,255,0.06);
        --accent:        #6c63ff;
        --accent-light:  #8b84ff;
        --accent-2:      #48cfad;
        --accent-3:      #ff6b9d;
        --danger:        #ff6b6b;
        --warn:          #ffd93d;
        --success:       #48cfad;
        --text-primary:  #e8eaf0;
        --text-muted:    #5a6178;
        --border:        rgba(255,255,255,0.06);
        --radius:        14px;
        --glass-bg:      rgba(255,255,255,0.03);
        --glass-border:  rgba(255,255,255,0.08);
    }

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary);
    }
    .stApp {
        background: var(--bg-primary);
    }

    /* Hide footer only — keep header for sidebar toggle */
    footer { visibility: hidden; }

    /* ── Sidebar toggle — ALWAYS visible & prominent ── */
    [data-testid="stSidebar"][aria-expanded="false"] ~ div button[kind="header"] ,
    button[data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
        z-index: 999999 !important;
    }
    [data-testid="collapsedControl"] {
        position: fixed !important;
        top: 0.6rem !important;
        left: 0.6rem !important;
        background: rgba(108,99,255,0.15) !important;
        border: 1px solid rgba(108,99,255,0.3) !important;
        border-radius: 10px !important;
        padding: 6px 10px !important;
        backdrop-filter: blur(12px) !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="collapsedControl"]:hover {
        background: rgba(108,99,255,0.3) !important;
        border-color: rgba(108,99,255,0.5) !important;
        transform: scale(1.05);
    }
    [data-testid="collapsedControl"] svg {
        fill: #8b84ff !important;
        width: 20px !important;
        height: 20px !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: var(--accent);
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 1px dashed var(--glass-border) !important;
        border-radius: var(--radius) !important;
        transition: border-color 0.25s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent) !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent), #8b5cf6) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        padding: 0.55rem 1.5rem !important;
        transition: all 0.25s cubic-bezier(0.4,0,0.2,1) !important;
        letter-spacing: 0.01em;
    }
    .stButton > button:hover {
        opacity: 0.9;
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(108,99,255,0.3);
    }
    .stButton > button:active { transform: translateY(0); }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        margin-bottom: 0.75rem;
        padding: 0.75rem 1rem !important;
        transition: background 0.2s ease;
    }
    [data-testid="stChatMessage"]:hover { background: var(--bg-card-hover) !important; }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        background: var(--bg-secondary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(108,99,255,0.2) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-card);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        font-weight: 500;
        font-family: 'Inter', sans-serif;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, var(--accent), #8b5cf6) !important;
        color: white !important;
    }

    /* ── Text input ── */
    .stTextInput input {
        background: var(--bg-card) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextInput input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(108,99,255,0.2) !important;
    }

    /* ── Selectbox ── */
    .stSelectbox [data-baseweb="select"] {
        background: var(--bg-card) !important;
        border-radius: 10px !important;
    }

    /* ── Status cards ── */
    .status-card {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        backdrop-filter: blur(10px);
    }
    .status-card.ok   { border-left: 3px solid var(--success); }
    .status-card.warn { border-left: 3px solid var(--warn); }
    .status-card.err  { border-left: 3px solid var(--danger); }
    .status-label { font-size: 0.68rem; text-transform: uppercase; color: var(--text-muted); letter-spacing: 0.08em; }
    .status-value { font-size: 1rem; font-weight: 600; color: var(--text-primary); }

    /* ── Source badge ── */
    .source-badge {
        display: inline-block;
        background: rgba(108,99,255,0.12);
        border: 1px solid rgba(108,99,255,0.25);
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.72rem;
        color: var(--accent-light);
        margin: 2px;
        font-family: 'Inter', monospace;
    }

    /* ── Expander ── */
    [data-testid="stExpander"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        border: 1px solid var(--border);
    }

    /* ── Popover ── */
    [data-testid="stPopover"] > div {
        background: var(--bg-secondary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
    }

    /* ── Divider ── */
    hr { border-color: var(--border) !important; margin: 1rem 0 !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.25); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(108,99,255,0.4); }

    /* ── Top header bar ── */
    .top-header-bar {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 14px;
        padding: 0.6rem 1.25rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        backdrop-filter: blur(10px);
    }
    </style>
    """, unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def init_session_state():
    defaults = {
        "authenticated": False,
        "username": "",
        "role": "",
        "user_id": None,
        "login_role_tab": "user",     # Pre-selected tab on login page
        "page": "landing",            # Current page: landing | login | admin | user
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Logout helper ─────────────────────────────────────────────────────────────
def logout():
    for key in ["authenticated", "username", "role", "user_id"]:
        st.session_state[key] = "" if isinstance(st.session_state.get(key), str) else None
    st.session_state["authenticated"] = False
    st.session_state["page"] = "landing"
    # Clear any dashboard-specific state
    for key in list(st.session_state.keys()):
        if key.startswith("admin_") or key.startswith("user_") or key.startswith("vs"):
            del st.session_state[key]
    st.rerun()


# ── Landing page ──────────────────────────────────────────────────────────────
def render_landing():
    # ── Hero Section ──
    st.markdown("""
    <div style="text-align:center; padding: 3rem 1rem 1rem;">
        <div style="font-size:4rem; margin-bottom:0.5rem;">🧠</div>
        <h1 style="
            font-size: 3.2rem;
            font-weight: 800;
            background: linear-gradient(135deg, #fff 20%, #6c63ff 50%, #48cfad 80%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.3rem;
            line-height: 1.2;
        ">Document Intelligence</h1>
        <p style="
            color: #5a6178;
            font-size: 1.15rem;
            max-width: 600px;
            margin: 0 auto 2.5rem;
            line-height: 1.6;
        ">
            Upload documents. Ask questions. Get AI-powered answers<br>
            grounded entirely in your uploaded content.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature Cards ──
    cols = st.columns(3, gap="large")

    features = [
        ("📂", "Upload & Manage", "Admins upload PDFs, DOCX, and TXT files with custom names. Documents are automatically chunked and embedded.", "#6c63ff"),
        ("🔍", "Smart Search", "Users browse and search documents by name, then select one to query. Semantic search finds the most relevant passages.", "#48cfad"),
        ("💬", "AI Answers", "Ask natural-language questions and get precise, sourced answers generated strictly from the selected document.", "#ff6b9d"),
    ]

    for col, (icon, title, desc, color) in zip(cols, features):
        with col:
            st.markdown(f"""
            <div style="
                background: rgba(255,255,255,0.025);
                border: 1px solid rgba(255,255,255,0.06);
                border-radius: 16px;
                padding: 2rem 1.5rem;
                text-align: center;
                transition: all 0.3s cubic-bezier(0.4,0,0.2,1);
                min-height: 260px;
            " onmouseover="this.style.borderColor='{color}'; this.style.transform='translateY(-4px)'; this.style.boxShadow='0 12px 40px rgba(0,0,0,0.3)'"
               onmouseout="this.style.borderColor='rgba(255,255,255,0.06)'; this.style.transform='translateY(0)'; this.style.boxShadow='none'">
                <div style="font-size:2.5rem; margin-bottom:1rem;">{icon}</div>
                <h3 style="
                    font-size:1.15rem;
                    font-weight:700;
                    color:#e8eaf0;
                    margin-bottom:0.75rem;
                ">{title}</h3>
                <p style="
                    color:#5a6178;
                    font-size:0.88rem;
                    line-height:1.6;
                ">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

    # ── Login CTAs ──
    col_spacer1, col_admin, col_gap, col_user, col_spacer2 = st.columns([1.5, 1, 0.3, 1, 1.5])

    with col_admin:
        st.markdown("""
        <div style="text-align:center; margin-bottom:0.5rem;">
            <span style="font-size:0.75rem; color:#5a6178; text-transform:uppercase; letter-spacing:0.1em;">
                Manage Documents
            </span>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🔐  Admin Login", key="landing_admin_btn", use_container_width=True):
            st.session_state.login_role_tab = "admin"
            st.session_state.page = "login"
            st.rerun()

    with col_user:
        st.markdown("""
        <div style="text-align:center; margin-bottom:0.5rem;">
            <span style="font-size:0.75rem; color:#5a6178; text-transform:uppercase; letter-spacing:0.1em;">
                Ask Questions
            </span>
        </div>
        """, unsafe_allow_html=True)
        if st.button("👤  User Login", key="landing_user_btn", use_container_width=True):
            st.session_state.login_role_tab = "user"
            st.session_state.page = "login"
            st.rerun()

    # ── Tech stack footer ──
    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center; padding: 1.5rem 0; border-top: 1px solid rgba(255,255,255,0.04);">
        <span style="font-size:0.7rem; color:#3a3f52; letter-spacing:0.08em; text-transform:uppercase;">
            Powered by
        </span>
        <div style="margin-top:0.5rem; display:flex; justify-content:center; gap:1.5rem; flex-wrap:wrap;">
            <span style="color:#5a6178; font-size:0.8rem; font-weight:500;">⚡ Zilliz Cloud</span>
            <span style="color:#5a6178; font-size:0.8rem; font-weight:500;">🤖 Groq LLM</span>
            <span style="color:#5a6178; font-size:0.8rem; font-weight:500;">🔮 Sentence Transformers</span>
            <span style="color:#5a6178; font-size:0.8rem; font-weight:500;">🎈 Streamlit</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Router ────────────────────────────────────────────────────────────────────
def main():
    init_session_state()
    inject_global_css()

    # ── If authenticated, route to correct dashboard ──
    if st.session_state.authenticated:
        if st.session_state.role == "admin":
            from pages.admin_dashboard import render_admin_dashboard
            render_admin_dashboard()
        else:
            from pages.user_dashboard import render_user_dashboard
            render_user_dashboard()
        return

    # ── Unauthenticated routing ──
    page = st.session_state.get("page", "landing")
    if page == "login":
        from pages.login import render_login_page
        render_login_page()
    else:
        render_landing()


if __name__ == "__main__":
    main()
