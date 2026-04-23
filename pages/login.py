"""
pages/login.py — Role-based login and user registration UI.

Features:
  - Admin / User tab toggle (pre-selectable from landing page CTAs)
  - Login form with error handling
  - Self-registration (User role only; Admins created by existing admins)
  - Back to landing navigation
"""

import streamlit as st
from auth import authenticate, register_user


def render_login_page():
    """Render the login / register page."""

    # ── Back button ──
    col_back, _ = st.columns([1, 5])
    with col_back:
        if st.button("← Back", key="login_back_btn"):
            st.session_state.page = "landing"
            st.rerun()

    # ── Header ──
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 2rem;">
        <div style="font-size:3rem; margin-bottom:0.5rem;">🔐</div>
        <h1 style="
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #fff 30%, #6c63ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.25rem;
        ">Welcome Back</h1>
        <p style="color:#5a6178; font-size:0.95rem;">
            Sign in to access your dashboard
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Centered form container ──
    _, form_col, _ = st.columns([1, 1.5, 1])

    with form_col:
        # Role tabs
        default_tab = 0 if st.session_state.get("login_role_tab") == "admin" else 1
        tabs = st.tabs(["🔐 Admin", "👤 User"])

        for tab_idx, tab in enumerate(tabs):
            role = "admin" if tab_idx == 0 else "user"
            with tab:
                _render_login_form(role)
                if role == "user":
                    st.divider()
                    _render_register_form()


def _render_login_form(role: str):
    """Render login form for a given role."""
    role_label = role.capitalize()

    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.025);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    ">
        <p style="color:#5a6178; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">
            {role_label} Sign In
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form(f"login_form_{role}", clear_on_submit=False):
        username = st.text_input("Username", key=f"login_user_{role}", placeholder=f"Enter your {role} username")
        password = st.text_input("Password", type="password", key=f"login_pass_{role}", placeholder="Enter your password")
        submitted = st.form_submit_button(f"Sign in as {role_label}", use_container_width=True)

        if submitted:
            if not username or not password:
                st.error("Please enter both username and password.")
                return

            user = authenticate(username.strip(), password)
            if user is None:
                st.error("❌ Invalid username or password.")
                return

            if user["role"] != role:
                st.error(f"❌ This account is not an {role} account. Please use the correct tab.")
                return

            # ── Success — set session state and redirect ──
            st.session_state.authenticated = True
            st.session_state.username = user["username"]
            st.session_state.role = user["role"]
            st.session_state.user_id = user["id"]
            st.session_state.page = role
            st.success(f"✅ Welcome, {user['username']}!")
            st.rerun()


def _render_register_form():
    """Render self-registration form (User role only)."""
    with st.expander("📝 New here? Create an account", expanded=False):
        st.markdown("""
        <p style="color:#5a6178; font-size:0.82rem; margin-bottom:0.5rem;">
            Register a new <strong>User</strong> account. Admin accounts can only be created by existing admins.
        </p>
        """, unsafe_allow_html=True)

        with st.form("register_form", clear_on_submit=True):
            new_user = st.text_input("Choose a username", key="reg_user", placeholder="Username")
            new_pass = st.text_input("Choose a password", type="password", key="reg_pass", placeholder="Min 4 characters")
            new_pass2 = st.text_input("Confirm password", type="password", key="reg_pass2", placeholder="Re-enter password")
            reg_submitted = st.form_submit_button("Create Account", use_container_width=True)

            if reg_submitted:
                if not new_user or not new_pass:
                    st.error("Please fill in all fields.")
                    return
                if new_pass != new_pass2:
                    st.error("❌ Passwords do not match.")
                    return
                try:
                    register_user(new_user.strip(), new_pass, role="user")
                    st.success(f"✅ Account created! You can now sign in as '{new_user.strip()}'.")
                except ValueError as e:
                    st.error(f"❌ {e}")
