"""
pages/admin_dashboard.py — Admin document management dashboard.

Features:
  - Upload documents with custom display names
  - Automatic chunking + embedding + vector storage
  - View, rename, and delete existing documents
  - Database connection status
  - User management (create/delete users)
"""

import time
import logging
from typing import Optional, Dict, Any

import streamlit as st

logger = logging.getLogger(__name__)


# ── Vector Store connection (cached per session) ──────────────────────────────

def _get_vector_store():
    """Connect to Zilliz Cloud once per session (with retry for transient gRPC issues)."""
    if st.session_state.get("vs_connected"):
        return st.session_state.get("vs")

    from vector_store import VectorStore
    import time as _time

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        vs = VectorStore()
        try:
            vs.connect()
            st.session_state.vs = vs
            st.session_state.vs_connected = True
            st.session_state.vs_error = ""
            return vs
        except Exception as exc:
            if attempt < max_retries:
                _time.sleep(2)  # Brief pause before retry
                continue
            st.session_state.vs_error = str(exc)
            st.session_state.vs_connected = False
            return None


def _init_admin_state():
    """Initialize admin-specific session state."""
    defaults = {
        "vs": None,
        "vs_connected": False,
        "vs_error": "",
        "admin_tab": "documents",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Main render function ─────────────────────────────────────────────────────

def render_admin_dashboard():
    """Main entry point — called from app.py router."""
    _init_admin_state()
    vs = _get_vector_store()

    # ── Sidebar ──
    _render_sidebar(vs)

    # ── Top bar: Title + Status + Logout ──
    title_col, spacer_col, logout_col = st.columns([4, 2, 1])
    with title_col:
        st.markdown("""
        <h1 style="
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(135deg, #fff 20%, #6c63ff 60%, #48cfad 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0;
        ">📋 Admin Dashboard</h1>
        """, unsafe_allow_html=True)
    with spacer_col:
        db_icon = "🟢" if st.session_state.vs_connected else "🔴"
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:0.75rem; height:100%; padding-top:0.8rem;">
            <span style="font-size:0.78rem; color:#5a6178;">{db_icon} Zilliz</span>
            <span style="font-size:0.78rem; color:#5a6178;">
                🔐 <b style="color:#e8eaf0;">{st.session_state.username}</b>
            </span>
        </div>
        """, unsafe_allow_html=True)
    with logout_col:
        st.markdown("<div style='padding-top:0.45rem;'></div>", unsafe_allow_html=True)
        if st.button("🚪 Logout", key="header_logout_btn", use_container_width=True):
            from app import logout
            logout()

    st.markdown("""
    <p style="color:#5a6178; font-size:0.88rem; margin-top:-0.5rem; margin-bottom:1rem;">
        Upload, manage, and organize documents for your users.
    </p>
    """, unsafe_allow_html=True)

    tab_upload, tab_manage, tab_users = st.tabs([
        "📂 Upload Documents",
        "🗂️ Manage Documents",
        "👥 User Management",
    ])

    with tab_upload:
        _render_upload_tab(vs)

    with tab_manage:
        _render_manage_tab(vs)

    with tab_users:
        _render_users_tab()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar(vs):
    with st.sidebar:
        # Header
        st.markdown("""
        <div style="
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.06);
            margin-bottom: 1rem;
        ">
            <div style="font-size:1.1rem; font-weight:700; color:#e8eaf0;">🧠 RAG Pipeline</div>
            <div style="font-size:0.75rem; color:#5a6178; margin-top:2px;">Admin Panel</div>
        </div>
        """, unsafe_allow_html=True)

        # Logged-in user info
        st.markdown(f"""
        <div style="
            background: rgba(108,99,255,0.08);
            border: 1px solid rgba(108,99,255,0.15);
            border-radius: 10px;
            padding: 0.6rem 0.8rem;
            margin-bottom: 1rem;
        ">
            <div style="font-size:0.68rem; color:#5a6178; text-transform:uppercase; letter-spacing:0.08em;">Logged in as</div>
            <div style="font-size:0.95rem; font-weight:600; color:#e8eaf0;">🔐 {st.session_state.username}</div>
            <div style="font-size:0.72rem; color:#6c63ff; margin-top:2px;">Administrator</div>
        </div>
        """, unsafe_allow_html=True)

        # Database status
        st.markdown("## 🗄️ Database")
        if st.session_state.vs_connected:
            st.markdown(
                '<div class="status-card ok">'
                '<div class="status-label">Zilliz Cloud</div>'
                '<div class="status-value">✅ Connected</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-card err">'
                '<div class="status-label">Zilliz Cloud</div>'
                '<div class="status-value">❌ Disconnected</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            if st.session_state.vs_error:
                with st.expander("Error details"):
                    st.code(st.session_state.vs_error)
            if st.button("🔄 Retry Connection"):
                st.session_state.vs_connected = False
                st.session_state.vs = None
                st.rerun()

        # LLM status
        st.divider()
        st.markdown("## 🤖 LLM Status")
        import config as cfg
        if cfg.LLM_AVAILABLE:
            st.markdown(
                f'<div class="status-card ok">'
                f'<div class="status-label">Groq API</div>'
                f'<div class="status-value">✅ {cfg.LLM_MODEL}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-card warn">'
                '<div class="status-label">LLM</div>'
                '<div class="status-value">⚠️ Demo mode</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        # Logout
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            from app import logout
            logout()


# ── Upload Tab ────────────────────────────────────────────────────────────────

def _render_upload_tab(vs):
    if not st.session_state.vs_connected:
        st.warning("⚠️ Cannot upload — database is not connected.")
        return

    st.markdown("""
    <div style="
        background: rgba(108,99,255,0.05);
        border: 1px solid rgba(108,99,255,0.12);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.5rem;
    ">
        <p style="color:#8b84ff; font-size:0.85rem; margin:0;">
            💡 Upload PDF, TXT, or DOCX files. Assign a custom name to help users find them easily.
            Documents are automatically chunked, embedded, and stored in the vector database.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        label="Drop files here",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="admin_file_uploader",
    )

    if not uploaded_files:
        st.info("👆 Select one or more files to upload.")
        return

    # ── Custom name inputs for each file ──
    st.markdown("### 📝 Assign Custom Names")
    st.caption("These names will be visible to users when they browse documents.")

    custom_names = {}
    for uf in uploaded_files:
        default_name = uf.name.rsplit(".", 1)[0]  # filename without extension
        size_kb = round(len(uf.getvalue()) / 1024, 1)
        custom_names[uf.name] = st.text_input(
            f"📄 {uf.name} ({size_kb} KB)",
            value=default_name,
            key=f"custom_name_{uf.name}",
            placeholder="Enter a display name for this document",
        )

    st.divider()

    if st.button("⚡ Process & Upload to Database", use_container_width=True, key="admin_process_btn"):
        _process_and_upload(uploaded_files, custom_names, vs)


def _process_and_upload(uploaded_files, custom_names, vs):
    """Process each file: chunk → embed → store in Zilliz + SQLite."""
    import rag_engine
    from document_processor import chunk_document
    import db

    success_count = 0
    progress_bar = st.progress(0, text="Starting...")

    for idx, uf in enumerate(uploaded_files):
        filename = uf.name
        doc_name = custom_names.get(filename, filename).strip() or filename
        progress = (idx) / len(uploaded_files)
        progress_bar.progress(progress, text=f"Processing {filename}...")

        uf.seek(0)
        file_bytes = uf.read()

        if not file_bytes:
            st.error(f"❌ '{filename}' appears to be empty.")
            continue

        file_size_kb = round(len(file_bytes) / 1024, 1)
        file_type = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        status_container = st.container()
        with status_container:
            st.write(f"**📄 {doc_name}** (`{filename}`, {file_size_kb} KB)")

            # Step 1: Chunk
            with st.spinner("Chunking document…"):
                try:
                    chunks = chunk_document(file_bytes, filename)
                    st.write(f"  ✅ Created **{len(chunks)} chunks**")
                except Exception as exc:
                    st.error(f"  ❌ Chunking failed: {exc}")
                    continue

            # Step 2: Embed
            with st.spinner(f"Embedding {len(chunks)} chunks…"):
                try:
                    texts = [c["text"] for c in chunks]
                    embeddings = rag_engine.embed_texts(texts)
                    st.write(f"  ✅ Embedded **{len(embeddings)} vectors** (dim={len(embeddings[0])})")
                except Exception as exc:
                    st.error(f"  ❌ Embedding failed: {exc}")
                    continue

            # Step 3: Register in SQLite metadata
            try:
                doc_id = db.add_document(
                    doc_name=doc_name,
                    original_filename=filename,
                    uploaded_by=st.session_state.username,
                    chunk_count=len(chunks),
                    file_size_kb=file_size_kb,
                    file_type=f".{file_type}",
                )
                st.write(f"  ✅ Registered as doc_id=**{doc_id}**")
            except Exception as exc:
                st.error(f"  ❌ Metadata save failed: {exc}")
                continue

            # Step 4: Insert into Zilliz with doc_id
            with st.spinner("Uploading to vector database…"):
                try:
                    inserted = vs.insert_chunks(chunks, embeddings, doc_id=doc_id)
                    st.write(f"  ✅ Stored **{inserted} vectors** in Zilliz Cloud")
                    db.update_document(doc_id, chunk_count=inserted)
                except Exception as exc:
                    st.error(f"  ❌ Vector insert failed: {exc}")
                    # Rollback: remove metadata since vectors failed
                    db.delete_document(doc_id)
                    continue

            success_count += 1

    progress_bar.progress(1.0, text="Done!")

    if success_count > 0:
        st.success(f"✅ **{success_count}/{len(uploaded_files)}** document(s) uploaded successfully!")
        time.sleep(1.5)
        st.rerun()


# ── Manage Tab ────────────────────────────────────────────────────────────────

def _render_manage_tab(vs):
    import db

    docs = db.list_documents()

    if not docs:
        st.info("📭 No documents uploaded yet. Go to the **Upload** tab to add some!")
        return

    st.markdown(f"**{len(docs)} document(s) in the system:**")

    for doc in docs:
        with st.container():
            st.markdown(f"""
            <div style="
                background: rgba(255,255,255,0.025);
                border: 1px solid rgba(255,255,255,0.06);
                border-radius: 12px;
                padding: 1rem 1.25rem;
                margin-bottom: 0.75rem;
            ">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                    <div>
                        <span style="font-size:1.05rem; font-weight:600; color:#e8eaf0;">
                            📄 {doc['doc_name']}
                        </span>
                        <span style="
                            font-size:0.72rem; color:#5a6178; margin-left:0.75rem;
                        ">{doc['original_filename']}</span>
                    </div>
                    <div style="display:flex; gap:1rem; margin-top:0.25rem;">
                        <span style="font-size:0.75rem; color:#48cfad;">
                            📊 {doc['chunk_count']} chunks
                        </span>
                        <span style="font-size:0.75rem; color:#5a6178;">
                            💾 {doc['file_size_kb']} KB
                        </span>
                        <span style="font-size:0.75rem; color:#5a6178;">
                            👤 {doc['uploaded_by']}
                        </span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_rename, col_update, col_delete = st.columns([1, 1, 1])

            # Rename
            with col_rename:
                with st.popover("✏️ Rename"):
                    new_name = st.text_input(
                        "New name",
                        value=doc["doc_name"],
                        key=f"rename_{doc['id']}",
                    )
                    if st.button("Save", key=f"save_rename_{doc['id']}"):
                        if new_name.strip():
                            db.update_document(doc["id"], doc_name=new_name.strip())
                            st.success("✅ Renamed!")
                            time.sleep(0.5)
                            st.rerun()

            # Update (re-upload)
            with col_update:
                with st.popover("🔄 Re-upload"):
                    st.caption("Upload a new version. The old embeddings will be replaced.")
                    new_file = st.file_uploader(
                        "New file",
                        type=["pdf", "txt", "docx"],
                        key=f"reupload_{doc['id']}",
                    )
                    if new_file and st.button("Replace", key=f"replace_{doc['id']}"):
                        _replace_document(doc, new_file, vs)

            # Delete
            with col_delete:
                with st.popover("🗑️ Delete"):
                    st.warning(f"Delete **{doc['doc_name']}**? This removes all embeddings and cannot be undone.")
                    if st.button("⚠️ Confirm Delete", key=f"confirm_del_{doc['id']}"):
                        _delete_document(doc, vs)


def _replace_document(doc: Dict[str, Any], new_file, vs):
    """Replace a document: upload new version, then delete old embeddings."""
    import rag_engine
    from document_processor import chunk_document
    import db

    new_file.seek(0)
    file_bytes = new_file.read()
    filename = new_file.name

    with st.spinner("Processing new version…"):
        try:
            chunks = chunk_document(file_bytes, filename)
            texts = [c["text"] for c in chunks]
            embeddings = rag_engine.embed_texts(texts)
        except Exception as exc:
            st.error(f"❌ Failed: {exc}")
            return

    with st.spinner("Replacing in vector database…"):
        # Delete old chunks first
        vs.delete_by_doc_id(doc["id"])
        # Insert new ones
        inserted = vs.insert_chunks(chunks, embeddings, doc_id=doc["id"])
        # Update metadata
        db.update_document(
            doc["id"],
            chunk_count=inserted,
            file_size_kb=round(len(file_bytes) / 1024, 1),
        )

    st.success(f"✅ Replaced with {inserted} new chunks!")
    time.sleep(1)
    st.rerun()


def _delete_document(doc: Dict[str, Any], vs):
    """Delete a document from both Zilliz and SQLite."""
    import db

    with st.spinner("Deleting…"):
        if vs and st.session_state.vs_connected:
            vs.delete_by_doc_id(doc["id"])
        db.delete_document(doc["id"])

    st.success(f"✅ Deleted **{doc['doc_name']}**")
    time.sleep(1)
    st.rerun()


# ── Users Tab ─────────────────────────────────────────────────────────────────

def _render_users_tab():
    from auth import list_users, register_user, delete_user, get_user_count

    st.markdown("""
    <div style="
        background: rgba(108,99,255,0.05);
        border: 1px solid rgba(108,99,255,0.12);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.5rem;
    ">
        <p style="color:#8b84ff; font-size:0.85rem; margin:0;">
            👥 Manage user accounts. You can create new admin or user accounts, and remove existing ones.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Stats
    col1, col2 = st.columns(2)
    col1.metric("Admin Accounts", get_user_count("admin"))
    col2.metric("User Accounts", get_user_count("user"))

    st.divider()

    # Create new user
    st.markdown("### ➕ Create Account")
    with st.form("create_user_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        new_username = c1.text_input("Username", placeholder="Enter username")
        new_password = c2.text_input("Password", type="password", placeholder="Min 4 chars")
        new_role = c3.selectbox("Role", ["user", "admin"])
        if st.form_submit_button("Create Account", use_container_width=True):
            if new_username and new_password:
                try:
                    register_user(new_username.strip(), new_password, new_role)
                    st.success(f"✅ Created {new_role} account: {new_username}")
                    time.sleep(0.5)
                    st.rerun()
                except ValueError as e:
                    st.error(f"❌ {e}")
            else:
                st.error("Please fill in username and password.")

    st.divider()

    # List existing users
    st.markdown("### 📋 All Accounts")
    users = list_users()

    for user in users:
        col_info, col_action = st.columns([4, 1])
        with col_info:
            role_badge = "🔐" if user["role"] == "admin" else "👤"
            role_color = "#6c63ff" if user["role"] == "admin" else "#48cfad"
            st.markdown(f"""
            <div style="
                background: rgba(255,255,255,0.025);
                border: 1px solid rgba(255,255,255,0.06);
                border-radius: 10px;
                padding: 0.5rem 0.8rem;
                margin-bottom: 0.25rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
            ">
                <span style="font-weight:500; color:#e8eaf0;">
                    {role_badge} {user['username']}
                </span>
                <span style="
                    font-size:0.72rem;
                    color:{role_color};
                    background: rgba(108,99,255,0.08);
                    padding: 2px 8px;
                    border-radius: 4px;
                ">{user['role']}</span>
            </div>
            """, unsafe_allow_html=True)
        with col_action:
            # Don't allow deleting yourself
            if user["username"] != st.session_state.username:
                if st.button("🗑️", key=f"del_user_{user['id']}"):
                    delete_user(user["id"])
                    st.rerun()
            else:
                st.caption("(you)")
