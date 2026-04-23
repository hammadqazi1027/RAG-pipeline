"""
auth.py — Role-based authentication for the RAG pipeline.

Provides:
  - SQLite-backed user storage (users table in data/rag_pipeline.db)
  - bcrypt password hashing (adaptive cost factor)
  - Default admin seeding on first run (admin / admin123)
  - Role enforcement: "admin" or "user"

Security notes:
  - Passwords are never stored in plain text.
  - The default admin password should be changed after first login.
  - Session state stores {authenticated, username, role} — no tokens needed.
"""

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import bcrypt

logger = logging.getLogger(__name__)

# ── Database path (shared with db.py) ─────────────────────────────────────────
_DB_DIR = Path(__file__).parent / "data"
_DB_PATH = _DB_DIR / "rag_pipeline.db"

VALID_ROLES = ("admin", "user")


def _get_conn() -> sqlite3.Connection:
    """Open a connection with row-factory enabled."""
    _DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ── Initialisation ────────────────────────────────────────────────────────────

def init_auth_db() -> None:
    """Create the users table if it doesn't exist."""
    conn = _get_conn()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    NOT NULL UNIQUE,
                password_hash TEXT    NOT NULL,
                role          TEXT    NOT NULL CHECK (role IN ('admin', 'user')),
                created_at    TEXT    NOT NULL
            )
        """)
        conn.commit()
        logger.info("Users table initialised at %s", _DB_PATH)
    finally:
        conn.close()


def seed_default_admin() -> None:
    """
    Create a default admin account (admin / admin123) if no admin exists.
    This is a convenience for first-time setup — the password should be
    changed immediately.
    """
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM users WHERE role = 'admin'"
        ).fetchone()
        if row["cnt"] > 0:
            return  # At least one admin already exists

        _hash = bcrypt.hashpw(b"admin123", bcrypt.gensalt()).decode("utf-8")
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            ("admin", _hash, "admin", now),
        )
        conn.commit()
        logger.info("Default admin account created (username: admin).")
    finally:
        conn.close()


# ── Registration ──────────────────────────────────────────────────────────────

def register_user(username: str, password: str, role: str = "user") -> int:
    """
    Register a new user with a hashed password.

    Args:
        username: Unique login name (case-sensitive).
        password: Plain-text password (will be hashed).
        role:     "admin" or "user".

    Returns:
        The new user's ID.

    Raises:
        ValueError: If role is invalid or username already exists.
    """
    username = username.strip()
    if not username:
        raise ValueError("Username cannot be empty.")
    if len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of: {VALID_ROLES}")

    _hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    now = datetime.now(timezone.utc).isoformat()

    conn = _get_conn()
    try:
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, _hash, role, now),
        )
        conn.commit()
        user_id = cursor.lastrowid
        logger.info("Registered user '%s' (role=%s, id=%d).", username, role, user_id)
        return user_id
    except sqlite3.IntegrityError:
        raise ValueError(f"Username '{username}' is already taken.")
    finally:
        conn.close()


# ── Authentication ────────────────────────────────────────────────────────────

def authenticate(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Verify credentials and return user info.

    Args:
        username: Login name.
        password: Plain-text password to check.

    Returns:
        Dict with {id, username, role} on success, or None on failure.
    """
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
        if not row:
            return None

        if bcrypt.checkpw(password.encode("utf-8"), row["password_hash"].encode("utf-8")):
            return {"id": row["id"], "username": row["username"], "role": row["role"]}
        return None
    finally:
        conn.close()


# ── User management ──────────────────────────────────────────────────────────

def list_users(role: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    List all users, optionally filtered by role.
    Password hashes are excluded from the result.
    """
    conn = _get_conn()
    try:
        if role:
            rows = conn.execute(
                "SELECT id, username, role, created_at FROM users WHERE role = ? ORDER BY created_at",
                (role,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, username, role, created_at FROM users ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_user(user_id: int) -> bool:
    """Delete a user by ID. Returns True if a row was deleted."""
    conn = _get_conn()
    try:
        cursor = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Deleted user id=%d.", user_id)
        return deleted
    finally:
        conn.close()


def get_user_count(role: Optional[str] = None) -> int:
    """Return the total number of users, optionally filtered by role."""
    conn = _get_conn()
    try:
        if role:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM users WHERE role = ?", (role,)
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) as cnt FROM users").fetchone()
        return row["cnt"]
    finally:
        conn.close()
