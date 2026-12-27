"""Tiny user store for the demo app.

Streamlit Community Cloud containers are ephemeral: the filesystem is wiped whenever the
app restarts or is redeployed. Accounts therefore live in a SQLite file in the temp
directory, which is recreated (and the demo account re-seeded) on the next start. Nothing
breaks after a restart, an earlier signup just has to sign up again.
"""

import hashlib
import os
import sqlite3
import tempfile

DB_PATH = os.path.join(tempfile.gettempdir(), "crop_demo_users.sqlite3")
ITERATIONS = 120_000

DEMO = {
    "fullname": "Demo User",
    "username": "demo",
    "email": "demo@example.com",
    "password": "demo1234",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    fullname      TEXT NOT NULL,
    email         TEXT NOT NULL,
    salt          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def ensure_store():
    """Create the table and the demo account if they are missing. Safe to call every run."""
    conn = _connect()
    try:
        row = conn.execute("SELECT 1 FROM users WHERE username = ?", (DEMO["username"],)).fetchone()
        if row is None:
            salt = os.urandom(16)
            conn.execute(
                "INSERT INTO users (username, fullname, email, salt, password_hash) VALUES (?, ?, ?, ?, ?)",
                (
                    DEMO["username"],
                    DEMO["fullname"],
                    DEMO["email"],
                    salt.hex(),
                    _hash(DEMO["password"], salt),
                ),
            )
            conn.commit()
    finally:
        conn.close()


def create_user(fullname, username, email, password):
    """Return an error message, or None when the account was created."""
    fullname, username, email = fullname.strip(), username.strip(), email.strip()
    if not fullname or not username or not email or not password:
        return "All fields are required."
    if len(username) < 3:
        return "Username needs at least 3 characters."
    if "@" not in email or "." not in email.split("@")[-1]:
        return "That email address does not look right."
    if len(password) < 6:
        return "Password needs at least 6 characters."

    conn = _connect()
    try:
        taken = conn.execute(
            "SELECT 1 FROM users WHERE lower(username) = lower(?)", (username,)
        ).fetchone()
        if taken:
            return f"Username '{username}' is already taken."
        salt = os.urandom(16)
        conn.execute(
            "INSERT INTO users (username, fullname, email, salt, password_hash) VALUES (?, ?, ?, ?, ?)",
            (username, fullname, email, salt.hex(), _hash(password, salt)),
        )
        conn.commit()
        return None
    finally:
        conn.close()


def check_user(username, password):
    """Return {"username", "fullname"} for a valid login, otherwise None."""
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT username, fullname, salt, password_hash FROM users WHERE lower(username) = lower(?)",
            (username.strip(),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    if _hash(password, bytes.fromhex(row[2])) != row[3]:
        return None
    return {"username": row[0], "fullname": row[1]}
