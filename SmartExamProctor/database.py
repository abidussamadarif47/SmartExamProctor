
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).with_name("proctor.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            type TEXT NOT NULL,
            detail TEXT,
            snapshot_path TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()
    conn.close()

def ensure_session(name: str) -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO sessions(name) VALUES (?)", (name,))
    conn.commit()
    cur.execute("SELECT id FROM sessions WHERE name=?", (name,))
    sid = cur.fetchone()[0]
    conn.close()
    return sid

def insert_event(session_id: int, etype: str, detail: str = "", snapshot_path: str | None = None):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO events(session_id, type, detail, snapshot_path) VALUES (?, ?, ?, ?)",
        (session_id, etype, detail, snapshot_path),
    )
    conn.commit()
    conn.close()

def fetch_events(session_name: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT e.id, e.ts, e.type, e.detail, e.snapshot_path
        FROM events e
        JOIN sessions s ON s.id = e.session_id
        WHERE s.name = ?
        ORDER BY e.ts ASC
        """,
        (session_name,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows
