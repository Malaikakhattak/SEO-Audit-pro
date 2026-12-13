"""SQLite storage so audits can be compared over time (progress tracking)."""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "audit_history.db"


def _conn(path=DB_PATH):
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS audits (
        id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT, created_at TEXT,
        score REAL, pages INTEGER, critical INTEGER, warnings INTEGER)""")
    return con


def save_audit(url, score, pages, critical, warnings, path=DB_PATH):
    with _conn(path) as con:
        con.execute("INSERT INTO audits (url, created_at, score, pages, critical, warnings) VALUES (?,?,?,?,?,?)",
                    (url, datetime.now().strftime("%Y-%m-%d %H:%M"), score, pages, critical, warnings))


def get_history(url, path=DB_PATH):
    with _conn(path) as con:
        return con.execute("SELECT created_at, score, pages, critical, warnings FROM audits "
                           "WHERE url = ? ORDER BY id", (url,)).fetchall()
