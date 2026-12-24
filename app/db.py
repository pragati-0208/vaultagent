import os, sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT UNIQUE, pw TEXT, role TEXT, pubkey TEXT);
CREATE TABLE IF NOT EXISTS vendors(name TEXT PRIMARY KEY, account TEXT);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, owner INTEGER, name TEXT, wrapped BLOB,
  blob BLOB, aad TEXT, flagged INTEGER);
CREATE TABLE IF NOT EXISTS payments(id INTEGER PRIMARY KEY, doc INTEGER, invoice TEXT UNIQUE, vendor TEXT,
  account TEXT, paise INTEGER, creator INTEGER, nonce TEXT, expires INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, event TEXT, prev TEXT, mac TEXT);
"""

def connect():
    con = sqlite3.connect(os.getenv("DB_FILE", "vault.db"), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con
