"""Keyed hash chain: editing or removing a middle entry breaks verification."""
import hashlib, hmac, json, time
from .security import subkey

def _mac(prev, event):
    return hmac.new(subkey("audit"), (prev + event).encode(), hashlib.sha256).hexdigest()

def log(con, action, **details):
    if not con.in_transaction:
        con.execute("BEGIN IMMEDIATE")  # one writer at a time, so the chain cannot fork
    last = con.execute("SELECT mac FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    prev = last["mac"] if last else ""
    event = json.dumps({"action": action, "at": int(time.time()), **details}, sort_keys=True)
    con.execute("INSERT INTO audit(event,prev,mac) VALUES(?,?,?)", (event, prev, _mac(prev, event)))

def verify(con):
    prev = ""
    for row in con.execute("SELECT * FROM audit ORDER BY id"):
        if row["prev"] != prev or not hmac.compare_digest(row["mac"], _mac(prev, row["event"])):
            return {"ok": False, "broken_at": row["id"]}
        prev = row["mac"]
    return {"ok": True, "head": prev}
