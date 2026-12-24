import base64, os, tempfile
d = tempfile.mkdtemp()
os.environ.update(DB_FILE=f"{d}/t.db", KEY_FILE=f"{d}/k", MODEL_DIR=f"{d}/none")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from app.db import connect
from app.main import app
from app.security import passwords

def test_flow_and_attacks():
    con = connect()
    for n in ("staff", "approver"):
        con.execute("INSERT INTO users(name,pw,role) VALUES(?,?,?)", (n, passwords.hash("pw"), n))
    con.execute("INSERT INTO vendors VALUES('Sharma Traders','112233445566')")
    con.commit()
    c = TestClient(app)
    def head(n):
        t = c.post("/auth/login", json={"name": n, "password": "pw"}).json()["token"]
        return {"Authorization": "Bearer " + t}
    s, a = head("staff"), head("approver")
    def up(f):
        return c.post("/documents", headers=s, files={"file": (f, open(f"samples/{f}", "rb"))}).json()
    assert up("poisoned.txt")["quarantined"]
    assert c.post(f"/payments/from/{up('wrong_account.txt')['id']}", headers=s).status_code == 403
    pid = c.post(f"/payments/from/{up('good.txt')['id']}", headers=s).json()["id"]
    assert c.post("/chat", headers=s, json={"text": "amount due"}).json()["sources"]
    key = Ed25519PrivateKey.generate()
    pub = base64.b64encode(key.public_key().public_bytes_raw()).decode()
    assert c.post("/keys", headers=a, json={"text": pub}).status_code == 200
    msg = c.get("/payments", headers=a).json()[0]["message"]
    sign = lambda m: {"text": base64.b64encode(key.sign(m.encode())).decode()}
    url = f"/payments/{pid}/approve"
    assert c.post(url, headers=s, json=sign(msg)).status_code == 403
    assert c.post(url, headers=a, json=sign(msg.replace("4500000", "9500000"))).status_code == 403
    assert c.post(url, headers=a, json=sign(msg)).status_code == 200
    assert c.post(url, headers=a, json=sign(msg)).status_code == 409
    assert c.get("/audit/verify", headers=a).json()["ok"]
    con.execute("UPDATE audit SET event='{}' WHERE id=2")
    con.commit()
    assert not c.get("/audit/verify", headers=a).json()["ok"]
