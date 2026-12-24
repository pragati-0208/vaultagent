import secrets
from app.db import connect
from app.security import passwords

con = connect()
for name, role in (("staff", "staff"), ("approver", "approver")):
    if not con.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone():
        pw = secrets.token_urlsafe(9)
        con.execute("INSERT INTO users(name,pw,role) VALUES(?,?,?)", (name, passwords.hash(pw), role))
        print(f"{name} password: {pw}   (shown once, save it)")
con.execute("INSERT OR IGNORE INTO vendors VALUES('Sharma Traders','112233445566')")
con.commit()
