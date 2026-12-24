"""Vetted primitives only: Argon2id, AES-256-GCM, HMAC-SHA256, Ed25519."""
import base64, hashlib, hmac, os, time
from pathlib import Path
from argon2 import PasswordHasher
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def _master() -> bytes:
    if os.getenv("MASTER_KEY"):
        return bytes.fromhex(os.environ["MASTER_KEY"])
    path = Path(os.getenv("KEY_FILE", ".master.key"))
    if not path.exists():
        path.write_text(os.urandom(32).hex())
        path.chmod(0o600)
    return bytes.fromhex(path.read_text())

def subkey(label: str) -> bytes:
    return hmac.new(_master(), label.encode(), hashlib.sha256).digest()

passwords = PasswordHasher()

def _seal(key, data, aad):
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, data, aad)

def _open(key, blob, aad):
    return AESGCM(key).decrypt(blob[:12], blob[12:], aad)

def encrypt(data: bytes, aad: bytes):
    """Envelope encryption: a new data key per document, wrapped by a key-encryption key."""
    dek = AESGCM.generate_key(256)
    return _seal(subkey("kek"), dek, aad), _seal(dek, data, aad)

def decrypt(wrapped: bytes, blob: bytes, aad: bytes) -> bytes:
    return _open(_open(subkey("kek"), wrapped, aad), blob, aad)

def make_token(user_id: int, ttl=900) -> str:
    body = f"{user_id}.{int(time.time()) + ttl}"
    return body + "." + hmac.new(subkey("token"), body.encode(), hashlib.sha256).hexdigest()

def read_token(token: str):
    try:
        uid, exp, mac = token.split(".")
        good = hmac.new(subkey("token"), f"{uid}.{exp}".encode(), hashlib.sha256).hexdigest()
        if hmac.compare_digest(mac, good) and int(exp) > time.time():
            return int(uid)
    except (ValueError, TypeError):
        pass
    return None

def verify_signature(public_b64: str, signature_b64: str, message: str) -> bool:
    try:
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_b64))
        key.verify(base64.b64decode(signature_b64), message.encode())
        return True
    except Exception:
        return False
