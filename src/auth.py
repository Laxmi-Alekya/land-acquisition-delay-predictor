import hashlib
import hmac
import json
import os
from pathlib import Path

USERS_FILE = Path("data/users.json")


def hash_password(password, salt=None):
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), 200_000
    ).hex()
    return salt, digest


def load_users():
    if not USERS_FILE.exists():
        return {}
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def verify(username, password):
    """Return a user dict if the login is valid, otherwise None."""
    username = (username or "").strip().lower()
    u = load_users().get(username)
    if not u:
        hash_password(password or "")  # keeps timing similar for unknown users
        return None
    _, digest = hash_password(password or "", u["salt"])
    if hmac.compare_digest(digest, u["hash"]):
        return {
            "username": username,
            "name": u["name"],
            "role": u["role"],
            "district": u.get("district"),
        }
    return None