import json
from pathlib import Path

from auth import hash_password

# DEMO accounts only. Change these passwords before any real use.
DEMO = [
    ("admin",         "Administrator",       "Admin",     None,         "Admin@123"),
    ("collector_hyd", "Collector Hyderabad", "Collector", "Hyderabad",  "Collector@123"),
    ("collector_adb", "Collector Adilabad",  "Collector", "Adilabad",   "Collector@123"),
    ("viewer",        "Policy Viewer",       "Viewer",    None,         "Viewer@123"),
]

users = {}
for username, name, role, district, password in DEMO:
    salt, digest = hash_password(password)
    users[username] = {"name": name, "role": role, "district": district,
                       "salt": salt, "hash": digest}

Path("data").mkdir(exist_ok=True)
Path("data/users.json").write_text(json.dumps(users, indent=2), encoding="utf-8")
print("Created data/users.json with", len(users), "users")