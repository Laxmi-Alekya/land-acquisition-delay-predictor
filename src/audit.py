import csv
from datetime import datetime
from pathlib import Path

LOG = Path("data/audit_log.csv")
FIELDS = ["timestamp", "username", "role", "action", "details"]


def log(username, role, action, details=""):
    LOG.parent.mkdir(exist_ok=True)
    is_new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(FIELDS)
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    username, role, action, details])