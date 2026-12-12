import os
import smtplib
import ssl
from email.message import EmailMessage

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
RECIPIENTS = [e.strip() for e in os.getenv("ALERT_RECIPIENTS", SMTP_USER).split(",") if e.strip()]

SEV_COLOR = {"Urgent": "#d62f2f", "High": "#f28c28", "Watch": "#f2c037"}


def build_digest(alerts: pd.DataFrame, top_n: int = 10):
    """Return (subject, plain_text, html) for the top alerts."""
    top = alerts.head(top_n)
    subject = f"[Land Acquisition] {len(alerts)} projects need attention"

    text_lines = [f"{len(alerts)} projects crossed alert thresholds. Top {len(top)}:", ""]
    rows = ""
    for _, r in top.iterrows():
        text_lines.append(
            f"{r['project_id']} | {r['district']} | {r['severity']} | "
            f"score {r['risk_score']:.0f} | {r['alert_reasons']}"
        )
        color = SEV_COLOR.get(r["severity"], "#999")
        rows += (
            f"<tr><td>{r['project_id']}</td><td>{r['district']}</td>"
            f"<td>{r['project_type']}</td><td>{r['risk_score']:.0f}</td>"
            f"<td style='color:{color};font-weight:bold'>{r['severity']}</td>"
            f"<td>{r['alert_reasons']}</td></tr>"
        )

    html = f"""
    <h3>Land Acquisition Delay Alerts</h3>
    <p>{len(alerts)} projects need attention. Top {len(top)} by risk:</p>
    <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;font-family:Arial;font-size:13px">
      <tr style="background:#eee">
        <th>Project</th><th>District</th><th>Type</th><th>Score</th><th>Severity</th><th>Reasons</th>
      </tr>
      {rows}
    </table>
    <p style="color:#777;font-size:12px">Sent automatically by the AI Delay Predictor (prototype, synthetic data).</p>
    """
    return subject, "\n".join(text_lines), html


def send_email(subject, text, html, recipients):
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = SMTP_USER
    msg["To"] = ", ".join(recipients)
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")

    ctx = ssl.create_default_context()
    if SMTP_PORT == 465:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ctx, timeout=20) as server:
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)
    else:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            server.ehlo()
            server.starttls(context=ctx)
            server.ehlo()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)


def send_alert_digest(severities=("Urgent",), top_n=10, dry_run=False):
    """Send a digest of alerts with the given severities. Returns (ok, message)."""
    try:
        alerts = pd.read_csv("data/alerts.csv")
    except FileNotFoundError:
        return False, "data/alerts.csv not found. Run: python src/alerts.py"

    alerts = alerts[alerts["severity"].isin(severities)]
    if alerts.empty:
        return False, "No alerts match the selected severity, nothing to send."

    subject, text, html = build_digest(alerts, top_n)

    if dry_run:
        return True, f"DRY RUN. Would send to {RECIPIENTS}:\n\n{subject}\n\n{text}"

    if not (SMTP_USER and SMTP_PASSWORD and RECIPIENTS):
        return False, "Email settings missing. Check SMTP_USER, SMTP_PASSWORD, ALERT_RECIPIENTS in .env"

    try:
        send_email(subject, text, html, RECIPIENTS)
        return True, f"Email sent to {', '.join(RECIPIENTS)} ({len(alerts)} alerts)"
    except smtplib.SMTPAuthenticationError:
        return False, "Login failed. Use a Gmail App Password (not your normal password)."
    except Exception as e:
        return False, f"Could not send email: {e}"


if __name__ == "__main__":
    import sys
    dry = "--dry" in sys.argv
    ok, message = send_alert_digest(severities=("Urgent",), dry_run=dry)
    print(message)