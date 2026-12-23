'''Simple e‑mail wrapper used by the notification system.

The function reads SMTP configuration from ``st.secrets`` (preferred) or from
environment variables.  If any required field is missing, the function becomes a
no‑op – this satisfies the requirement that e‑mail is optional and must not
break the core workflow.
'''

import os
import smtplib
from email.message import EmailMessage

import streamlit as st


def _load_smtp_config():
    """Return SMTP settings from ``st.secrets`` merged with environment vars.

    Section ``smtp`` in ``st.secrets`` is preferred; any missing field falls back
    to ``SMTP_HOST``, ``SMTP_PORT``, ``SMTP_USER`` and ``SMTP_PASS``.  If any
    required field is still missing, ``None`` is returned and e-mail is skipped.
    """
    secret_cfg = {}
    try:
        secret_cfg = st.secrets.get("smtp", {}) or {}
    except Exception:
        secret_cfg = {}

    def resolve(secret_key: str, env_key: str, cast=None):
        value = secret_cfg.get(secret_key) or os.getenv(env_key)
        if value is None or value == "":
            return None
        return cast(value) if cast else value

    cfg = {
        "host": resolve("host", "SMTP_HOST"),
        "port": resolve("port", "SMTP_PORT", int),
        "user": resolve("username", "SMTP_USER"),
        "pass": resolve("password", "SMTP_PASS"),
    }
    if all(cfg.get(key) for key in ("host", "port", "user", "pass")):
        return cfg
    return None


def send_email(to: str, subject: str, body: str) -> None:
    """Send a simple plain‑text e‑mail.

    The call is *best‑effort*: any exception is caught and printed; the caller
    continues without propagating the error.
    """
    cfg = _load_smtp_config()
    if not cfg:
        # No SMTP configuration – silently skip.
        return
    try:
        msg = EmailMessage()
        msg["From"] = cfg["user"]
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        with smtplib.SMTP(cfg["host"], cfg["port"]) as server:
            server.starttls()
            server.login(cfg["user"], cfg["pass"])
            server.send_message(msg)
    except Exception as exc:  # pragma: no cover – depends on external service
        print(f"[email] failed to send to {to}: {exc}")

