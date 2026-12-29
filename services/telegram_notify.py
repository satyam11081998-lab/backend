"""
Telegram admin notifications — best-effort, never blocks or fails a request.

Setup (TELEGRAM_BOT_TOKEN plus at least one chat id):
  TELEGRAM_BOT_TOKEN       — from @BotFather
  TELEGRAM_ADMIN_CHAT_ID   — default/fallback chat id (or TELEGRAM_CHAT_ID)
  TELEGRAM_FEEDBACK_CHAT_ID — optional dedicated chat for Iris questions & feedback
  TELEGRAM_ERRORS_CHAT_ID   — optional dedicated chat for errors & incidents
  TELEGRAM_SIGNUPS_CHAT_ID  — optional dedicated chat for new signups

Each channel falls back to TELEGRAM_ADMIN_CHAT_ID / TELEGRAM_CHAT_ID when its
dedicated env var is unset, so existing deployments keep working immediately.
Sent from a daemon thread with a short timeout so a Telegram outage can never
slow down or break a user-facing request.
"""

import logging
import os
import threading

import httpx

_CHANNEL_ENV = {
    "feedback": "TELEGRAM_FEEDBACK_CHAT_ID",
    "errors": "TELEGRAM_ERRORS_CHAT_ID",
    "signups": "TELEGRAM_SIGNUPS_CHAT_ID",
}


def resolve_chat_id(channel: str = "admin") -> str:
    env_key = _CHANNEL_ENV.get((channel or "admin").strip().lower())
    if env_key:
        dedicated = os.environ.get(env_key, "").strip()
        if dedicated:
            return dedicated
    return (
        os.environ.get("TELEGRAM_ADMIN_CHAT_ID", "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    )


def _send_sync(text: str, channel: str = "admin") -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = resolve_chat_id(channel)
    if not token or not chat_id:
        logging.warning("Admin Telegram delivery not configured")
        return False
    try:
        response = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text[:4000],  # Telegram hard limit is 4096
                "disable_web_page_preview": True,
            },
            timeout=3.0,
        )
        if response.is_success and response.json().get("ok") is True:
            return True
        logging.error("Admin Telegram rejected delivery HTTP %d", response.status_code)
        return False
    except Exception:
        logging.error("Admin Telegram acknowledgement unavailable")
        return False


def send_admin_alert(text: str, channel: str = "admin") -> None:
    """Fire-and-forget Telegram message to the requested channel (falls back to admin)."""
    threading.Thread(target=_send_sync, args=(text, channel), daemon=True).start()


def notify_deck_submission(
    *,
    submission_id: str,
    user_name: str,
    user_email: str,
    competition_name: str,
    organizer: str,
    competition_type: str,
    position: str,
    year: int,
    default_pct: int,
) -> None:
    """Alert the admin that a new deck landed in the vault and needs review."""
    kind = "Corporate" if competition_type == "corporate" else "B-school"
    pos = position.replace("_", " ").title()
    send_admin_alert(
        "📥 New Deck Vault submission\n"
        f"From: {user_name or 'Unknown'} ({user_email or 'no email'})\n"
        f"Competition: {competition_name} ({year})\n"
        f"Organizer: {organizer or '—'}\n"
        f"Type: {kind} · Position: {pos}\n"
        f"Default discount: {default_pct}% (editable on approval)\n"
        f"Review: https://mece.in/admin/deck-vault\n"
        f"ID: {submission_id}"
    )
