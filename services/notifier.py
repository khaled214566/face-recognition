"""Notifications distantes asynchrones : Email SMTP et Telegram Bot."""
from __future__ import annotations

import logging
import smtplib
import ssl
from concurrent.futures import Executor, ThreadPoolExecutor
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Optional

from core.types import Event

log = logging.getLogger(__name__)


def _describe(event: Event, camera_source: str) -> str:
    return (
        f"[{event.severity.value}] {event.event_type.value}\n"
        f"Date : {event.timestamp:%d/%m/%Y %H:%M:%S}\n"
        f"Source : {camera_source}\n"
        f"Piste : #{event.track_id}\n"
        f"{event.description}"
    )


class Notifier:
    def __init__(self, settings: Any, executor: Optional[Executor] = None):
        self.s = settings
        self._executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="notify")

    def channels(self) -> list[str]:
        out = []
        if self.s.smtp_host and self.s.smtp_from and self.s.smtp_to:
            out.append("email")
        if self.s.telegram_token and self.s.telegram_chat_id:
            out.append("telegram")
        return out

    def send_async(self, event: Event, camera_source: str, snapshot_path: Path) -> None:
        for ch in self.channels():
            fn = self._send_email if ch == "email" else self._send_telegram
            self._executor.submit(self._safe, fn, ch, event, camera_source, Path(snapshot_path))

    @staticmethod
    def _safe(fn, channel: str, *args) -> None:
        try:
            fn(*args)
            log.info("Notification %s envoyée", channel)
        except Exception as exc:  # noqa: BLE001 - un échec réseau ne doit jamais remonter
            log.error("%s : échec de la notification (%s)", "Email" if channel == "email" else "Telegram", exc)

    # ------------------------------------------------------------ email
    def build_email(self, event: Event, camera_source: str, snapshot_path: Path) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = f"[SIVAC] {event.severity.value} — {event.event_type.value}"
        msg["From"] = self.s.smtp_from
        msg["To"] = self.s.smtp_to
        msg.set_content(_describe(event, camera_source))
        snap = Path(snapshot_path)
        if snap.exists():
            msg.add_attachment(snap.read_bytes(), maintype="image", subtype="jpeg", filename=snap.name)
        return msg

    def _send_email(self, event: Event, camera_source: str, snapshot_path: Path) -> None:
        msg = self.build_email(event, camera_source, snapshot_path)
        ctx = ssl.create_default_context()
        if self.s.smtp_ssl:
            server = smtplib.SMTP_SSL(self.s.smtp_host, self.s.smtp_port, context=ctx, timeout=15)
        else:
            server = smtplib.SMTP(self.s.smtp_host, self.s.smtp_port, timeout=15)
        with server:
            if not self.s.smtp_ssl:
                server.starttls(context=ctx)
            if self.s.smtp_user:
                server.login(self.s.smtp_user, self.s.smtp_password or "")
            server.send_message(msg)

    # ------------------------------------------------------------ telegram
    def _send_telegram(self, event: Event, camera_source: str, snapshot_path: Path) -> None:
        import requests

        base = f"https://api.telegram.org/bot{self.s.telegram_token}"
        caption = _describe(event, camera_source)[:1000]
        snap = Path(snapshot_path)
        if snap.exists():
            with open(snap, "rb") as fh:
                r = requests.post(f"{base}/sendPhoto", data={"chat_id": self.s.telegram_chat_id, "caption": caption},
                                  files={"photo": fh}, timeout=10)
        else:
            r = requests.post(f"{base}/sendMessage", data={"chat_id": self.s.telegram_chat_id, "text": caption}, timeout=10)
        r.raise_for_status()

    def shutdown(self) -> None:
        if isinstance(self._executor, ThreadPoolExecutor):
            self._executor.shutdown(wait=False)
