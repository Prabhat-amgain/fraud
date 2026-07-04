"""Notification delivery for the OTP interlock and SIM-swap alerts.

EMAIL (SMTP) is the PRIMARY channel. Latency fix: one persistent SMTP
connection is kept open and reused (guarded by a lock, reconnect-once on
failure) — the TCP + TLS + LOGIN handshake (~1-2s on Gmail) is paid once,
after which each send is a single round-trip (~100-300ms).

SMS (Twilio) is the secondary channel. Root-cause fix for the "Twilio not
working" incident: numbers were sent WITHOUT the +977 country code, which
Twilio rejects with error 21211 (invalid 'To'). normalize_phone() now
coerces local Nepali formats to E.164 before every send, and Twilio error
codes are logged precisely. NOTE: trial accounts can only text numbers
verified in the Twilio console.

Neither channel ever raises into the caller — failures return False.
"""
import asyncio
import logging
import random
import re
import smtplib
import threading
from email.mime.text import MIMEText
from app.config import settings

try:  # twilio is an optional dependency — the API must run without it
    from twilio.rest import Client as TwilioClient
    from twilio.base.exceptions import TwilioRestException
except ImportError:  # pragma: no cover
    TwilioClient = None
    TwilioRestException = Exception

logger = logging.getLogger(__name__)


def _gen_otp() -> str:
    return f"{random.randint(100000, 999999)}"


def email_configured() -> bool:
    return bool(settings.email_from and settings.email_password)


def sms_configured() -> bool:
    return bool(settings.sms_enabled and TwilioClient
                and settings.twilio_sid and settings.twilio_token)


# --------------------------------------------------------------------------
# Phone normalization (the actual Twilio fix)
# --------------------------------------------------------------------------

def normalize_phone(phone: str) -> str | None:
    """Coerce a phone number to E.164. Returns None if hopeless.

    '9819124921'      -> '+9779819124921'   (local Nepali mobile)
    '977 981-9124921' -> '+9779819124921'
    '009779819124921' -> '+9779819124921'
    '+9779819124921'  -> unchanged
    """
    if not phone:
        return None
    p = re.sub(r"[^\d+]", "", phone)          # strip spaces, dashes, parens
    if p.startswith("+"):
        digits = p[1:]
        return "+" + digits if digits.isdigit() and 7 <= len(digits) <= 15 else None
    if p.startswith("00"):                     # international 00 prefix
        p = p[2:]
        return "+" + p if p.isdigit() and 7 <= len(p) <= 15 else None
    if not p.isdigit():
        return None
    cc = settings.default_country_code.lstrip("+")
    if p.startswith(cc) and len(p) == len(cc) + 10:
        return "+" + p                         # '977xxxxxxxxxx' w/o plus
    if len(p) == 10 and p.startswith("9"):     # local mobile: 98xxxxxxxx
        return f"+{cc}{p}"
    return None


# --------------------------------------------------------------------------
# Persistent SMTP connection (the email latency fix)
# --------------------------------------------------------------------------

class _SmtpPool:
    """One long-lived STARTTLS connection, reused across sends.

    Sends run in worker threads (asyncio.to_thread), so access is
    serialized with a threading.Lock. A dead/idle-dropped connection is
    detected by the send failing and is rebuilt exactly once per send.
    """

    def __init__(self):
        self._conn: smtplib.SMTP | None = None
        self._lock = threading.Lock()

    def _connect(self) -> smtplib.SMTP:
        s = smtplib.SMTP(settings.email_host, settings.email_port,
                         timeout=settings.smtp_timeout_seconds)
        s.starttls()
        s.login(settings.email_from, settings.email_password)
        return s

    def _close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def send(self, msg: MIMEText):
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._conn is None:
                        self._conn = self._connect()
                    self._conn.send_message(msg)
                    return
                except Exception:
                    self._close()      # stale/dropped connection: rebuild once
                    if attempt == 2:
                        raise

    def ensure_connected(self):
        with self._lock:
            if self._conn is None:
                self._conn = self._connect()

    def reset(self):
        with self._lock:
            self._close()


_smtp_pool = _SmtpPool()


def reset_smtp_pool():
    """Drop the cached SMTP connection (settings changed / tests)."""
    _smtp_pool.reset()


async def warm_smtp_pool() -> bool:
    """Open the pooled SMTP connection ahead of time (startup warm-up) so
    even the first OTP email skips the 1-2s handshake."""
    if not email_configured():
        return False
    try:
        await asyncio.to_thread(_smtp_pool.ensure_connected)
        logger.info("SMTP pool warmed (%s:%s)",
                    settings.email_host, settings.email_port)
        return True
    except Exception as exc:
        logger.warning("SMTP warm-up failed: %s", exc)
        return False


async def send_email(to_email: str, subject: str, body: str) -> bool:
    """Primary channel. Reuses the pooled connection; returns False on any
    failure so scoring latency is never impacted."""
    if not email_configured():
        logger.warning("Email not configured; skipping to %s", to_email)
        return False
    try:
        msg = MIMEText(body, "plain")
        msg["Subject"] = subject
        msg["From"] = settings.email_from
        msg["To"] = to_email
        await asyncio.to_thread(_smtp_pool.send, msg)
        logger.info("Email sent to %s", to_email)
        return True
    except Exception as exc:
        logger.error("Email failed to %s: %s", to_email, exc)
        return False


# --------------------------------------------------------------------------
# SMS
# --------------------------------------------------------------------------

async def send_sms(to_phone: str, message: str) -> bool:
    """Secondary channel. Normalizes to E.164 first (missing '+977' was the
    original outage: Twilio 21211). Hard timeout so a slow Twilio API can
    never stall the OTP path."""
    if not sms_configured():
        logger.info("SMS disabled/unconfigured; skipping SMS to %s", to_phone)
        return False
    e164 = normalize_phone(to_phone)
    if settings.twilio_to_override:
        # trial-account demo mode: every SMS goes to the verified number
        pinned = normalize_phone(settings.twilio_to_override)
        if pinned and pinned != e164:
            logger.info("SMS redirected %s -> %s (TWILIO_TO_OVERRIDE, "
                        "trial account)", e164 or to_phone, pinned)
        e164 = pinned or e164
    if e164 is None:
        logger.error("SMS skipped: %r is not a valid phone number", to_phone)
        return False
    try:
        client = TwilioClient(settings.twilio_sid, settings.twilio_token)
        await asyncio.wait_for(
            asyncio.to_thread(
                client.messages.create,
                body=message,
                from_=settings.twilio_phone,
                to=e164,
            ),
            timeout=settings.sms_timeout_seconds,
        )
        logger.info("SMS sent to %s", e164)
        return True
    except TwilioRestException as exc:
        code = getattr(exc, "code", "?")
        hint = {21211: "invalid 'To' number (E.164 required)",
                21608: "trial account: number not verified in Twilio console",
                21408: "geo-permission for this country disabled in console",
                20003: "authentication failed (check SID/token)"}.get(code, "")
        logger.error("Twilio SMS to %s failed: error %s %s %s",
                     e164, code, getattr(exc, "msg", exc), hint and f"({hint})")
        return False
    except Exception as exc:
        logger.error("Twilio SMS failed to %s: %s", e164, exc)
        return False


# --------------------------------------------------------------------------
# OTP dispatch
# --------------------------------------------------------------------------

async def send_otp_dual(phone: str, email: str, codes: dict,
                        sim_swap: bool = False) -> dict:
    """Dispatch OTP codes — one DISTINCT code per channel, so a code read
    from one channel can never verify the other.

    Normal flow: email (primary) + optional SMS, in parallel.
    SIM swap:    the email carries the alert + the email code; the SMS
                 code still goes to the (suspect) SIM as a CANARY — the
                 legitimate customer is told by email not to use it, so
                 whoever submits the SMS code is holding the swapped SIM.

    codes: {"email": "123456", "sms": "654321"} (either key optional).
    Returns {"email": bool, "sms": bool, "channels": [delivered...]}.
    """
    results = {"email": False, "sms": False}

    if sim_swap:
        email_body = (
            f"SIM SWAP DETECTED on your account.\n\n"
            f"Your EMAIL verification code: {codes.get('email', '')}\n\n"
            f"A separate code was also sent by SMS as a security canary.\n"
            f"DO NOT enter or share the SMS code — if someone asks you\n"
            f"for it, or you did not initiate this transaction, contact\n"
            f"support immediately.")
        subject = "FraudGuard - SIM Swap Alert + Verification Code"
    else:
        email_body = (f"Your FraudGuard OTP is: {codes.get('email', '')}. "
                      f"Valid for 5 minutes.")
        subject = "FraudGuard - OTP Verification"
    # the SMS is deliberately generic — never tips off a SIM thief
    sms_body = (f"Your FraudGuard OTP is: {codes.get('sms', '')}. "
                f"Valid for 5 minutes.")

    email_task = send_email(email, subject, email_body) \
        if email and "email" in codes else _resolved(False)
    sms_task = send_sms(phone, sms_body) \
        if phone and "sms" in codes else _resolved(False)
    results["email"], results["sms"] = await asyncio.gather(email_task, sms_task)

    results["channels"] = [c for c in ("email", "sms") if results[c]]
    return results


async def _resolved(value):
    return value


async def send_sim_swap_alert(email: str, account_id: str) -> bool:
    """Standalone SIM-swap alert (no OTP attached) for escalations that do
    not go through the OTP flow."""
    body = (f"ALERT: SIM swap suspected for account {account_id}.\n"
            f"All transactions from this device are now ESCALATED.\n"
            f"Contact support immediately if you did not request this.")
    return await send_email(
        email,
        f"FraudGuard - SIM Swap Alert - {account_id}",
        body,
    )
