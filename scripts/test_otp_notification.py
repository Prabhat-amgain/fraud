"""OTP interlock + notification unit tests — no Redis/SMTP/Twilio needed
(everything external is faked). Run before every demo:

  python scripts/test_otp_notification.py
  # or in the container:
  docker compose run --rm api python scripts/test_otp_notification.py

Covers: the dataset state machine (resolve_otp), email-primary /
SMS-optional dispatch, graceful degradation when channels are down, the
full send->verify Redis flow (wrong code, brute force, one-time burn,
dual-channel interlock, SIM-swap escalation), and legacy channel aliases.
Exits non-zero on the first failure.
"""
import asyncio
import json
import sys

sys.path.insert(0, ".")

from app.config import settings                          # noqa: E402
from app.core import notification, otp                   # noqa: E402
from app.core.notification import normalize_phone        # noqa: E402
from app.core.otp import OtpEvent, resolve_otp           # noqa: E402

PASS = 0


def ok(name):
    global PASS
    PASS += 1
    print(f"  PASS  {name}")


class FakeRedis:
    """Minimal async stand-in for redis.asyncio (get/set/delete/pipeline)."""
    def __init__(self):
        self.store = {}

    async def get(self, k):
        return self.store.get(k)

    async def set(self, k, v, keepttl=False):
        self.store[k] = v

    async def delete(self, k):
        self.store.pop(k, None)

    async def ttl(self, k):
        return 300 if k in self.store else -2

    def pipeline(self):
        fake = self

        class P:
            def set(self, k, v):
                fake.store[k] = v

            def expire(self, k, ttl):
                pass

            async def execute(self):
                pass
        return P()


def test_resolve_otp():
    ev = lambda **kw: OtpEvent(**{"channel_1_status": "VERIFIED",
                                  "channel_2_status": "VERIFIED", **kw})
    assert resolve_otp(ev()) == "ALLOWED"
    assert resolve_otp(ev(channel_1_status="FAILED")) == "BLOCKED"
    assert resolve_otp(ev(channel_2_status="EXPIRED")) == "BLOCKED"
    assert resolve_otp(ev(channel_2_status=None)) == "ALLOWED"          # single channel
    assert resolve_otp(ev(channel_2_status="PENDING")) == "BLOCKED"     # dataset semantics
    assert resolve_otp(ev(sim_swap_suspected=True)) == "ESCALATED"      # overrides all
    assert resolve_otp(ev(attempt_count_ch1=3)) == "ESCALATED"          # brute force
    ok("resolve_otp dataset state machine (7 cases)")


def test_normalize_phone():
    # the missing '+977' was the root cause of the Twilio 21211 outage
    assert normalize_phone("9819124921") == "+9779819124921"
    assert normalize_phone("977 981-912 4921") == "+9779819124921"
    assert normalize_phone("009779819124921") == "+9779819124921"
    assert normalize_phone("+9779819124921") == "+9779819124921"
    assert normalize_phone("+1 (415) 555-0100") == "+14155550100"
    assert normalize_phone("") is None
    assert normalize_phone("12345") is None          # too short, not local
    assert normalize_phone("not-a-phone") is None
    ok("normalize_phone: local Nepali + intl formats -> E.164 (8 cases)")


async def test_sms_disabled_is_fast_noop():
    settings.sms_enabled = False
    assert await notification.send_sms("+9779812345678", "hi") is False
    ok("send_sms: SMS_ENABLED=false -> fast no-op, returns False")

    settings.sms_enabled = True
    sid, tok = settings.twilio_sid, settings.twilio_token
    settings.twilio_sid = settings.twilio_token = ""
    assert await notification.send_sms("+9779812345678", "hi") is False
    settings.twilio_sid, settings.twilio_token = sid, tok
    settings.sms_enabled = False
    ok("send_sms: enabled but unconfigured -> returns False, never raises")


async def test_email_paths(monkey_sent):
    ef, ep = settings.email_from, settings.email_password
    settings.email_from = settings.email_password = ""
    assert await notification.send_email("a@b.c", "s", "b") is False
    ok("send_email: unconfigured -> returns False")

    settings.email_from, settings.email_password = "x@y.z", "pw"
    notification.reset_smtp_pool()
    _FakeSMTP.constructed = 0
    assert await notification.send_email("a@b.c", "s", "b") is True
    assert monkey_sent and monkey_sent[-1][0] == "a@b.c"
    ok("send_email: configured -> sends via SMTP and returns True")

    assert await notification.send_email("a@b.c", "s2", "b2") is True
    assert _FakeSMTP.constructed == 1, \
        f"expected 1 SMTP handshake for 2 sends, got {_FakeSMTP.constructed}"
    ok("send_email: pooled connection REUSED (1 handshake for 2 sends)")

    notification.reset_smtp_pool()
    notification.smtplib.SMTP = _BoomSMTP
    assert await notification.send_email("a@b.c", "s", "b") is False
    ok("send_email: SMTP failure -> returns False, never raises")
    notification.smtplib.SMTP = _FakeSMTP
    notification.reset_smtp_pool()
    settings.email_from, settings.email_password = ef, ep


async def test_dual_dispatch(monkey_sent):
    settings.email_from, settings.email_password = "x@y.z", "pw"
    settings.sms_enabled = False
    notification.reset_smtp_pool()
    _FakeSMTP.constructed = 0

    r = await notification.send_otp_dual("+977981", "a@b.c",
                                         {"email": "123456", "sms": "123456"})
    assert r["email"] is True and r["sms"] is False
    assert r["channels"] == ["email"]
    assert "123456" in monkey_sent[-1][2]
    ok("send_otp_dual: email primary delivers, SMS skipped when disabled")

    n0 = len(monkey_sent)
    r = await notification.send_otp_dual("+977981", "a@b.c",
                                         {"email": "654321"}, sim_swap=True)
    assert r["channels"] == ["email"] and r["sms"] is False
    assert len(monkey_sent) == n0 + 1, "sim swap must send exactly ONE email"
    assert "SIM Swap" in monkey_sent[-1][1] and "654321" in monkey_sent[-1][2]
    ok("send_otp_dual: SIM swap -> ONE combined alert+code email")

    # SIM-swap canary: distinct SMS code goes to the suspect SIM; the SMS
    # text is generic (never tips off the thief), the email warns instead.
    sms_log = []
    real_sms = notification.send_sms

    async def spy_sms(phone, msg):
        sms_log.append(msg)
        return True
    notification.send_sms = spy_sms
    r = await notification.send_otp_dual("+9779819124921", "a@b.c",
                                         {"email": "111222", "sms": "333444"},
                                         sim_swap=True)
    notification.send_sms = real_sms
    assert set(r["channels"]) == {"email", "sms"}
    assert "333444" in sms_log[-1] and "SIM" not in sms_log[-1]
    assert "111222" in monkey_sent[-1][2] and "canary" in monkey_sent[-1][2]
    assert "333444" not in monkey_sent[-1][2], "email must not contain SMS code"
    ok("send_otp_dual: SIM-swap canary SMS -> distinct code, generic text")

    # Normal mode: same code to both channels
    sms_log.clear()
    notification.send_sms = spy_sms
    r = await notification.send_otp_dual("+9779819124921", "a@b.c",
                                         {"email": "999888", "sms": "999888"},
                                         sim_swap=False)
    notification.send_sms = real_sms
    assert set(r["channels"]) == {"email", "sms"}
    assert "999888" in sms_log[-1]
    assert "999888" in monkey_sent[-1][2]
    assert "canary" not in monkey_sent[-1][2]
    ok("send_otp_dual: normal mode -> same code to both channels")


class _FakeTwilio:
    """Captures the 'to' number instead of hitting the Twilio API."""
    last_to = None

    def __init__(self, sid, token):
        pass

    class _Msgs:
        def create(self, body, from_, to):
            _FakeTwilio.last_to = to

    @property
    def messages(self):
        return self._Msgs()


async def test_sms_override_pins_recipient():
    """Trial-account demo mode: every SMS goes to the verified number."""
    real_client = notification.TwilioClient
    real = (settings.sms_enabled, settings.twilio_sid, settings.twilio_token,
            settings.twilio_to_override)
    notification.TwilioClient = _FakeTwilio
    settings.sms_enabled, settings.twilio_sid, settings.twilio_token = \
        True, "ACtest", "tok"
    settings.twilio_to_override = "+9779819124921"

    assert await notification.send_sms("9805551234", "hi") is True
    assert _FakeTwilio.last_to == "+9779819124921", _FakeTwilio.last_to
    ok("send_sms: TWILIO_TO_OVERRIDE redirects any number to verified one")

    settings.twilio_to_override = ""
    assert await notification.send_sms("9805551234", "hi") is True
    assert _FakeTwilio.last_to == "+9779805551234"
    ok("send_sms: without override, normalized E.164 of the input is used")

    notification.TwilioClient = real_client
    (settings.sms_enabled, settings.twilio_sid, settings.twilio_token,
     settings.twilio_to_override) = real


async def test_otp_flow(monkey_sent):
    settings.email_from, settings.email_password = "x@y.z", "pw"
    settings.sms_enabled = False
    fake = FakeRedis()
    otp.get_redis = lambda: fake

    # --- send: email-only challenge; returns instantly, dispatch in bg ---
    r = await otp.send_otp("TXN-20260704-AAAA0001", "", "a@b.c")
    assert r["stored"] is True and r["queued"] is True
    assert r["channels"] == ["email"]
    d = await otp.wait_for_dispatch("TXN-20260704-AAAA0001")
    assert d["email"] is True
    state = json.loads(fake.store["otp:TXN-20260704-AAAA0001"])
    code = state["codes"]["email"]
    assert state["sent"] == ["email"] and len(code) == 6
    ok("send_otp: instant response, background dispatch delivers email")

    # --- status endpoint payload (never the code) ---
    s = await otp.get_otp_status("TXN-20260704-AAAA0001")
    assert s["active"] is True and s["channels_sent"] == ["email"]
    assert s["ttl_seconds"] > 0 and "otp" not in s
    s404 = await otp.get_otp_status("TXN-20260704-NOPE0000")
    assert s404["active"] is False
    ok("get_otp_status: reports channels/ttl, never the code; inactive ok")

    # --- wrong code -> PENDING with attempts ---
    v = await otp.verify_otp("TXN-20260704-AAAA0001", "000000")
    assert v["final_decision"] == "PENDING" and v["attempts_remaining"] == 2
    ok("verify_otp: wrong code -> PENDING, attempts tracked")

    # --- correct code -> ALLOWED + one-time burn ---
    v = await otp.verify_otp("TXN-20260704-AAAA0001", code)
    assert v["verified"] and v["final_decision"] == "ALLOWED"
    v2 = await otp.verify_otp("TXN-20260704-AAAA0001", code)
    assert v2["final_decision"] == "BLOCKED", "code must be one-time use"
    ok("verify_otp: correct code -> ALLOWED, key burned (replay BLOCKED)")

    # --- brute force -> ESCALATED ---
    await otp.send_otp("TXN-20260704-AAAA0002", "", "a@b.c")
    await otp.wait_for_dispatch("TXN-20260704-AAAA0002")
    for _ in range(3):
        await otp.verify_otp("TXN-20260704-AAAA0002", "999999")
    v = await otp.verify_otp("TXN-20260704-AAAA0002", "999999")
    assert v["final_decision"] == "ESCALATED"
    ok("verify_otp: 4th attempt -> ESCALATED (brute-force lockout)")

    # --- dual-channel interlock (same code for both) ---
    settings.sms_enabled = True
    real_sms, real_client = notification.send_sms, notification.TwilioClient
    notification.TwilioClient = object()      # twilio lib not needed offline

    async def fake_sms(phone, msg):
        return True
    notification.send_sms = fake_sms
    r = await otp.send_otp("TXN-20260704-AAAA0003", "9819124921", "a@b.c")
    assert set(r["channels"]) == {"email", "sms"}
    await otp.wait_for_dispatch("TXN-20260704-AAAA0003")
    state = json.loads(fake.store["otp:TXN-20260704-AAAA0003"])
    assert set(state["sent"]) == {"email", "sms"}, "both channels kept after delivery"
    ecode, scode = state["codes"]["email"], state["codes"]["sms"]
    assert ecode == scode, "normal OTP: same code for both channels"
    assert state["same_code"] is True, "same_code flag must be set"
    # Same code entered once -> ALLOWED (both channels verified)
    v = await otp.verify_otp("TXN-20260704-AAAA0003", ecode, channel="email")
    assert v["final_decision"] == "ALLOWED", "one code verifies both"
    ok("verify_otp: dual-channel interlock, same code for email+sms -> both verified")

    # --- SIM swap: email code -> review; SMS canary code -> tripped ---
    r = await otp.send_otp("TXN-20260704-AAAA0004", "9819124921", "a@b.c",
                           sim_swap=True)
    assert set(r["channels"]) == {"email", "sms"}, \
        "SIM swap sends the canary SMS too"
    await otp.wait_for_dispatch("TXN-20260704-AAAA0004")
    state = json.loads(fake.store["otp:TXN-20260704-AAAA0004"])
    ecode, scode = state["codes"]["email"], state["codes"]["sms"]

    v = await otp.verify_otp("TXN-20260704-AAAA0004", ecode, channel="email")
    assert v["verified"] and v["final_decision"] == "ESCALATED"
    assert v["reason"] == "SIM_SWAP_REVIEW"
    assert v["evidence"] == {"email": True, "sms": False}
    ok("verify_otp: SIM swap email code -> ESCALATED (analyst review + evidence)")

    v = await otp.verify_otp("TXN-20260704-AAAA0004", scode, channel="sms")
    assert v["final_decision"] == "ESCALATED"
    assert v["reason"] == "SIM_SWAP_CANARY_TRIPPED"
    assert v["evidence"] == {"email": True, "sms": True}
    ok("verify_otp: SMS canary code entered -> CANARY_TRIPPED (attacker holds SIM)")

    notification.send_sms = real_sms
    notification.TwilioClient = real_client
    settings.sms_enabled = False

    # --- no usable channel -> nothing stored ---
    settings.email_from = ""
    r = await otp.send_otp("TXN-20260704-AAAA0005", "", "a@b.c")
    assert r["stored"] is False and r["queued"] is False
    assert "otp:TXN-20260704-AAAA0005" not in fake.store
    ok("send_otp: no usable channel -> challenge not stored")
    settings.email_from = "x@y.z"

    # --- delivery failure after queue -> challenge revoked ---
    notification.reset_smtp_pool()
    notification.smtplib.SMTP = _BoomSMTP
    r = await otp.send_otp("TXN-20260704-AAAA0006", "", "a@b.c")
    assert r["queued"] is True                      # optimistic store
    await otp.wait_for_dispatch("TXN-20260704-AAAA0006")
    assert "otp:TXN-20260704-AAAA0006" not in fake.store, \
        "undeliverable challenge must be revoked"
    v = await otp.verify_otp("TXN-20260704-AAAA0006", "123456")
    assert v["final_decision"] == "BLOCKED"
    notification.smtplib.SMTP = _FakeSMTP
    notification.reset_smtp_pool()
    ok("send_otp: delivery failure -> challenge revoked (verify BLOCKED)")


class _BoomSMTP:
    def __init__(self, *a, **kw):
        raise ConnectionError("smtp down")


SENT = []


class _FakeSMTP:
    """Stands in for smtplib.SMTP under the persistent-connection pool."""
    constructed = 0            # counts handshakes -> proves reuse

    def __init__(self, host, port, timeout=None):
        assert timeout is not None, "SMTP must be called with a timeout"
        _FakeSMTP.constructed += 1

    def starttls(self):
        pass

    def login(self, u, p):
        pass

    def close(self):
        pass

    def send_message(self, msg):
        body = msg.get_payload(decode=True).decode("utf-8", errors="replace")
        SENT.append((msg["To"], msg["Subject"], body))


async def main():
    notification.smtplib.SMTP = _FakeSMTP
    notification.reset_smtp_pool()

    test_resolve_otp()
    test_normalize_phone()
    await test_sms_disabled_is_fast_noop()
    await test_sms_override_pins_recipient()
    await test_email_paths(SENT)
    await test_dual_dispatch(SENT)
    await test_otp_flow(SENT)
    notification.reset_smtp_pool()
    print(f"\nALL {PASS} TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
