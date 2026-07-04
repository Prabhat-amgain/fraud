"""Central configuration (12-factor: all secrets/tunables via environment).

Every value here is a development default; production values come from the
environment / .env file (see .env.example). Never commit real secrets.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_env: str = "dev"
    jwt_secret: str = "override-me-via-env"      # MUST be set in .env
    jwt_expire_minutes: int = 60

    postgres_dsn: str = "postgresql://fraud:fraudpass@localhost:5432/frauddb"
    redis_url: str = "redis://localhost:6379/0"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4jpass"
    behavior_model: str = "/models/behavior.joblib"

    # Decision thresholds — tuned by scripts/tune_thresholds.py after each
    # retrain and set in .env; these are conservative fallbacks only.
    block_threshold: float = 0.85
    otp_threshold: float = 0.80

    # SMTP email — PRIMARY notification channel (OTP + SIM-swap alerts)
    email_from: str = ""
    email_password: str = ""
    email_host: str = "smtp.gmail.com"
    email_port: int = 587
    smtp_timeout_seconds: float = 10.0

    # Twilio SMS — secondary channel. Numbers are normalized to E.164
    # (missing +977 was the original SMS outage: Twilio error 21211);
    # failures degrade to email-only, never blocking the OTP path.
    sms_enabled: bool = False
    twilio_sid: str = ""
    twilio_token: str = ""
    twilio_phone: str = ""
    sms_timeout_seconds: float = 8.0
    default_country_code: str = "+977"   # Nepal — for local-format numbers
    # Trial-account demo pin: when set, EVERY SMS is redirected to this
    # number (trial Twilio can only text console-verified numbers).
    twilio_to_override: str = ""

    class Config:
        env_file = ".env"


settings = Settings()
