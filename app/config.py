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

    # Decision thresholds — tuned by scripts/tune_thresholds.py after each
    # retrain and set in .env; these are conservative fallbacks only.
    block_threshold: float = 0.85
    otp_threshold: float = 0.80

    class Config:
        env_file = ".env"


settings = Settings()
