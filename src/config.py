"""Configuration loader for FunPay AI Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Typed application settings loaded from environment variables."""

    funpay_golden_key: str
    funpay_proxy: str | None
    dry_run: bool
    funpay_reply_prefix: str
    funpay_exception_users: tuple[str, ...]

    telegram_bot_token: str
    telegram_admin_id: int | None
    telegram_sim_delay_seconds: float

    ai_base_url: str
    ai_api_key: str
    ai_model: str
    ai_fallback_models: tuple[str, ...]
    ai_max_tokens: int
    ai_temperature: float
    ai_timeout_seconds: float

    debounce_seconds: float
    short_term_history_limit: int
    max_buyer_memories_in_context: int
    max_global_memories_in_context: int
    runner_interval: float
    memory_db_path: Path
    database_url: str
    daily_report_hour: int
    shop_knowledge_path: Path
    log_level: str
    roblox_cookie: str = ""

    @property
    def model_chain(self) -> tuple[str, ...]:
        """Primary model followed by unique fallback models."""
        seen: set[str] = set()
        chain: list[str] = []
        for model in (self.ai_model, *self.ai_fallback_models):
            if model and model not in seen:
                seen.add(model)
                chain.append(model)
        return tuple(chain)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        """Load settings from optional `.env` file and process environment."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        max_tokens = max(800, int(os.getenv("AI_MAX_TOKENS", "1200")))
        tg_admin_raw = os.getenv("TELEGRAM_ADMIN_ID", "").strip()
        tg_admin_id = int(tg_admin_raw) if tg_admin_raw.isdigit() else None

        raw_db_url = (
            os.getenv("DATABASE_URL", "").strip()
            or os.getenv("POSTGRES_URL", "").strip()
            or os.getenv("POSTGRESQL_URL", "").strip()
        )
        if raw_db_url.startswith("postgres://"):
            raw_db_url = "postgresql://" + raw_db_url[len("postgres://") :]
        daily_report_hour = int(os.getenv("DAILY_REPORT_HOUR", "21"))

        raw_db_path = os.getenv("MEMORY_DB_PATH", "").strip()
        if raw_db_path:
            db_path = Path(raw_db_path)
        elif os.name != "nt" and Path("/data").is_dir():
            db_path = Path("/data/memory.db")
        else:
            db_path = Path("data/memory.db")

        return cls(
            funpay_golden_key=os.getenv("FUNPAY_GOLDEN_KEY", "").strip(),
            funpay_proxy=os.getenv("FUNPAY_PROXY", "").strip() or None,
            dry_run=_parse_bool(os.getenv("DRY_RUN"), True),
            funpay_reply_prefix=os.getenv("FUNPAY_REPLY_PREFIX", "🤖 [AI-ассистент]").strip(),
            funpay_exception_users=tuple(
                dict.fromkeys(
                    u.lower()
                    for u in (
                        *_parse_csv(os.getenv("FUNPAY_EXCEPTION_USERS", "")),
                        *_parse_csv(os.getenv("FUNPAY_SPARRING_USERS", "")),
                    )
                )
            ),
            roblox_cookie=os.getenv("ROBLOX_COOKIE", "").strip(),
            telegram_bot_token=(
                os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
                or os.getenv("BOT_TOKEN", "").strip()
            ),
            telegram_admin_id=tg_admin_id,
            telegram_sim_delay_seconds=max(0.0, float(os.getenv("TELEGRAM_SIM_DELAY_SECONDS", "10"))),
            ai_base_url=os.getenv("AI_BASE_URL", "https://api.tokenrouter.com/v1").strip(),
            ai_api_key=os.getenv("AI_API_KEY", "").strip(),
            ai_model=os.getenv("AI_MODEL", "deepseek/deepseek-v4.1-flash-1214-free").strip(),
            ai_fallback_models=_parse_csv(
                os.getenv(
                    "AI_FALLBACK_MODELS",
                    "z-ai/glm-5.3-flash-free,deepseek/deepseek-v4.1-flash-1017-free",
                )
            ),
            ai_max_tokens=max_tokens,
            ai_temperature=float(os.getenv("AI_TEMPERATURE", "0.45")),
            ai_timeout_seconds=float(os.getenv("AI_TIMEOUT_SECONDS", "20")),
            debounce_seconds=max(0.5, float(os.getenv("DEBOUNCE_SECONDS", "3.5"))),
            short_term_history_limit=max(2, int(os.getenv("SHORT_TERM_HISTORY_LIMIT", "12"))),
            max_buyer_memories_in_context=max(1, int(os.getenv("MAX_BUYER_MEMORIES_IN_CONTEXT", "8"))),
            max_global_memories_in_context=max(0, int(os.getenv("MAX_GLOBAL_MEMORIES_IN_CONTEXT", "10"))),
            runner_interval=max(3.0, float(os.getenv("RUNNER_INTERVAL", "4.5"))),
            memory_db_path=db_path,
            database_url=raw_db_url,
            daily_report_hour=daily_report_hour,
            shop_knowledge_path=Path(os.getenv("SHOP_KNOWLEDGE_PATH", "knowledge/shop_info.md")),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        )
