from pathlib import Path

from src.ai_client import AIResponse
from src.assistant import FunPayAIAssistant
from src.config import Settings
from src.funpay_runner import FunPayBotRunner
from src.memory_store import MemoryStore


class _DummyAI:
    async def complete(self, messages, **kwargs):
        return AIResponse(text="ок", model="fake")


def _make_settings(tmp_path: Path) -> Settings:
    knowledge = tmp_path / "shop.md"
    knowledge.write_text("Магазин", encoding="utf-8")
    return Settings(
        funpay_golden_key="k",
        funpay_proxy=None,
        dry_run=True,
        funpay_reply_prefix="🤖 [AI-ассистент]",
        funpay_sparring_users=("spongeyupi",),
        telegram_bot_token="",
        telegram_admin_id=None,
        telegram_sim_delay_seconds=0.0,
        ai_base_url="https://api.tokenrouter.com/v1",
        ai_api_key="sk-test",
        ai_model="deepseek/deepseek-v4.1-flash-1214-free",
        ai_fallback_models=(),
        ai_max_tokens=1200,
        ai_temperature=0.45,
        ai_timeout_seconds=45.0,
        debounce_seconds=1.0,
        short_term_history_limit=10,
        max_buyer_memories_in_context=5,
        max_global_memories_in_context=5,
        runner_interval=4.0,
        memory_db_path=tmp_path / "mem.db",
        shop_knowledge_path=knowledge,
        log_level="INFO",
    )


def test_ignores_purchase_sellers_except_sparring_user(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    try:
        runner = FunPayBotRunner(settings, FunPayAIAssistant(settings, store, _DummyAI()))  # type: ignore[arg-type]
        runner._ignored_seller_ids = {111, 222}
        runner._ignored_seller_usernames = {"otherseller", "spongeyupi"}

        # Normal purchase seller is ignored
        assert runner._is_ignored_purchase_seller(111, "OtherSeller") is True
        assert runner._is_sparring_user(111, "OtherSeller") is False

        # Exception user spongeyupi is NOT ignored and triggers sparring mode
        assert runner._is_ignored_purchase_seller(222, "spongeyupi") is False
        assert runner._is_sparring_user(222, "SpongeYupi") is True
    finally:
        store.close()
