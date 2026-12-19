import asyncio
from pathlib import Path

from src.ai_client import AIResponse
from src.assistant import FunPayAIAssistant
from src.config import Settings
from src.memory_store import MemoryStore


class _SeqFakeAIClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append(messages)
        return AIResponse(text=self._responses.pop(0), model="deepseek/deepseek-v4.1-flash-1214-free")


def _make_settings(tmp_path: Path) -> Settings:
    knowledge = tmp_path / "shop.md"
    knowledge.write_text("Продаём подписки PS Plus. Быстрая выдача.", encoding="utf-8")
    return Settings(
        funpay_golden_key="",
        funpay_proxy=None,
        dry_run=True,
        funpay_reply_prefix="🤖 [AI-ассистент]",
        funpay_exception_users=("spongeyupi",),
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
        database_url="",
        daily_report_hour=21,
        shop_knowledge_path=knowledge,
        log_level="INFO",
    )


def test_assistant_remembers_and_reuses_buyer_context(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    ai = _SeqFakeAIClient([
        "**Привет!** Конечно, подскажу по PS5.",
        '{"operations":[{"action":"add","scope":"buyer","target_id":null,"fact_key":"console","content":"Играет на PS5","tags":["ps5"],"importance":5}]}',
        "Да, эта подписка отлично подойдёт на твою PS5!",
        '{"operations":[]}',
    ])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]

    try:
        out1 = asyncio.run(
            assistant.handle_buyer_message(
                buyer_key="fp_user:777",
                chat_id="9001",
                buyer_name="Макс",
                user_text="Привет, я на PS5 играю, подписки есть?",
            )
        )
        assert "**" not in out1.reply_text
        assert len(out1.memory_updates) == 1

        out2 = asyncio.run(
            assistant.handle_buyer_message(
                buyer_key="fp_user:777",
                chat_id="9001",
                buyer_name="Макс",
                user_text="А на год подойдёт?",
            )
        )
        assert out2.recalled_buyer_count == 1
        second_system_prompt = ai.calls[2][0]["content"]
        assert "Играет на PS5" in second_system_prompt
    finally:
        store.close()


def test_assistant_loads_funpay_playbook_without_truncating_and_flags_scam_disputes(tmp_path: Path):
    settings = _make_settings(tmp_path)
    (tmp_path / "funpay_playbook.md").write_text(
        "Пункт 1.1: без ТГ и ДС. Арбитраж читает чат.",
        encoding="utf-8",
    )
    (tmp_path / "lots_catalog.md").write_text(
        "VIP Лот 1\n" + ("X" * 21000) + "\nХВОСТ_КАТАЛОГА_НА_МЕСТЕ",
        encoding="utf-8",
    )
    store = MemoryStore(settings.memory_db_path)
    ai = _SeqFakeAIClient([
        "Всё общение строго в чате FunPay, передал ситуацию продавцу NFDOJFDSFI.",
        '{"operations":[]}',
    ])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]

    try:
        out = asyncio.run(
            assistant.handle_buyer_message(
                buyer_key="fp_user:888",
                chat_id="9002",
                buyer_name="Шантажист",
                user_text="кинь тг или ставлю 1 звезда и пишу в поддержку про скам",
            )
        )
        sys_prompt = ai.calls[0][0]["content"]
        assert "Пункт 1.1: без ТГ и ДС" in sys_prompt
        assert "ХВОСТ_КАТАЛОГА_НА_МЕСТЕ" in sys_prompt
        assert "Арбитраж" in sys_prompt
        assert "эскроу" in sys_prompt.lower()
        assert out.needs_human is True

        # Deprecated memory cleanup removes poisoned shared-server records
        store.add_memory(scope="global", buyer_key=None, fact_key="old_vip", content="Сам сервер общий: другие арендаторы и почти пустой.")
        store.add_memory(scope="global", buyer_key=None, fact_key="good_tip", content="За 5★ отзыв +1 час.")
        assert store.purge_memories_by_substrings(("сервер общий", "другие арендаторы", "почти пустой")) == 1
        assert len(store.list_memories(scope="global")) == 1
    finally:
        store.close()
