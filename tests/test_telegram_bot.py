import asyncio
from pathlib import Path
from types import SimpleNamespace

from src.ai_client import AIResponse
from src.assistant import FunPayAIAssistant
from src.config import Settings
from src.memory_store import MemoryStore
from src.telegram_bot import TelegramAssistantBot


class _FakeAIClient:
    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self._responses = list(responses)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        text, reasoning = self._responses.pop(0)
        return AIResponse(
            text=text,
            model="deepseek/deepseek-v4.1-flash-1214-free",
            reasoning=reasoning,
        )


class _FakeTgBot:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.actions: list[tuple[int, str]] = []

    async def send_chat_action(self, chat_id: int, action) -> None:
        self.actions.append((chat_id, str(action)))

    async def send_message(self, chat_id: int, text: str, **kwargs) -> None:
        self.sent.append((chat_id, text))


def _make_settings(tmp_path: Path) -> Settings:
    knowledge = tmp_path / "shop.md"
    knowledge.write_text("Продаём скрипты и ботов под заказ.", encoding="utf-8")
    return Settings(
        funpay_golden_key="",
        funpay_proxy=None,
        dry_run=True,
        funpay_reply_prefix="🤖 [AI-ассистент]",
        funpay_exception_users=("spongeyupi",),
        telegram_bot_token="123:TEST",
        telegram_admin_id=None,
        telegram_sim_delay_seconds=0.0,
        ai_base_url="https://api.tokenrouter.com/v1",
        ai_api_key="sk-test",
        ai_model="deepseek/deepseek-v4.1-flash-1214-free",
        ai_fallback_models=("z-ai/glm-5.3-flash-free",),
        ai_max_tokens=1200,
        ai_temperature=0.45,
        ai_timeout_seconds=45.0,
        debounce_seconds=0.1,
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


def test_tg_state_persistence_and_keyboards(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    try:
        st = store.get_tg_state(42, default_model=settings.ai_model, default_sim_delay=10.0)
        assert st.mode == "gpt"
        assert st.model == settings.ai_model
        assert st.sim_delay_seconds == 10.0

        st2 = store.upsert_tg_state(42, mode="funpay", sim_delay_seconds=2.0, show_thinking=False)
        assert st2.mode == "funpay"
        assert st2.sim_delay_seconds == 2.0
        assert st2.show_thinking is False

        tg_bot = TelegramAssistantBot(settings, FunPayAIAssistant(settings, store, _FakeAIClient([])))  # type: ignore[arg-type]
        kb = tg_bot._build_mode_keyboard(st2.mode, st2.sim_delay_seconds, st2.show_thinking)
        flat_texts = [btn.text for row in kb.inline_keyboard for btn in row]
        assert any("FunPay-симулятор" in t and "✅" in t for t in flat_texts)
        assert any("Задержка FP: 2с" in t for t in flat_texts)
    finally:
        store.close()


def test_tg_funpay_simulator_end_to_end_single_loop(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    ai = _FakeAIClient([
        ("Привет! Расскажи задачу по Telegram-боту — оценю сроки.", "Думаю про договорную цену."),
        ('{"operations":[{"action":"add","scope":"buyer","target_id":null,"fact_key":"task","content":"Интересует Telegram-бот","tags":["telegram"],"importance":4}]}', ""),
    ])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]
    tg_bot = TelegramAssistantBot(settings, assistant)
    fake_bot = _FakeTgBot()

    async def _run():
        store.upsert_tg_state(1001, mode="funpay", sim_delay_seconds=0.0, show_thinking=True)
        msg = SimpleNamespace(
            from_user=SimpleNamespace(id=1001, first_name="SinisterPSL", username="sinister"),
            chat=SimpleNamespace(id=1001),
            text="привет, нужен бот в тг",
        )
        await tg_bot.on_text_message(msg, fake_bot)  # type: ignore[arg-type]
        batch = tg_bot._sim_batches.get(1001)
        if batch and batch.timer_task:
            await batch.timer_task

    try:
        asyncio.run(_run())
        assert len(fake_bot.sent) == 1
        sent_text = fake_bot.sent[0][1]
        assert "[AI-ассистент]" in sent_text
        assert "Мысли:" in sent_text
        assert "Память обновилась:" in sent_text
        assert len(store.list_memories(scope="buyer", buyer_key="tg_sim:1001")) == 1
    finally:
        store.close()


def test_tg_teach_rule_via_reply_is_always_recalled(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    ai = _FakeAIClient([])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]
    tg_bot = TelegramAssistantBot(settings, assistant)

    replies: list[str] = []

    class _TeachMsg:
        def __init__(self, text: str, reply_text: str) -> None:
            self.from_user = SimpleNamespace(id=1001, first_name="Owner", username="owner")
            self.chat = SimpleNamespace(id=1001)
            self.text = text
            self.reply_to_message = SimpleNamespace(text=reply_text, caption=None)

        async def answer(self, text: str, **kwargs) -> None:
            replies.append(text)

    try:
        msg = _TeachMsg(
            text="Бонус за отзыв +10% к заказу",
            reply_text="🎓 Обучение ИИ под ваш магазин [TEACH_PROMPT]",
        )
        handled = asyncio.run(tg_bot._try_forward_admin_reply(msg))  # type: ignore[arg-type]
        assert handled is True
        assert "Обучил!" in replies[0]

        recalled = assistant.memory.retrieve(
            buyer_key="fp_user:55",
            query_text="привет, сколько стоит?",
        )
        assert any("Бонус за отзыв" in m.content for m in recalled.global_memories)
    finally:
        store.close()


def test_tg_quick_reply_keyboard_and_inline_rule_delete(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    ai = _FakeAIClient([])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]
    tg_bot = TelegramAssistantBot(settings, assistant)
    fake_bot = _FakeTgBot()

    replies: list[tuple[str, object]] = []
    edits: list[tuple[str, object]] = []
    cb_alerts: list[str] = []

    class _QuickMsg:
        def __init__(self, text: str) -> None:
            self.from_user = SimpleNamespace(id=202, first_name="Vasya", username="vasya")
            self.chat = SimpleNamespace(id=202)
            self.text = text
            self.reply_to_message = None

        async def answer(self, text: str, **kwargs) -> None:
            replies.append((text, kwargs.get("reply_markup")))

    class _FakeCbMsg:
        async def edit_text(self, text: str, **kwargs) -> None:
            edits.append((text, kwargs.get("reply_markup")))

        async def answer(self, text: str, **kwargs) -> None:
            replies.append((text, kwargs.get("reply_markup")))

    class _FakeCallback:
        def __init__(self, uid: int, data: str) -> None:
            self.from_user = SimpleNamespace(id=uid, first_name="Vasya", username="vasya")
            self.data = data
            self.message = _FakeCbMsg()

        async def answer(self, text: str = "", **kwargs) -> None:
            cb_alerts.append(text)

    try:
        main_kb = tg_bot._build_main_reply_keyboard()
        btn_texts = [b.text for row in main_kb.keyboard for b in row]
        assert len(btn_texts) == 4
        assert "🛒 Пульт FunPay" in btn_texts
        assert "🤖 ИИ и правила" in btn_texts
        assert "📜 Правила" in btn_texts

        home_kb = tg_bot._build_home_keyboard()
        home_texts = [b.text for row in home_kb.inline_keyboard for b in row]
        assert home_texts == ["🛒 Магазин FunPay", "📦 Склад выдачи", "🤖 ИИ и настройки", "📊 Сводка 24ч"]

        asyncio.run(tg_bot.on_callback(_FakeCallback(202, "nav:ai")))  # type: ignore[arg-type]
        assert any("ИИ и настройки" in t for t, _ in edits)

        rec = tg_bot._save_owner_rule("Не давай скидку без согласования")
        rules_kb = tg_bot._build_rules_keyboard()
        assert any(
            btn.callback_data == f"rule_del:{rec.id}"
            for row in rules_kb.inline_keyboard
            for btn in row
        )

        asyncio.run(tg_bot.on_text_message(_QuickMsg("📜 Правила"), fake_bot))  # type: ignore[arg-type]
        assert len(ai.calls) == 0
        assert any("Правила, которым вы обучили ИИ" in t for t, _ in replies)

        asyncio.run(tg_bot.on_callback(_FakeCallback(202, f"rule_del:{rec.id}")))  # type: ignore[arg-type]
        assert store.get_memory(rec.id) is None
        assert any("удалено" in a for a in cb_alerts)
        assert any("пока правил нет" in t for t, _ in edits)
    finally:
        store.close()
