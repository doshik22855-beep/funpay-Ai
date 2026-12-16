import asyncio
from pathlib import Path
from types import SimpleNamespace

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


def test_ignores_purchase_sellers_except_exception_user(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    try:
        runner = FunPayBotRunner(settings, FunPayAIAssistant(settings, store, _DummyAI()))  # type: ignore[arg-type]
        runner._ignored_seller_ids = {111, 222}
        runner._ignored_seller_usernames = {"otherseller", "spongeyupi"}

        # Normal purchase seller is ignored
        assert runner._is_ignored_purchase_seller(111, "OtherSeller") is True
        assert runner._is_exception_user(111, "OtherSeller") is False

        # Exception user spongeyupi is NOT ignored and receives calm normal AI replies
        assert runner._is_ignored_purchase_seller(222, "spongeyupi") is False
        assert runner._is_exception_user(222, "SpongeYupi") is True
    finally:
        store.close()


def test_skips_other_ai_bot_prefixed_messages(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)

    async def _run():
        runner = FunPayBotRunner(settings, FunPayAIAssistant(settings, store, _DummyAI()))  # type: ignore[arg-type]

        class _FakeStorage:
            async def is_message_sent_by_bot(self, msg_id: int) -> bool:
                return False

        fake_bot = SimpleNamespace(storage=_FakeStorage(), initialized=True, userid=999)
        fake_msg = SimpleNamespace(
            id=555,
            chat_id=12345,
            chat_name="users-1-2",
            chat_identifier=12345,
            sender_id=222,
            sender_username="spongeyupi",
            text="🤖 [AI-ассистент]\nПривет, что нужно?",
            image_url=None,
        )
        event = SimpleNamespace(message=fake_msg)
        await runner.on_new_message(event, fake_bot)  # type: ignore[arg-type]
        assert runner._batches == {}

    try:
        asyncio.run(_run())
    finally:
        store.close()


def test_blocks_funpay_system_notifications_and_auto_replies_to_5star_review(tmp_path: Path):
    from dataclasses import replace
    from funpaybotengine.types.enums import MessageType
    from src.bridge import FunPayTelegramBridge

    settings = replace(_make_settings(tmp_path), dry_run=False)
    store = MemoryStore(settings.memory_db_path)

    class _ReviewAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="Спасибо за 5 звёзд, обращайтесь ещё!", model="fake")

    async def _run():
        bridge = FunPayTelegramBridge(settings, store)
        runner = FunPayBotRunner(
            settings,
            FunPayAIAssistant(settings, store, _ReviewAI()),  # type: ignore[arg-type]
            bridge=bridge,
        )

        class _FakeStorage:
            async def is_message_sent_by_bot(self, msg_id: int) -> bool:
                return False

        reviewed: list[tuple[str, str, int]] = []

        async def _review(order_id: str, text: str, rating: int):
            reviewed.append((order_id, text, rating))
            return True

        fake_bot = SimpleNamespace(
            storage=_FakeStorage(),
            initialized=True,
            userid=999,
            review=_review,
        )

        # Even if tagged NON_SYSTEM, FunPay alert phrases or sender_username="FunPay" must be ignored
        alerts = [
            "Покупатель Durka2000 подтвердил успешное выполнение заказа #EZFUZM7B и отправил деньги продавцу NFDOJFDSFI.",
            "Покупатель Durka2000 написал отзыв к заказу #PX2JZ1EU.",
            "Продавец NFDOJFDSFI ответил на отзыв к заказу #PX2JZ1EU.",
        ]
        for idx, txt in enumerate(alerts, start=200):
            sys_msg = SimpleNamespace(
                id=idx,
                chat_id=777,
                chat_name="users-999-222",
                chat_identifier=777,
                sender_id=0,
                sender_username="FunPay",
                badge=SimpleNamespace(text="оповещение"),
                meta=SimpleNamespace(type=MessageType.NON_SYSTEM),
                text=txt,
                image_url=None,
            )
            await runner.on_new_message(SimpleNamespace(message=sys_msg), fake_bot)  # type: ignore[arg-type]
        assert runner._batches == {}

        # Positive 5-star review gets an automatic seller reply with rating=0
        async def _get_good_order():
            return SimpleNamespace(
                order_id="PX2JZ1EU",
                short_description="Сопровождение первоходы",
                review=SimpleNamespace(rating=5, text="Всё супер!", sender_username="Durka2000", reply=None),
            )

        await runner.on_new_review(SimpleNamespace(get_order_page=_get_good_order), fake_bot)  # type: ignore[arg-type]
        assert reviewed == [("PX2JZ1EU", "Спасибо за 5 звёзд, обращайтесь ещё!", 0)]

        # Negative 2-star review does NOT get an automated review reply
        async def _get_bad_order():
            return SimpleNamespace(
                order_id="BADORDER1",
                short_description="Товар",
                review=SimpleNamespace(rating=2, text="Не понравилось", sender_username="Angry", reply=None),
            )

        await runner.on_new_review(SimpleNamespace(get_order_page=_get_bad_order), fake_bot)  # type: ignore[arg-type]
        assert len(reviewed) == 1

    try:
        asyncio.run(_run())
    finally:
        store.close()


def test_silences_ai_when_owner_replies_on_site_or_via_telegram(tmp_path: Path):
    from src.bridge import FunPayTelegramBridge, get_chat_takeover_remaining

    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)

    class _CountingAI:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages, **kwargs):
            self.calls += 1
            return AIResponse(text="ответ от ии", model="fake")

    ai = _CountingAI()

    async def _run():
        bridge = FunPayTelegramBridge(settings, store)
        runner = FunPayBotRunner(
            settings,
            FunPayAIAssistant(settings, store, ai),  # type: ignore[arg-type]
            bridge=bridge,
        )
        runner._last_counterparties_sync = 9e18  # skip network counterparty fetch

        class _FakeStorage:
            async def is_message_sent_by_bot(self, msg_id: int) -> bool:
                return False

        async def _get_viewing(user_id: int):
            return None

        sent_to_fp: list[tuple[object, str]] = []

        async def _send_msg(chat_id, text=None, **kwargs):
            sent_to_fp.append((chat_id, text))
            return SimpleNamespace(id=9001)

        fake_bot = SimpleNamespace(
            storage=_FakeStorage(),
            initialized=True,
            userid=999,
            get_currently_viewing_offer=_get_viewing,
            send_message=_send_msg,
        )
        bridge.attach_funpay_bot(fake_bot)  # type: ignore[arg-type]

        # 1. Buyer sends a message -> batch timer starts
        buyer_msg = SimpleNamespace(
            id=101,
            chat_id=55555,
            chat_name="users-999-222",
            chat_identifier=55555,
            sender_id=222,
            sender_username="buyer1",
            text="ку, ты тут?",
            image_url=None,
        )
        await runner.on_new_message(SimpleNamespace(message=buyer_msg), fake_bot)  # type: ignore[arg-type]
        assert "55555" in runner._batches

        # 2. Owner replies directly on FunPay site BEFORE AI debounce finishes
        owner_msg = SimpleNamespace(
            id=102,
            chat_id=55555,
            chat_name="users-999-222",
            chat_identifier=55555,
            sender_id=999,
            sender_username="NFDOJFDSFI",
            text="да, я тут, ща всё выдам сам",
            image_url=None,
        )
        await runner.on_new_message(SimpleNamespace(message=owner_msg), fake_bot)  # type: ignore[arg-type]
        assert "55555" not in runner._batches
        assert get_chat_takeover_remaining(store, "55555") > 0

        # 3. Buyer writes again -> debounces and runs _flush_batch, but AI MUST NOT reply!
        buyer_msg2 = SimpleNamespace(
            id=103,
            chat_id=55555,
            chat_name="users-999-222",
            chat_identifier=55555,
            sender_id=222,
            sender_username="buyer1",
            text="хорошо, жду!",
            image_url=None,
        )
        await runner.on_new_message(SimpleNamespace(message=buyer_msg2), fake_bot)  # type: ignore[arg-type]
        batch = runner._batches.get("55555")
        if batch and batch.timer_task:
            await batch.timer_task
        assert ai.calls == 0

        # 4. Resuming AI or replying via Telegram updates takeover state cleanly
        bridge.set_chat_takeover("55555", False)
        assert get_chat_takeover_remaining(store, "55555") == 0.0

        await bridge.send_manual_reply("55555", "отвечаю с тг")
        assert sent_to_fp[-1] == (55555, "отвечаю с тг")
        assert get_chat_takeover_remaining(store, "55555") > 0

    try:
        asyncio.run(_run())
    finally:
        store.close()
