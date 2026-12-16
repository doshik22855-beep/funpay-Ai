import asyncio
from pathlib import Path
from types import SimpleNamespace

from src.ai_client import AIResponse
from src.assistant import FunPayAIAssistant
from src.bridge import FunPayTelegramBridge
from src.config import Settings
from src.image_utils import bytes_to_data_url
from src.memory_store import MemoryStore
from src.telegram_bot import TelegramAssistantBot


class _CaptureAIClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append(messages)
        return AIResponse(text=self._responses.pop(0), model="deepseek/deepseek-v4.1-flash-1214-free")


class _FakeFpBot:
    def __init__(self) -> None:
        self.sent: list[tuple[int | str, str]] = []

    async def send_message(self, chat_id, text=None, **kwargs):
        self.sent.append((chat_id, text))
        return SimpleNamespace(id=1)


class _FakeTgMessage:
    def __init__(self, uid: int, text: str, reply_text: str | None = None, reply_caption: str | None = None) -> None:
        self.from_user = SimpleNamespace(id=uid, first_name="Owner", username="owner")
        self.chat = SimpleNamespace(id=uid)
        self.text = text
        self.reply_to_message = (
            SimpleNamespace(text=reply_text, caption=reply_caption)
            if (reply_text is not None or reply_caption is not None)
            else None
        )
        self.answers: list[str] = []

    async def answer(self, text: str, **kwargs) -> None:
        self.answers.append(text)


def _make_settings(tmp_path: Path) -> Settings:
    knowledge = tmp_path / "shop.md"
    knowledge.write_text("Продаём скрипты и помощь.", encoding="utf-8")
    return Settings(
        funpay_golden_key="abcdef123456mpxsd06",
        funpay_proxy=None,
        dry_run=False,
        funpay_reply_prefix="🤖 [AI-ассистент]",
        funpay_exception_users=("spongeyupi",),
        telegram_bot_token="123:TEST",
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


def test_bytes_to_data_url_detects_png_and_jpeg():
    url_png, ext_png = bytes_to_data_url(b"\x89PNG\r\n\x1a\n1234")
    assert ext_png == "png"
    assert url_png.startswith("data:image/png;base64,")

    url_jpg, ext_jpg = bytes_to_data_url(b"\xff\xd8\xff\xe01234")
    assert ext_jpg == "jpeg"
    assert url_jpg.startswith("data:image/jpeg;base64,")


def test_assistant_sends_multimodal_images_and_clean_memory(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    ai = _CaptureAIClient([
        "Вижу ошибку оплаты на скрине, попробуйте другой способ.",
        '{"operations":[]}',
    ])
    assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]

    try:
        out = asyncio.run(
            assistant.handle_buyer_message(
                buyer_key="fp_user:99",
                chat_id="555",
                buyer_name="Buyer99",
                user_text="",
                image_data_urls=["data:image/png;base64,AAAA"],
            )
        )
        assert "ошибку оплаты" in out.reply_text
        user_msg = ai.calls[0][-1]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][1]["type"] == "image_url"
        assert user_msg["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"
    finally:
        store.close()


def test_bridge_admin_bind_pause_and_reply_to_funpay(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    bridge = FunPayTelegramBridge(settings, store)
    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]

    try:
        assert bridge.bind_admin(777, "wrong") is False
        assert bridge.bind_admin(777, "mpxsd06") is True
        assert bridge.is_admin(777) is True
        assert bridge.is_admin(888) is False

        bridge.set_paused(True)
        assert bridge.paused is True

        tg_bot = TelegramAssistantBot(
            settings,
            FunPayAIAssistant(settings, store, _CaptureAIClient([])),  # type: ignore[arg-type]
            bridge=bridge,
        )
        msg = _FakeTgMessage(
            uid=777,
            text="Привет, я продавец, сейчас выдам!",
            reply_caption="💬 FunPay · Artem [FP#260569409]\n👤: скинул скрин",
        )
        handled = asyncio.run(tg_bot._try_forward_admin_reply(msg))  # type: ignore[arg-type]
        assert handled is True
        assert fp_bot.sent == [(260569409, "Привет, я продавец, сейчас выдам!")]
        assert "Отправлено в FunPay чат" in msg.answers[0]
    finally:
        store.close()


def test_daily_stats_and_report_formatting(tmp_path: Path):
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    try:
        store.add_message(buyer_key="fp_user:1", chat_id="c1", role="user", text="Сколько стоит?")
        store.add_message(buyer_key="fp_user:1", chat_id="c1", role="assistant", text="230 ₽")
        store.add_message(buyer_key="tg_sim:99", chat_id="tg", role="user", text="тест симулятора")
        store.add_memory(scope="buyer", buyer_key="fp_user:1", fact_key="server", content="Сервер 1")
        assert store.record_sale(
            order_id="ORD123",
            buyer_name="Buyer1",
            title="Telegram бот",
            total_value=230.24,
            currency="₽",
        )
        # Duplicate order_id is ignored
        assert not store.record_sale(
            order_id="ORD123",
            buyer_name="Buyer1",
            title="Telegram бот",
            total_value=230.24,
            currency="₽",
        )

        stats = store.get_period_stats(hours=24)
        assert stats.active_buyers == 1
        assert stats.buyer_messages == 1
        assert stats.ai_replies == 1
        assert stats.new_memories == 1
        assert stats.sales_count == 1
        assert stats.sales_totals["₽"] == 230.24

        bridge = FunPayTelegramBridge(settings, store)
        report = bridge.format_daily_report(hours=24)
        assert "Сводка FunPay за 24ч" in report
        assert "230.24 ₽" in report
        assert "SQLite" in report
    finally:
        store.close()


def test_deep_lot_sync_catalog_fallback_human_flag_and_raise(tmp_path: Path):
    from src.shop_sync import (
        LOTS_CATALOG_SETTING_KEY,
        LOTS_COUNT_SETTING_KEY,
        raise_profile_categories,
        sync_profile_lots,
    )

    class _FakeStorage:
        async def get_categories(self):
            return [
                SimpleNamespace(
                    id=10,
                    name="Minecraft",
                    subcategories=[SimpleNamespace(type="offer", id=101, name="Сопровождение")],
                )
            ]

        async def get_subcategory(self, otype, sub_id):
            return SimpleNamespace(type=otype, id=sub_id, name="Сопровождение")

    class _FakeRichFpBot:
        def __init__(self) -> None:
            self.initialized = True
            self.userid = 7662904
            self.username = "NFDOJFDSFI"
            self.storage = _FakeStorage()
            self.raised_cats: list[int] = []

        async def get_profile_page(self, uid: int):
            offer = SimpleNamespace(
                id=55511,
                title="Сопровождение на сервере",
                price=SimpleNamespace(value=150.0, character="₽", raw_source=""),
                auto_delivery=False,
            )
            return SimpleNamespace(offers={"offer": {101: [offer]}})

        async def get_offer_page(self, offer_id: int):
            return SimpleNamespace(
                auto_delivery=False,
                fields={
                    "Сервер": "Только для первоходов",
                    "Подробное описание": "Без VIP и бывалых, помощь новичкам.",
                },
            )

        async def raise_offers(self, cat_id: int):
            self.raised_cats.append(cat_id)

    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    fp_bot = _FakeRichFpBot()
    catalog_path = settings.shop_knowledge_path.parent / "lots_catalog.md"

    try:
        cnt = asyncio.run(sync_profile_lots(fp_bot, catalog_path, store=store))  # type: ignore[arg-type]
        assert cnt == 1
        md = catalog_path.read_text(encoding="utf-8")
        assert "Только для первоходов" in md
        assert "Без VIP и бывалых" in md
        assert store.get_setting(LOTS_CATALOG_SETTING_KEY) == md
        assert store.get_setting(LOTS_COUNT_SETTING_KEY) == "1"

        # Remove file to verify DB catalog fallback works for simulator & container restarts
        catalog_path.unlink()
        ai = _CaptureAIClient([
            "Нет, у меня только сервер для первоходов, для бывалых и VIP нет. Могу передать запрос продавцу.",
            '{"operations":[]}',
        ])
        assistant = FunPayAIAssistant(settings, store, ai)  # type: ignore[arg-type]
        out = asyncio.run(
            assistant.handle_buyer_message(
                buyer_key="fp_user:123",
                chat_id="999",
                buyer_name="Gamer",
                user_text="Сделай скидку, а для бывалых подойдёт?",
            )
        )
        assert out.needs_human is True
        sys_msg = ai.calls[0][0]["content"]
        assert "Только для первоходов" in sys_msg

        raised, skipped = asyncio.run(raise_profile_categories(fp_bot, store))  # type: ignore[arg-type]
        assert raised == ["Minecraft"]
        assert skipped == []
        assert fp_bot.raised_cats == [10]
    finally:
        store.close()


def test_exact_timing_raise_scheduler_lot_watcher_and_safe_tg_menu(tmp_path: Path):
    from aiogram.exceptions import TelegramBadRequest
    from src.shop_sync import (
        format_raise_schedule_lines,
        raise_profile_categories,
        sync_and_watch_lots,
    )

    class _FakeStorage:
        async def get_categories(self):
            return [
                SimpleNamespace(
                    id=20,
                    name="Rust",
                    subcategories=[SimpleNamespace(type="offer", id=201, name="Услуги")],
                )
            ]

        async def get_subcategory(self, otype, sub_id):
            return SimpleNamespace(type=otype, id=sub_id, name="Услуги")

    class _TimedFpBot:
        def __init__(self) -> None:
            self.initialized = True
            self.userid = 100
            self.username = "NFDOJFDSFI"
            self.storage = _FakeStorage()
            self.price = 150.0
            self.calls = 0

        async def get_profile_page(self, uid: int):
            offer = SimpleNamespace(
                id=777,
                title="Первоход сопровождение",
                price=SimpleNamespace(value=self.price, character="₽", raw_source=""),
                auto_delivery=False,
            )
            return SimpleNamespace(offers={"offer": {201: [offer]}})

        async def get_offer_page(self, offer_id: int):
            return SimpleNamespace(auto_delivery=False, fields={"Сервер": "Только первоходы"})

        async def raise_offers(self, cat_id: int):
            self.calls += 1
            return SimpleNamespace(error=False, msg="Поднято", wait=7200, unlock_at="")

    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    fp_bot = _TimedFpBot()
    catalog_path = settings.shop_knowledge_path.parent / "lots_catalog.md"

    try:
        cnt1, ch1 = asyncio.run(sync_and_watch_lots(fp_bot, catalog_path, store))  # type: ignore[arg-type]
        assert cnt1 == 1 and ch1 == []

        # Simulate price change -> watcher must report delta immediately
        fp_bot.price = 250.0
        cnt2, ch2 = asyncio.run(sync_and_watch_lots(fp_bot, catalog_path, store))  # type: ignore[arg-type]
        assert cnt2 == 1
        assert len(ch2) == 1 and "Обновлён лот" in ch2[0]

        # First due raise succeeds & schedules 7200s wait; immediate due_only retry skips!
        raised1, _ = asyncio.run(raise_profile_categories(fp_bot, store, due_only=True))  # type: ignore[arg-type]
        assert raised1 == ["Rust"]
        assert fp_bot.calls == 1

        raised2, skipped2 = asyncio.run(raise_profile_categories(fp_bot, store, due_only=True))  # type: ignore[arg-type]
        assert raised2 == []
        assert fp_bot.calls == 1
        assert any("Rust" in s for s in skipped2)
        sched_lines = format_raise_schedule_lines(store)
        assert any("Rust" in line and "через" in line for line in sched_lines)

        # Safe edit ignores `message is not modified` and handles nav:teach cleanly without bridge
        tg_bot = TelegramAssistantBot(settings, FunPayAIAssistant(settings, store, _CaptureAIClient([])))  # type: ignore[arg-type]
        edited: list[str] = []
        answered: list[str] = []

        class _NotModifiedMsg:
            text = "same"

            async def edit_text(self, text: str, **kwargs) -> None:
                if text.startswith("same"):
                    raise TelegramBadRequest(method=None, message="Bad Request: message is not modified")  # type: ignore[arg-type]
                edited.append(text)

            async def answer(self, text: str, **kwargs) -> None:
                answered.append(text)

        cb_not_mod = SimpleNamespace(
            from_user=SimpleNamespace(id=555, first_name="Vasya", username="v"),
            data="nav:teach",
            message=_NotModifiedMsg(),
            answer=lambda *a, **kw: asyncio.sleep(0),
        )
        asyncio.run(tg_bot._safe_edit(cb_not_mod, "same text"))  # type: ignore[arg-type]
        asyncio.run(tg_bot.on_callback(cb_not_mod))  # type: ignore[arg-type]
        assert any("[TEACH_PROMPT]" in t for t in edited)
    finally:
        store.close()


def test_warehouse_stock_add_low_stock_and_lot_post_message(tmp_path: Path):
    from src.shop_sync import find_low_stock_offers, sync_profile_lots

    class _FakeFields:
        def __init__(self, fd: dict[str, str]) -> None:
            self.fields_dict = fd

        def set_field(self, key: str, value: str) -> None:
            self.fields_dict[key] = value

    class _FakeStorage:
        async def get_categories(self):
            return [
                SimpleNamespace(
                    id=10,
                    name="Rust",
                    subcategories=[SimpleNamespace(type="offer", id=888, name="Прочее")],
                )
            ]

        async def get_subcategory(self, otype, sub_id):
            return SimpleNamespace(type=otype, id=sub_id, name="Прочее")

    class _StockFpBot:
        def __init__(self) -> None:
            self.initialized = True
            self.userid = 500
            self.username = "NFDOJFDSFI"
            self.storage = _FakeStorage()
            self.fields_map: dict[int, _FakeFields] = {
                9001: _FakeFields({
                    "fields[summary][ru]": "Twitch Drops Rust",
                    "price": "15",
                    "auto_delivery": "on",
                    "active": "on",
                    "amount": "1",
                    "secrets": "acc1:pass1",
                })
            }

        async def get_profile_page(self, uid: int):
            offer = SimpleNamespace(
                id=9001,
                title="Twitch Drops Rust",
                price=SimpleNamespace(value=15.0, character="₽", raw_source=""),
                auto_delivery=True,
            )
            return SimpleNamespace(offers={"offer": {888: [offer]}})

        async def get_offer_page(self, offer_id: int):
            return SimpleNamespace(auto_delivery=True, fields={"Тип": "Гайды"})

        async def get_offer_fields(self, sub_type, sub_id: int, offer_id: int):
            return self.fields_map[offer_id]

        async def save_offer_fields(self, fields):
            return True

    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.memory_db_path)
    fp_bot = _StockFpBot()
    bridge = FunPayTelegramBridge(settings, store)
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]

    try:
        cnt = asyncio.run(sync_profile_lots(fp_bot, settings.shop_knowledge_path.parent / "lots_catalog.md", store=store))  # type: ignore[arg-type]
        assert cnt == 1
        assert len(bridge.get_lots_index()) == 1

        # 1 item left <= threshold 2 -> detected as low stock
        low = asyncio.run(find_low_stock_offers(fp_bot, store, threshold=2))  # type: ignore[arg-type]
        assert len(low) == 1 and low[0].offer_id == 9001

        assert bridge.bind_admin(777, "mpxsd06") is True
        tg_bot = TelegramAssistantBot(
            settings,
            FunPayAIAssistant(settings, store, _CaptureAIClient([])),  # type: ignore[arg-type]
            bridge=bridge,
        )

        # Admin replies to [STOCK_ADD#888#9001] -> appends 2 more items
        msg_stock = _FakeTgMessage(
            uid=777,
            text="acc2:pass2\nacc3:pass3",
            reply_text="Пополнение [STOCK_ADD#888#9001]",
        )
        handled1 = asyncio.run(tg_bot._try_forward_admin_reply(msg_stock))  # type: ignore[arg-type]
        assert handled1 is True
        assert "Загрузил +2 шт." in msg_stock.answers[0]
        assert len(fp_bot.fields_map[9001].fields_dict["secrets"].splitlines()) == 3
        assert fp_bot.fields_map[9001].fields_dict["amount"] == "3"

        # Now 3 items > threshold 2 -> low stock list is clear
        low_after = asyncio.run(find_low_stock_offers(fp_bot, store, threshold=2))  # type: ignore[arg-type]
        assert low_after == []

        # Admin sets custom post-sale instruction via [LOT_POSTMSG#9001#888]
        msg_post = _FakeTgMessage(
            uid=777,
            text="Привяжите Twitch в настройках Rust и нажмите Check for Missing Drops!",
            reply_text="Авто-инструкция [LOT_POSTMSG#9001#888]",
        )
        handled2 = asyncio.run(tg_bot._try_forward_admin_reply(msg_post))  # type: ignore[arg-type]
        assert handled2 is True
        matched = bridge.find_offer_by_title("Twitch Drops Rust", sub_id=888)
        assert matched is not None and matched["offer_id"] == 9001
        assert "Check for Missing Drops" in bridge.get_lot_post_message(9001)

        # Infinite stock mode refills missing items back up to target_count
        bridge.set_infinite_stock(9001, True)
        assert bridge.is_infinite_stock(9001) is True
        refilled = asyncio.run(bridge.auto_refill_offer_if_needed(888, 9001, target_count=10))
        assert refilled is not None and len(refilled.secret_lines) == 10
        assert fp_bot.fields_map[9001].fields_dict["amount"] == "10"
    finally:
        store.close()
