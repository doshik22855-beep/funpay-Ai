"""Tests for Roblox VIP auto-rental engine, review bonus, timers, and username parser."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from src.config import Settings
from src.memory_store import MemoryStore
from src.roblox_vip import (
    RobloxActionResult,
    RobloxClient,
    RobloxUser,
    RobloxVipService,
    extract_roblox_username_candidates,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        funpay_golden_key="test",
        funpay_proxy=None,
        dry_run=True,
        funpay_reply_prefix="🤖 [AI]",
        funpay_exception_users=(),
        telegram_bot_token="",
        telegram_admin_id=123,
        telegram_sim_delay_seconds=0.0,
        ai_base_url="http://localhost",
        ai_api_key="test",
        ai_model="test",
        ai_fallback_models=(),
        ai_max_tokens=900,
        ai_temperature=0.3,
        ai_timeout_seconds=10.0,
        debounce_seconds=1.0,
        short_term_history_limit=10,
        max_buyer_memories_in_context=6,
        max_global_memories_in_context=6,
        runner_interval=3.0,
        memory_db_path=tmp_path / "vip_test.db",
        database_url="",
        daily_report_hour=21,
        shop_knowledge_path=tmp_path / "shop.md",
        log_level="INFO",
    )


class _StubRobloxClient(RobloxClient):
    def __init__(self, *, captcha_on_friend: bool = False) -> None:
        super().__init__()
        self.captcha_on_friend = captcha_on_friend
        self.granted_friends: list[int] = []
        self.revoked_friends: list[int] = []
        self.whitelist_ops: list[tuple[int, int, bool]] = []

    async def resolve_from_message(self, text: str) -> RobloxUser | None:
        for cand in extract_roblox_username_candidates(text):
            if cand.lower() in {"doshik_228", "pro_gamer77", "macro_king"}:
                return RobloxUser(user_id=9001, username=cand, display_name=cand)
        return None

    async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
        if cookie == "good_cookie":
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")
        return None

    async def grant_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
        if self.captcha_on_friend:
            return RobloxActionResult(
                ok=False,
                action="friend_request",
                detail="Roblox запросил капчу/подтверждение — добавьте игрока вручную",
                needs_manual=True,
                captcha_required=True,
            )
        self.granted_friends.append(target_user_id)
        return RobloxActionResult(ok=True, action="friend_accepted", detail="Принята заявка")

    async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
        self.revoked_friends.append(target_user_id)
        return RobloxActionResult(ok=True, action="evicted_and_unfriended", detail="Кикнут и удалён из друзей")

    async def update_whitelist(
        self,
        cookie: str,
        vip_server_id: int,
        target_user_id: int,
        *,
        allow: bool,
    ) -> RobloxActionResult:
        self.whitelist_ops.append((vip_server_id, target_user_id, allow))
        return RobloxActionResult(ok=True, action="whitelist", detail="OK")


def test_extract_roblox_username_candidates() -> None:
    assert extract_roblox_username_candidates("привет мой ник @Doshik_228 зашёл") == ["Doshik_228"]
    cands = extract_roblox_username_candidates("ник: Pro_Gamer77 ссылка https://www.roblox.com/share?code=abc123")
    assert cands[0] == "Pro_Gamer77"
    assert "share" not in cands
    assert "roblox" not in cands


def test_link_sale_and_review_bonus(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip.db")
    srv = store.create_or_update_vip_server(
        name="Blox Fruits VIP",
        invite_link="https://www.roblox.com/share?code=test123",
        access_mode="link",
    )
    store.set_vip_offer_rule(
        84725082,
        server_id=srv.id,
        duration_hours=720.0,
        offer_title="Blox Fruits 30 дней",
        access_mode="link",
    )
    svc = RobloxVipService(_make_settings(tmp_path), store, client=_StubRobloxClient())

    async def _run() -> None:
        sale = await svc.handle_new_sale(
            order_id="ORD100",
            offer_id=84725082,
            buyer_name="BuyerA",
            buyer_chat_id="777",
        )
        assert sale is not None
        assert "https://www.roblox.com/share?code=test123" in sale["buyer_message"]
        assert "+1 ч." in sale["buyer_message"]
        rental = sale["rental"]
        assert rental.status == "active"
        assert rental.expires_at is not None

        no_bonus = await svc.process_review_bonus(order_id="ORD100", rating=3)
        assert no_bonus is None
        no_bonus4 = await svc.process_review_bonus(order_id="ORD100", rating=4)
        assert no_bonus4 is None

        old_exp = rental.expires_at
        bonus = await svc.process_review_bonus(order_id="ORD100", rating=5)
        assert bonus is not None
        assert bonus["rental"].review_bonus_granted is True
        assert bonus["rental"].expires_at >= old_exp + 3599

        dup = await svc.process_review_bonus(order_id="ORD100", rating=5)
        assert dup is None

    asyncio.run(_run())
    store.close()


def test_friend_nick_flow_and_expiry_kick(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip2.db")
    srv = store.create_or_update_vip_server(name="Bee Swarm VIP", access_mode="friend")
    store.set_vip_offer_rule(999111, server_id=srv.id, duration_hours=1.0, offer_title="BSS 1 час", access_mode="friend")
    stub = _StubRobloxClient(captcha_on_friend=False)
    svc = RobloxVipService(_make_settings(tmp_path), store, client=stub)
    svc.set_cookie("good_cookie")

    async def _run() -> None:
        sale = await svc.handle_new_sale(
            order_id="ORD200",
            offer_id=999111,
            buyer_name="MacroGuy",
            buyer_chat_id="888",
        )
        assert sale is not None
        assert sale["rental"].status == "waiting_nick"
        assert "TwinVipHost" in sale["buyer_message"]

        bad_q = await svc.process_buyer_nick_message(chat_id="888", text="привет куда писать?")
        assert bad_q is not None
        assert "Жду ваш точный" in bad_q["buyer_message"]

        bad_nick = await svc.process_buyer_nick_message(chat_id="888", text="NoSuchRobloxUser999")
        assert bad_nick is not None
        assert "Не нашёл" in bad_nick["buyer_message"]

        good = await svc.process_buyer_nick_message(chat_id="888", text="мой ник @Doshik_228")
        assert good is not None
        assert good["needs_manual"] is False
        assert good["rental"].status == "active"
        assert stub.granted_friends == [9001]

        store.update_vip_rental(good["rental"].id, expires_at=time.time() - 10)
        _, to_expire = await svc.find_due_events()
        assert len(to_expire) == 1
        r, s = to_expire[0]
        rev = await svc.revoke_rental_access(r, s)
        assert rev.ok is True
        assert stub.revoked_friends == [9001]

    asyncio.run(_run())
    store.close()


def test_friend_captcha_falls_back_to_manual_confirm(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip3.db")
    srv = store.create_or_update_vip_server(name="Blox Fruits VIP", access_mode="friend")
    store.set_vip_offer_rule(555000, server_id=srv.id, duration_hours=3.0, access_mode="friend")
    stub = _StubRobloxClient(captcha_on_friend=True)
    svc = RobloxVipService(_make_settings(tmp_path), store, client=stub)

    async def _run() -> None:
        await svc.handle_new_sale(
            order_id="ORD300",
            offer_id=555000,
            buyer_name="BuyerC",
            buyer_chat_id="999",
        )
        res = await svc.process_buyer_nick_message(chat_id="999", text="Pro_Gamer77")
        assert res is not None
        assert res["needs_manual"] is True
        assert res["rental"].status == "pending_manual"
        assert "[VIP_RENTAL#" in res["admin_notice"]

        confirmed, _, buyer_msg = await svc.confirm_manual_grant(res["rental"].id)
        assert confirmed is not None
        assert confirmed.status == "active"
        assert confirmed.expires_at is not None
        assert "Доступ к VIP-серверу" in buyer_msg

    asyncio.run(_run())
    store.close()


def test_real_client_revoke_friend_evicts_and_unfriends() -> None:
    calls: list[tuple[str, str]] = []

    class _MockEvictClient(RobloxClient):
        async def _authed_request(self, method: str, url: str, cookie: str, *, json_body=None):
            calls.append((method, url))
            return 200, {}, "{}", False

    async def _run() -> None:
        client = _MockEvictClient()
        res = await client.revoke_friend("cookie123", 777888)
        assert res.ok is True
        assert res.action == "evicted_and_unfriended"
        assert any("block-user" in u for _, u in calls)
        assert any("unblock-user" in u for _, u in calls)
        assert any("unfriend" in u for _, u in calls)

    asyncio.run(_run())


def test_quantity_multiplier_and_post_expiry_review_bonus(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip5.db")
    srv = store.create_or_update_vip_server(name="Steal a Brainrot", access_mode="friend")
    store.set_vip_offer_rule(777111, server_id=srv.id, duration_hours=1.0, offer_title="VIP 1 час", access_mode="friend")
    stub = _StubRobloxClient(captcha_on_friend=False)
    svc = RobloxVipService(_make_settings(tmp_path), store, client=stub)
    svc.set_cookie("good_cookie")

    async def _run() -> None:
        sale = await svc.handle_new_sale(
            order_id="ORD_QTY3",
            offer_id=777111,
            buyer_name="BrainrotBuyer",
            buyer_chat_id="555",
            quantity=3,
        )
        assert sale is not None
        assert sale["rental"].duration_hours == 3.0
        assert "3 ч." in sale["buyer_message"]

        q = await svc.process_buyer_nick_message(chat_id="555", text="а мне 11 лет, сработает?")
        assert q is not None
        assert "любого возраста" in q["buyer_message"]

        good = await svc.process_buyer_nick_message(chat_id="555", text="@Doshik_228")
        assert good is not None and good["rental"].status == "active"
        assert abs((good["rental"].expires_at - good["rental"].started_at) - 3 * 3600) < 5

        store.update_vip_rental(good["rental"].id, status="expired", expires_at=time.time() - 30)
        bonus = await svc.process_review_bonus(order_id="ORD_QTY3", rating=5)
        assert bonus is not None
        assert bonus["rental"].status == "active"
        assert bonus["rental"].expires_at > time.time() + 3500
        assert stub.granted_friends.count(9001) == 2

        # Old >24h expired rental does not re-open indefinitely
        sale_old = await svc.handle_new_sale(
            order_id="ORD_OLD",
            offer_id=777111,
            buyer_name="OldBuyer",
            buyer_chat_id="556",
        )
        assert sale_old is not None
        store.update_vip_rental(
            sale_old["rental"].id,
            status="expired",
            started_at=time.time() - 48 * 3600,
            expires_at=time.time() - 47 * 3600,
        )
        old_bonus = await svc.process_review_bonus(order_id="ORD_OLD", rating=5)
        assert old_bonus is not None and old_bonus["bonus_hours"] == 0.0
        assert store.get_vip_rental_by_order("ORD_OLD").status == "expired"

    asyncio.run(_run())
    store.close()


def test_auto_bind_offers_from_index(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip4.db")
    srv_bf = store.create_or_update_vip_server(name="[UPD 25] 🍎 Blox Fruits", invite_link="https://rbx.test/bf")
    srv_fisch = store.create_or_update_vip_server(name="[🎄] Fisch", invite_link="https://rbx.test/fisch")
    srv_yba = store.create_or_update_vip_server(name="Your Bizarre Adventure", invite_link="https://rbx.test/yba")
    svc = RobloxVipService(_make_settings(tmp_path), store, client=_StubRobloxClient())
    svc.set_cookie("good_cookie")

    lots = [
        {"offer_id": 101, "title": "🎮 VIP Blox Fruits | ⏱ 1 ЧАС", "sub_name": "Roblox / Blox Fruits"},
        {"offer_id": 102, "title": "🎮 VIP Blox Fruits | ⏱ 3 ЧАСА", "sub_name": "Roblox / Blox Fruits"},
        {"offer_id": 103, "title": "🎮 VIP Fisch | ⏱ 24 ЧАСА", "sub_name": "Roblox / Fisch"},
        {"offer_id": 105, "title": "🎮 VIP YBA | ⏱ 1 ЧАС", "sub_name": "Roblox / YBA"},
        {"offer_id": 104, "title": "Гайд по FPS Roblox", "sub_name": "Roblox / Прочее"},
    ]
    count = svc.auto_bind_offers_from_index(lots)
    assert count == 4

    r1 = store.get_vip_offer_rule(101)
    assert r1 is not None and r1.server_id == srv_bf.id and r1.duration_hours == 1.0 and r1.access_mode == "link"
    r2 = store.get_vip_offer_rule(102)
    assert r2 is not None and r2.server_id == srv_bf.id and r2.duration_hours == 3.0 and r2.access_mode == "link"
    r3 = store.get_vip_offer_rule(103)
    assert r3 is not None and r3.server_id == srv_fisch.id and r3.duration_hours == 24.0 and r3.access_mode == "link"
    r5 = store.get_vip_offer_rule(105)
    assert r5 is not None and r5.server_id == srv_yba.id and r5.duration_hours == 1.0 and r5.access_mode == "link"
    assert store.get_vip_offer_rule(104) is None
    store.close()


def test_sync_servers_from_lots_index(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "vip6.db")
    svc = RobloxVipService(_make_settings(tmp_path), store, client=_StubRobloxClient())
    svc.set_cookie("good_cookie")

    lots = [
        {"offer_id": 201, "title": "🎮 VIP Steal a Brainrot | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ", "sub_name": "Roblox / Steal a Brainrot"},
        {"offer_id": 202, "title": "🎮 VIP Steal a Brainrot | ⏱ 3 ЧАСА | ⚡ АВТО +1Ч ЗА ОТЗЫВ", "sub_name": "Roblox / Steal a Brainrot"},
        {"offer_id": 203, "title": "🎮 VIP Escape Tsunami for Brainrots | ⏱ 24 ЧАСА (1 ДЕНЬ) | ⚡ АВТО +1Ч ЗА ОТЗЫВ", "sub_name": "Roblox / Escape Tsunami for Brainrots"},
        {"offer_id": 204, "title": "🧩 Шпаргалка Roblox Studio", "sub_name": "Roblox / Прочее"},
    ]
    created, bound = svc.sync_servers_from_lots_index(lots)
    assert created == 2
    assert bound == 3
    r3 = store.get_vip_offer_rule(203)
    assert r3 is not None and r3.duration_hours == 24.0 and r3.access_mode == "link"
    store.close()


def test_full_runner_e2e_vip_friend_kick_and_review_bonus(tmp_path: Path) -> None:
    """Full pipeline: FunPay NewSale -> Buyer sends nick -> Roblox accept friend -> Expiry kick (block+unblock+unfriend) -> 5-star review +1h re-grant."""
    from types import SimpleNamespace
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner

    base = _make_settings(tmp_path)
    settings = Settings(
        **{**base.__dict__, "dry_run": False, "debounce_seconds": 0.05}
    )
    store = MemoryStore(settings.memory_db_path)

    class _FakeAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="Спасибо за отзыв и заказ!", model="fake")

    roblox_calls: list[tuple[str, str]] = []
    sent_fp_messages: list[tuple[object, str]] = []
    sent_fp_reviews: list[tuple[str, str]] = []

    class _FullMockRobloxClient(RobloxClient):
        def __init__(self) -> None:
            super().__init__()
            self.friend_state = "RequestReceived"

        async def resolve_from_message(self, text: str) -> RobloxUser | None:
            if "doshik_228" in text.lower():
                return RobloxUser(user_id=9001, username="Doshik_228", display_name="Doshik")
            return None

        async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")

        async def get_friendship_status(self, cookie: str, my_user_id: int, target_user_id: int) -> str | None:
            return self.friend_state

        async def _authed_request(self, method: str, url: str, cookie: str, *, json_body=None):
            roblox_calls.append((method, url))
            if "accept-friend-request" in url or "request-friendship" in url:
                self.friend_state = "Friends"
            elif "unfriend" in url:
                self.friend_state = "NotFriends"
            return 200, {}, "{}", False

    assistant = FunPayAIAssistant(settings, store, _FakeAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_FullMockRobloxClient())
    bridge.vip.set_cookie("good_cookie")

    srv = store.create_or_update_vip_server(name="Blox Fruits", access_mode="friend")
    store.set_vip_offer_rule(
        85476001,
        server_id=srv.id,
        duration_hours=1.0,
        offer_title="🎮 VIP Blox Fruits | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
        access_mode="friend",
    )

    class _FakeStorage:
        def __init__(self) -> None:
            self._bot_msgs: set[int] = set()

        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return msg_id in self._bot_msgs

    storage = _FakeStorage()

    class _FakeFpBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"

        def __init__(self) -> None:
            self.storage = storage

        async def send_message(self, chat_id, text: str):
            sent_fp_messages.append((chat_id, text))
            return SimpleNamespace(id=999000 + len(sent_fp_messages))

        async def get_offers(self, *args, **kwargs):
            return []

        async def review(self, order_id: str, text: str, rating: int = 0):
            sent_fp_reviews.append((order_id, text))

    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)
    runner._last_counterparties_sync = time.time() + 9999

    async def _run() -> None:
        # 1. Sale arrives (qty=2 -> 2h)
        order_page_sale = SimpleNamespace(
            chat=SimpleNamespace(id=444555),
            delivered_goods=None,
            order_subcategory_id=1155,
            amount=2,
            short_description="🎮 VIP Blox Fruits | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
        )
        sale_event = SimpleNamespace(
            get_order_preview=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    id="ORD_E2E_1",
                    counterparty=SimpleNamespace(id=3001, username="BuyerOne"),
                    title="🎮 VIP Blox Fruits | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
                    total=SimpleNamespace(value=2.0, character="₽"),
                ),
            ),
            get_order_page=lambda: asyncio.sleep(0, result=order_page_sale),
        )
        await runner.on_new_sale(sale_event, fp_bot)  # type: ignore[arg-type]
        assert any("напишите в этот чат" in t.lower() and "TwinVipHost" in t for _, t in sent_fp_messages)
        rental = store.get_vip_rental_by_order("ORD_E2E_1")
        assert rental is not None and rental.status == "waiting_nick" and rental.duration_hours == 2.0

        # 2. Buyer writes their Roblox nick in chat -> bot accepts friend request & starts 2h timer
        buyer_msg_ev = SimpleNamespace(
            message=SimpleNamespace(
                id=70001,
                chat_id=444555,
                chat_identifier=444555,
                chat_name="users-999-3001",
                sender_id=3001,
                sender_username="BuyerOne",
                text="вот мой ник @Doshik_228 заявку кинул",
                image_url=None,
            )
        )
        await runner.on_new_message(buyer_msg_ev, fp_bot)  # type: ignore[arg-type]
        await asyncio.sleep(0.15)
        rental_active = store.get_vip_rental_by_order("ORD_E2E_1")
        assert rental_active is not None and rental_active.status == "active"
        assert rental_active.roblox_username == "Doshik_228"
        assert any("accept-friend-request" in u for _, u in roblox_calls)
        assert any("запущена на 2 ч." in t for _, t in sent_fp_messages)

        # 3. Time expires -> bot evicts via block+unblock and unfriends
        store.update_vip_rental(rental_active.id, expires_at=time.time() - 5)
        _, to_expire = await bridge.vip.find_due_events()
        assert len(to_expire) == 1
        rev_res = await bridge.vip.revoke_rental_access(*to_expire[0])
        assert rev_res.ok is True
        store.update_vip_rental(rental_active.id, status="expired")
        assert any("block-user" in u for _, u in roblox_calls)
        assert any("unblock-user" in u for _, u in roblox_calls)
        assert any("unfriend" in u for _, u in roblox_calls)

        # 4. Buyer leaves a 5-star review -> bot replies to review, gives +1h bonus, re-sends friend request!
        rev_calls_before = len(roblox_calls)
        review_event = SimpleNamespace(
            get_order_page=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    order_id="ORD_E2E_1",
                    chat=SimpleNamespace(id=444555),
                    short_description="🎮 VIP Blox Fruits | ⏱ 1 ЧАС",
                    review=SimpleNamespace(
                        reply=None,
                        rating=5,
                        text="все четко!",
                        sender_username="BuyerOne",
                    ),
                ),
            )
        )
        await runner.on_new_review(review_event, fp_bot)  # type: ignore[arg-type]
        rental_bonused = store.get_vip_rental_by_order("ORD_E2E_1")
        assert rental_bonused is not None
        assert rental_bonused.review_bonus_granted is True
        assert rental_bonused.status == "active"
        assert rental_bonused.expires_at > time.time() + 3500
        assert len(sent_fp_reviews) == 1
        assert any("Спасибо за отзыв! Продлили" in t for _, t in sent_fp_messages)
        assert any("request-friendship" in u for _, u in roblox_calls[rev_calls_before:])

    asyncio.run(_run())
    store.close()


def test_vip_takeover_still_delivers_nick_and_only_missing_preserves_manual(tmp_path: Path) -> None:
    """VIP waiting_nick must fulfill even if owner texted pre-sale, and only_missing must keep manual rules."""
    from types import SimpleNamespace
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge, set_chat_human_takeover
    from src.funpay_runner import FunPayBotRunner

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.05})
    store = MemoryStore(settings.memory_db_path)

    class _FakeAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="unused", model="fake")

    sent_fp_messages: list[tuple[object, str]] = []

    class _FakeStorage:
        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return False

    class _FakeFpBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"

        def __init__(self) -> None:
            self.storage = _FakeStorage()

        async def send_message(self, chat_id, text: str):
            sent_fp_messages.append((chat_id, text))
            return SimpleNamespace(id=500 + len(sent_fp_messages))

        async def get_offers(self, *args, **kwargs):
            return []

    assistant = FunPayAIAssistant(settings, store, _FakeAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_StubRobloxClient())
    bridge.vip.set_cookie("good_cookie")

    srv = store.create_or_update_vip_server(name="Fisch", access_mode="link", invite_link="https://www.roblox.com/share?code=custom")
    store.set_vip_offer_rule(
        85476438,
        server_id=srv.id,
        duration_hours=12.0,
        offer_title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ",
        access_mode="whitelist",
    )

    # only_missing=True must keep manual whitelist rule #85476438 while binding #85476439
    created, bound = bridge.vip.sync_servers_from_lots_index(
        [
            {"offer_id": 85476438, "title": "🎮 VIP Fisch | ⏱ 12 ЧАСОВ", "sub_name": "Roblox / Fisch"},
            {"offer_id": 85476439, "title": "🎮 VIP Fisch | ⏱ 1 ЧАС", "sub_name": "Roblox / Fisch"},
        ],
        only_missing=True,
    )
    assert created == 0
    assert bound == 1
    kept = store.get_vip_offer_rule(85476438)
    assert kept is not None and kept.access_mode == "whitelist"

    # Switch to friend mode for runner takeover test
    store.set_vip_offer_rule(
        85476438,
        server_id=srv.id,
        duration_hours=12.0,
        offer_title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ",
        access_mode="friend",
    )

    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)
    runner._last_counterparties_sync = time.time() + 9999

    async def _run() -> None:
        # Owner answered pre-sale -> human_takeover is active on chat 310183119
        set_chat_human_takeover(store, "310183119", seconds=900)
        sale_event = SimpleNamespace(
            get_order_preview=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    id="CTCBEP5D",
                    counterparty=SimpleNamespace(id=3002, username="ggml4"),
                    title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ",
                    total=SimpleNamespace(value=12.0, character="₽"),
                ),
            ),
            get_order_page=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    chat=SimpleNamespace(id=310183119),
                    delivered_goods=None,
                    order_subcategory_id=2932,
                    amount=1,
                    short_description="🎮 VIP Fisch | ⏱ 12 ЧАСОВ",
                ),
            ),
        )
        await runner.on_new_sale(sale_event, fp_bot)  # type: ignore[arg-type]
        rental = store.get_vip_rental_by_order("CTCBEP5D")
        assert rental is not None and rental.status == "waiting_nick"

        # Buyer replies with Roblox nick while human_takeover is still active -> must STILL deliver!
        buyer_msg_ev = SimpleNamespace(
            message=SimpleNamespace(
                id=80001,
                chat_id=310183119,
                chat_identifier=310183119,
                chat_name="users-999-3002",
                sender_id=3002,
                sender_username="ggml4",
                text="Doshik_228",
                image_url=None,
            )
        )
        await runner.on_new_message(buyer_msg_ev, fp_bot)  # type: ignore[arg-type]
        await asyncio.sleep(0.15)
        active = store.get_vip_rental_by_order("CTCBEP5D")
        assert active is not None and active.status == "active"
        assert active.roblox_username == "Doshik_228"
        assert any("запущена на 12 ч." in t for _, t in sent_fp_messages)

    asyncio.run(_run())
    store.close()


def test_real_funpay_newsale_without_event_get_order_page_and_instant_order_nick(tmp_path: Path) -> None:
    """Real funpaybotengine NewSaleEvent & SaleClosedEvent lack `event.get_order_page`; bot.get_order_page + `имя персонажа` must deliver instantly."""
    from types import SimpleNamespace
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.05})
    store = MemoryStore(settings.memory_db_path)

    # Guard against NULL chat_id in upsert_buyer
    store.upsert_buyer("fp_user:1", username="Test", user_id=1, chat_id=None)

    class _FakeAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="unused", model="fake")

    sent_fp_messages: list[tuple[object, str]] = []
    roblox_calls: list[str] = []

    class _InstantMockRoblox(RobloxClient):
        async def resolve_from_message(self, text: str) -> RobloxUser | None:
            if "doshik_228" in text.lower():
                return RobloxUser(user_id=9001, username="Doshik_228", display_name="Doshik")
            return None

        async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")

        async def get_friendship_status(self, cookie: str, my_user_id: int, target_user_id: int) -> str | None:
            return "RequestReceived"

        async def _authed_request(self, method: str, url: str, cookie: str, *, json_body=None):
            roblox_calls.append(url)
            return 200, {}, "{}", False

    class _FakeStorage:
        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return False

    class _FakeFpBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"

        def __init__(self) -> None:
            self.storage = _FakeStorage()

        async def get_order_page(self, order_id: str):
            if order_id == "PX5XLSNY":
                return SimpleNamespace(
                    order_id="PX5XLSNY",
                    chat=SimpleNamespace(id=310183119),
                    delivered_goods=None,
                    order_subcategory_id=2932,
                    amount=1,
                    short_description="🎮 VIP Fisch | ⏱ 12 ЧАСОВ | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
                    data={"имя персонажа": "Doshik_228"},
                )
            return None

        async def send_message(self, chat_id, text: str):
            sent_fp_messages.append((chat_id, text))
            return SimpleNamespace(id=900 + len(sent_fp_messages))

        async def get_offers(self, *args, **kwargs):
            return []

    assistant = FunPayAIAssistant(settings, store, _FakeAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_InstantMockRoblox())
    bridge.vip.set_cookie("good_cookie")

    srv = store.create_or_update_vip_server(name="Fisch", access_mode="friend")
    store.set_vip_offer_rule(
        85476438,
        server_id=srv.id,
        duration_hours=12.0,
        offer_title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
        access_mode="friend",
    )

    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)

    async def _run() -> None:
        # 1. Real NewSaleEvent: NO `get_order_page` attribute! Only `get_order_preview` + `message`
        real_like_sale = SimpleNamespace(
            message=SimpleNamespace(chat_identifier=310183119, chat_id=310183119),
            get_order_preview=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    id="PX5XLSNY",
                    counterparty=SimpleNamespace(id=11766500, username="ggml4"),
                    title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ | ⚡ АВТО +1Ч ЗА ОТЗЫВ, Услуги, 1 шт., Doshik_228",
                    total=SimpleNamespace(value=11.0, character="₽"),
                ),
            ),
        )
        await runner.on_new_sale(real_like_sale, fp_bot)  # type: ignore[arg-type]
        rental = store.get_vip_rental_by_order("PX5XLSNY")
        assert rental is not None and rental.status == "active"
        assert rental.roblox_username == "Doshik_228"
        assert any("accept-friend-request" in u for u in roblox_calls)
        assert any("Doshik_228" in t and "12 ч." in t for _, t in sent_fp_messages)

        # 2. When bot.get_order_page returns None, fallback message.chat_identifier + upsert_buyer still succeeds without crash
        fallback_sale = SimpleNamespace(
            message=SimpleNamespace(chat_identifier=310183120, chat_id=310183120),
            get_order_preview=lambda: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    id="NO_PAGE_ORD",
                    counterparty=SimpleNamespace(id=11766501, username="NoPageBuyer"),
                    title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ | ⚡ АВТО +1Ч ЗА ОТЗЫВ",
                    total=SimpleNamespace(value=11.0, character="₽"),
                ),
            ),
        )
        await runner.on_new_sale(fallback_sale, fp_bot)  # type: ignore[arg-type]
        assert store.get_vip_rental_by_order("NO_PAGE_ORD") is not None

        # 3. SaleClosedEvent without get_order_page also runs cleanly
        closed_ev = SimpleNamespace(
            message=SimpleNamespace(chat_identifier=310183119, chat_id=310183119, meta=SimpleNamespace(order_id="PX5XLSNY")),
        )
        await runner.on_sale_closed(closed_ev, fp_bot)  # type: ignore[arg-type]

    asyncio.run(_run())
    store.close()


def test_vip_server_busy_warning_queue_and_ai_occupancy(tmp_path: Path) -> None:
    """When a place is occupied, AI sees exact МСК expiry, new buyers are warned + queued, and auto-promote on free."""
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.roblox_vip import format_vip_occupancy_summary

    store = MemoryStore(tmp_path / "vip_busy.db")
    ai_calls: list[list[dict[str, object]]] = []

    class _SpyAI:
        async def complete(self, messages, **kwargs):
            ai_calls.append(messages)
            return AIResponse(text="Сейчас Fisch занят до конца аренды.", model="fake")

    settings = _make_settings(tmp_path)
    svc = RobloxVipService(settings, store, client=_StubRobloxClient())
    svc.set_cookie("good_cookie")
    assistant = FunPayAIAssistant(settings, store, _SpyAI())  # type: ignore[arg-type]

    srv = store.create_or_update_vip_server(name="Fisch", access_mode="friend")
    store.create_or_update_vip_server(name="Blox Fruits", access_mode="friend")
    store.set_vip_offer_rule(
        85476438,
        server_id=srv.id,
        duration_hours=12.0,
        offer_title="🎮 VIP Fisch | ⏱ 12 ЧАСОВ",
        access_mode="friend",
    )

    async def _run() -> None:
        # Buyer 1 rents Fisch and starts playing
        s1 = await svc.handle_new_sale(
            order_id="ORD_B1",
            offer_id=85476438,
            buyer_name="FirstBuyer",
            buyer_chat_id="1001",
            initial_nick="Doshik_228",
        )
        assert s1 is not None and s1["rental"].status == "active"

        # AI sees live occupancy showing Fisch is ЗАНЯТ до ... МСК while Blox Fruits is free
        summary = format_vip_occupancy_summary(store)
        assert "Fisch: ЗАНЯТ до" in summary
        await assistant.handle_buyer_message(
            buyer_key="fp_user:2002",
            chat_id="2002",
            buyer_name="SecondBuyer",
            user_text="привет, свободна ли випка в Fisch?",
        )
        sys_prompt = str(ai_calls[0][0]["content"])
        assert "Текущая занятость VIP-серверов прямо сейчас" in sys_prompt
        assert "Fisch: ЗАНЯТ до" in sys_prompt

        # Buyer 2 pays for Fisch (12h -> 1st in queue) while Buyer 1 is still active
        s2 = await svc.handle_new_sale(
            order_id="ORD_B2",
            offer_id=85476438,
            buyer_name="SecondBuyer",
            buyer_chat_id="2002",
        )
        assert s2 is not None and s2.get("queued") is True
        assert s2["rental"].status == "queued"
        assert "сейчас занят до" in s2["buyer_message"]
        assert "№1 в очереди" in s2["buyer_message"]
        assert "МСК" in s2["buyer_message"]

        # Buyer 2 sends nick while queued -> stored safely as №1 without waiting_nick conflict
        q_nick = await svc.process_buyer_nick_message(chat_id="2002", text="Doshik_228")
        assert q_nick is not None
        assert "сохранён в очередь (№1)" in q_nick["buyer_message"]

        # Buyer 3 pays while Buyer 2 is already in queue -> MUST get cumulative ETA (+12h) and №2, NOT Buyer 2's time!
        s3 = await svc.handle_new_sale(
            order_id="ORD_B3",
            offer_id=85476438,
            buyer_name="ThirdBuyer",
            buyer_chat_id="3003",
        )
        assert s3 is not None and s3.get("queued") is True
        assert "№2 в очереди" in s3["buyer_message"]
        assert "в очереди перед вами: 1 чел." in s3["buyer_message"]
        assert s3["buyer_message"] != s2["buyer_message"]
        # Cumulative remaining for Buyer 3 should exceed Buyer 1's 12h (12h + 12h -> ~23h+)
        assert "23ч" in s3["buyer_message"] or "24ч" in s3["buyer_message"] or "1д" in s3["buyer_message"]

        # AI sees cumulative occupancy including both queued buyers
        summary_q = format_vip_occupancy_summary(store)
        assert "в очереди ещё 2 чел." in summary_q

        # Buyer 1's rental expires and gets revoked -> ONLY Buyer 2 is auto-promoted; Buyer 3 stays queued!
        store.update_vip_rental(s1["rental"].id, expires_at=time.time() - 10, status="expired")
        promoted = await svc.activate_next_queued_rental(srv)
        assert promoted is not None
        assert promoted["rental"].order_id == "ORD_B2"
        assert promoted["rental"].status == "active"
        assert "освободился" in promoted["buyer_message"]
        assert store.get_vip_rental_by_order("ORD_B3").status == "queued"  # type: ignore[union-attr]

    asyncio.run(_run())
    store.close()


def test_vip_squad_friends_cap_kick_and_ai_passthrough(tmp_path: Path) -> None:
    """Buyers can invite up to 3 friends (4 total) via multi-nick or chat follow-up; all get kicked/regranted together."""
    store = MemoryStore(tmp_path / "vip_squad.db")
    srv = store.create_or_update_vip_server(name="Fisch", access_mode="friend")
    store.set_vip_offer_rule(85476438, server_id=srv.id, duration_hours=12.0, offer_title="VIP Fisch", access_mode="friend")

    class _SquadRobloxClient(RobloxClient):
        def __init__(self) -> None:
            super().__init__()
            self.granted: list[int] = []
            self.revoked: list[int] = []
            self.unblocked: list[int] = []
            self._users = {
                "doshik_228": RobloxUser(user_id=9001, username="Doshik_228", display_name="Doshik"),
                "kent_1": RobloxUser(user_id=9002, username="Kent_1", display_name="Kent1"),
                "kent_2": RobloxUser(user_id=9003, username="Kent_2", display_name="Kent2"),
                "kent_3": RobloxUser(user_id=9004, username="Kent_3", display_name="Kent3"),
                "kent_4": RobloxUser(user_id=9005, username="Kent_4", display_name="Kent4"),
            }

        async def resolve_usernames(self, usernames: list[str]) -> dict[str, RobloxUser]:
            return {u.lower(): self._users[u.lower()] for u in usernames if u.lower() in self._users}

        async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")

        async def grant_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            self.granted.append(target_user_id)
            return RobloxActionResult(ok=True, action="friend_accepted", detail="ok")

        async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            self.revoked.append(target_user_id)
            return RobloxActionResult(ok=True, action="evicted_and_unfriended", detail="evicted")

        async def unblock_user(self, cookie: str, target_user_id: int) -> bool:
            self.unblocked.append(target_user_id)
            return True

    ro = _SquadRobloxClient()
    svc = RobloxVipService(_make_settings(tmp_path), store, client=ro)
    svc.set_cookie("good_cookie")

    async def _run() -> None:
        sale = await svc.handle_new_sale(
            order_id="ORD_SQ1",
            offer_id=85476438,
            buyer_name="SquadLeader",
            buyer_chat_id="7771",
        )
        assert sale is not None and sale["rental"].status == "waiting_nick"

        # Buyer gives main nick + 1st friend together
        res1 = await svc.process_buyer_nick_message(chat_id="7771", text="вот наши ники: @Doshik_228 и @Kent_1")
        assert res1 is not None and res1["rental"].status == "active"
        assert "Doshik_228, Kent_1" in res1["buyer_message"]
        assert ro.granted == [9001, 9002]
        assert len(store.list_vip_rental_members(res1["rental"].id)) == 1

        # Regular question during active rental MUST pass through to AI (return None here)
        chat_q = await svc.process_buyer_nick_message(chat_id="7771", text="а во сколько закончится?")
        assert chat_q is None

        # Follow-up adds 2 more friends -> hits 4/4 squad cap
        res2 = await svc.process_buyer_nick_message(chat_id="7771", text="добавь еще кентов @Kent_2 @Kent_3")
        assert res2 is not None
        assert "Kent_2, Kent_3" in res2["buyer_message"]
        assert "4/4" in res2["buyer_message"]
        assert sorted(ro.granted) == [9001, 9002, 9003, 9004]
        assert len(store.list_vip_rental_members(res1["rental"].id)) == 3

        # 5th player hits limit cleanly
        res_cap = await svc.process_buyer_nick_message(chat_id="7771", text="добавь еще @Kent_4")
        assert res_cap is not None and "Лимит" in res_cap["buyer_message"]
        assert 9005 not in ro.granted

        # Expiry revokes ALL 4 players (main + 3 friends)
        rev_res = await svc.revoke_rental_access(store.get_vip_rental_by_id(res1["rental"].id), srv)  # type: ignore[arg-type]
        assert rev_res.ok is True
        end_msg = svc.build_expiry_buyer_message(store.get_vip_rental_by_id(res1["rental"].id), srv)  # type: ignore[arg-type]
        assert "Не забудьте подтвердить выполнение заказа" in end_msg
        assert "+1 ч." in end_msg
        assert sorted(ro.revoked) == [9001, 9002, 9003, 9004]
        store.update_vip_rental(res1["rental"].id, status="expired", expires_at=time.time() - 10)

        # 5★ review bonus re-grants main + all 3 friends!
        granted_before = len(ro.granted)
        bonus = await svc.process_review_bonus(order_id="ORD_SQ1", rating=5)
        assert bonus is not None
        assert sorted(ro.granted[granted_before:]) == [9001, 9002, 9003, 9004]
        assert sorted(ro.unblocked) == [9001, 9002, 9003, 9004]

    asyncio.run(_run())
    store.close()


def test_enable_friends_allowed_everywhere_discovers_via_place_scan_and_patches(tmp_path: Path) -> None:
    """When my-private-servers is empty, fallback scans KNOWN_VIP_PLACE_IDS, merges DB servers, and enables friendsAllowed."""
    store = MemoryStore(tmp_path / "vip_friends_all.db")
    # Existing Fisch server created from lots_index without vip_server_id
    existing_fisch = store.create_or_update_vip_server(name="Fisch", access_mode="friend")

    patched: list[tuple[str, dict[str, object] | None]] = []

    class _DiscoveryRobloxClient(RobloxClient):
        async def _authed_request(self, method: str, url: str, cookie: str, *, json_body=None):
            if "users/authenticated" in url:
                return 200, {"id": 555, "name": "Slertplay123", "displayName": "Slertplay123"}, "", False
            if "my-private-servers" in url:
                return 404, {"errors": []}, "not found", False
            if "/v1/games/16732694052/private-servers" in url:
                return (
                    200,
                    {
                        "data": [
                            {"vipServerId": 70001, "owner": {"id": 555}, "link": "https://roblox.com/share?code=fisch"},
                            {"vipServerId": 79999, "owner": {"id": 999}, "link": "https://roblox.com/share?code=stranger"},
                        ]
                    },
                    "{}",
                    False,
                )
            if "/v1/games/2753915549/private-servers" in url:
                return 200, {"data": [{"vipServerId": 70002, "ownerUserId": 555, "link": ""}]}, "{}", False
            if "/v1/games/" in url and "/private-servers" in url:
                return 200, {"data": []}, "{}", False
            if method == "GET" and url.endswith("/v1/vip-servers/70001"):
                return 200, {"name": "Fisch VIP", "permissions": {"friendsAllowed": False, "clanAllowed": False, "allowedUsers": [11]}}, "{}", False
            if method == "GET" and url.endswith("/v1/vip-servers/70002"):
                return 200, {"name": "BF VIP", "permissions": {"friendsAllowed": True, "clanAllowed": False, "allowedUsers": []}}, "{}", False
            if method == "PATCH":
                patched.append((url, json_body))
                return 200, {}, "{}", False
            return 404, None, "unexpected", False

    svc = RobloxVipService(_make_settings(tmp_path), store, client=_DiscoveryRobloxClient())
    svc.set_cookie("good_cookie")

    stats = asyncio.run(svc.enable_friends_allowed_everywhere())
    assert stats["total"] == 2
    assert stats["enabled"] == 1
    assert stats["already"] == 1
    assert stats["failed"] == 0
    assert len(patched) == 1
    assert patched[0][0].endswith("/v1/vip-servers/70001/permissions")
    assert patched[0][1]["friendsAllowed"] is True  # type: ignore[index]
    assert patched[0][1]["allowedUsers"] == [11]  # type: ignore[index]

    # Existing Fisch row was updated in-place (not duplicated!) with vip_server_id=70001
    updated_fisch = store.get_vip_server(existing_fisch.id)
    assert updated_fisch is not None and updated_fisch.vip_server_id == 70001
    assert len(store.list_vip_servers()) == 2
    store.close()


def test_vip_time_command_upsell_extend_loyalty_and_friend_vacuum(tmp_path: Path) -> None:
    """Verify `/время` command, exact-price upsell + active extend merge, repeat buyer loyalty, and friend vacuum."""
    from types import SimpleNamespace
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge, set_chat_human_takeover
    from src.funpay_runner import FunPayBotRunner

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.05})
    store = MemoryStore(settings.memory_db_path)

    ai_prompts: list[str] = []

    class _SpyAI:
        async def complete(self, messages, **kwargs):
            ai_prompts.append(str(messages[0]["content"]))
            return AIResponse(text="С возвращением! На Fisch?", model="fake")

    sent_fp_messages: list[tuple[object, str]] = []
    revoked_ids: list[int] = []

    class _VacuumMockRoblox(RobloxClient):
        async def resolve_usernames(self, usernames: list[str]) -> dict[str, RobloxUser]:
            if any(u.lower() == "doshik_228" for u in usernames):
                return {"doshik_228": RobloxUser(user_id=9001, username="Doshik_228", display_name="Doshik")}
            return {}

        async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")

        async def list_friend_ids(self, cookie: str, my_user_id: int) -> list[int]:
            return [9001, 9002, 888888]  # 9001=active, 9002=member, 888888=stale stranger

        async def grant_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            return RobloxActionResult(ok=True, action="friend_accepted", detail="ok")

        async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            revoked_ids.append(target_user_id)
            return RobloxActionResult(ok=True, action="evicted_and_unfriended", detail="evicted")

    class _FakeStorage:
        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return False

    class _FakeFpBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"

        def __init__(self) -> None:
            self.storage = _FakeStorage()

        async def send_message(self, chat_id, text: str):
            sent_fp_messages.append((chat_id, text))
            return SimpleNamespace(id=700 + len(sent_fp_messages))

        async def get_offers(self, *args, **kwargs):
            return []

    assistant = FunPayAIAssistant(settings, store, _SpyAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_VacuumMockRoblox())
    bridge.vip.set_cookie("good_cookie")

    srv = store.create_or_update_vip_server(name="Fisch", access_mode="friend")
    store.set_vip_offer_rule(101, server_id=srv.id, duration_hours=1.0, offer_title="VIP Fisch 1ч", access_mode="friend")
    store.set_vip_offer_rule(102, server_id=srv.id, duration_hours=3.0, offer_title="VIP Fisch 3ч", access_mode="friend")

    upsell = bridge.vip.build_expiry_upsell_text(
        srv.id,
        [{"offer_id": 101, "price": "2.50 ₽"}, {"offer_id": 102, "price": "5.50 ₽"}],
    )
    assert "1 ч. (2.50 ₽)" in upsell and "3 ч. (5.50 ₽)" in upsell

    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)
    runner._last_counterparties_sync = time.time() + 9999

    async def _run() -> None:
        # 1. No rental -> `/время` politely reports empty
        assert "нет активной VIP-аренды" in bridge.vip.build_chat_time_status("5050")

        # 2. First sale activates for Buyer (with member 9002)
        s1 = await bridge.vip.handle_new_sale(
            order_id="ORD_T1",
            offer_id=101,
            buyer_name="ggml4",
            buyer_chat_id="5050",
            initial_nick="Doshik_228",
        )
        assert s1 is not None and s1["rental"].status == "active"
        store.add_vip_rental_member(s1["rental"].id, "Kent_2", 9002, status="active")

        # 3. Buying another 3h while active on same server extends directly (+3h -> 4h total!)
        s_ext = await bridge.vip.handle_new_sale(
            order_id="ORD_T2",
            offer_id=102,
            buyer_name="ggml4",
            buyer_chat_id="5050",
        )
        assert s_ext is not None and s_ext.get("extended") is True
        assert abs(s_ext["rental"].duration_hours - 4.0) < 0.01

        # 4. `/время` command works in runner even when human_takeover is active
        set_chat_human_takeover(store, "5050", seconds=900)
        time_msg = SimpleNamespace(
            message=SimpleNamespace(
                id=90001,
                chat_id=5050,
                chat_identifier=5050,
                chat_name="users-999-5050",
                sender_id=5050,
                sender_username="ggml4",
                text="/время",
                image_url=None,
            )
        )
        await runner.on_new_message(time_msg, fp_bot)  # type: ignore[arg-type]
        await asyncio.sleep(0.15)
        assert any("VIP «Fisch»" in t and "Осталось:" in t and "Doshik_228" in t and "Kent_2" in t for _, t in sent_fp_messages)

        # 5. Repeat-buyer loyalty recognition in AI prompt
        await assistant.handle_buyer_message(
            buyer_key="fp_user:5050",
            chat_id="5050",
            buyer_name="ggml4",
            user_text="привет, хочу снова поиграть",
        )
        assert any("Постоянный покупатель" in p and "ggml4" in p for p in ai_prompts)

        # 6. Friend vacuum deletes stale 888888 ONLY, sparing active 9001 and member 9002
        v_stats = await bridge.vip.cleanup_stale_friends()
        assert v_stats["removed"] == 1
        assert revoked_ids == [888888]

    asyncio.run(_run())
    store.close()


def test_auto_refund_queue_removal_burst_coalescing_and_compact_prompt(tmp_path: Path) -> None:
    """Verify safe auto-refund on queued/waiting_nick, protection of active orders, single reply per burst, and compact catalog."""
    from types import SimpleNamespace
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant, _compact_lots_for_prompt
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner

    # 1. Compact catalog groups 100 repetitive VIP lines cleanly
    sample_cat = "\n".join([
        "- [#1] 🎮 VIP Fisch | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ, Услуги — 2.50 ₽",
        "- [#2] 🎮 VIP Fisch | ⏱ 3 ЧАСА | ⚡ АВТО +1Ч ЗА ОТЗЫВ, Услуги — 5.50 ₽",
        "- [#3] 🎮 VIP Blox Fruits | ⏱ 1 ЧАС | ⚡ АВТО +1Ч ЗА ОТЗЫВ, VIP-сервер — 1.00 ₽",
        "- [#4] 🐍 Гайд: Бот на Python — 1.21 ₽ [АВТОВЫДАЧА]",
    ])
    compact = _compact_lots_for_prompt(sample_cat)
    assert "VIP Fisch: 1 ЧАС: 2.50 ₽ | 3 ЧАСА: 5.50 ₽" in compact
    assert "Гайд: Бот на Python" in compact

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.08})
    store = MemoryStore(settings.memory_db_path)

    ai_calls: list[list[dict[str, object]]] = []

    class _CountingAI:
        async def complete(self, messages, **kwargs):
            sys_txt = str(messages[0].get("content", "")) if messages else ""
            if "Верни СТРОГО валидный JSON" in sys_txt:
                return AIResponse(text='{"operations": []}', model="fake")
            ai_calls.append(messages)
            return AIResponse(text="Да, можно позвать до 3 друзей!", model="fake")

    sent_fp_messages: list[tuple[object, str]] = []
    refunded_orders: list[str] = []

    class _RefundRoblox(RobloxClient):
        async def resolve_usernames(self, usernames: list[str]) -> dict[str, RobloxUser]:
            users = {
                "robbikin0": RobloxUser(user_id=9101, username="Robbikin0", display_name="Robbikin0"),
                "dack6754": RobloxUser(user_id=9102, username="dack6754", display_name="dack6754"),
            }
            return {u.lower(): users[u.lower()] for u in usernames if u.lower() in users}

        async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
            return RobloxUser(user_id=555, username="TwinVipHost", display_name="TwinVipHost")

        async def grant_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            return RobloxActionResult(ok=True, action="friend_accepted", detail="ok")

    class _FakeStorage:
        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return False

    class _FakeFpBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"

        def __init__(self) -> None:
            self.storage = _FakeStorage()

        async def get_order_page(self, order_id: str):
            return SimpleNamespace(order_id=order_id, order_status="PAID")

        async def refund(self, order_id: str) -> bool:
            refunded_orders.append(order_id)
            return True

        async def send_message(self, chat_id, text: str):
            sent_fp_messages.append((chat_id, text))
            return SimpleNamespace(id=800 + len(sent_fp_messages))

        async def get_offers(self, *args, **kwargs):
            return []

    assistant = FunPayAIAssistant(settings, store, _CountingAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_RefundRoblox())
    bridge.vip.set_cookie("good_cookie")

    srv = store.create_or_update_vip_server(name="Blox Fruits", access_mode="friend")
    store.set_vip_offer_rule(101, server_id=srv.id, duration_hours=2.0, offer_title="VIP Blox Fruits 2ч", access_mode="friend")

    fp_bot = _FakeFpBot()
    bridge.attach_funpay_bot(fp_bot)  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)
    runner._last_counterparties_sync = time.time() + 9999

    async def _run() -> None:
        # Active rental on chat 1001
        s_act = await bridge.vip.handle_new_sale(
            order_id="ORD_ACT1",
            offer_id=101,
            buyer_name="ActiveGuy",
            buyer_chat_id="1001",
            initial_nick="Robbikin0",
        )
        assert s_act is not None and s_act["rental"].status == "active"

        # Queued rental #1 on chat 2002 + review bonus before start (no "до после выдачи"!)
        s_q1 = await bridge.vip.handle_new_sale(
            order_id="ORD_Q1",
            offer_id=101,
            buyer_name="b1xx21",
            buyer_chat_id="2002",
        )
        assert s_q1 is not None and s_q1["rental"].status == "queued"
        bon = await bridge.vip.process_review_bonus(order_id="ORD_Q1", rating=5)
        assert bon is not None and "после выдачи" not in bon["chat_message"].replace("после выдачи доступа", "")

        # Queued rental #2 on chat 3003 (Wek4ik)
        s_q2 = await bridge.vip.handle_new_sale(
            order_id="ORD_Q2",
            offer_id=101,
            buyer_name="Wek4ik",
            buyer_chat_id="3003",
        )
        assert s_q2 is not None and s_q2["rental"].status == "queued"

        # Queued #2 sends nick then `@ dack6754` (with space after @) -> both saved on queued rental!
        r_nick1 = await bridge.vip.process_buyer_nick_message(chat_id="3003", text="Robbikin0")
        assert r_nick1 is not None and "№2" in r_nick1["buyer_message"]
        r_nick2 = await bridge.vip.process_buyer_nick_message(chat_id="3003", text="@ dack6754")
        assert r_nick2 is not None and "2/4" in r_nick2["buyer_message"]
        assert len(store.list_vip_rental_members(s_q2["rental"].id, statuses=("queued",))) == 1

        # Burst of 2 messages from b1xx21 asking for refund -> ONE single reply, auto-refunds #ORD_Q1 & removes from queue!
        m1 = SimpleNamespace(message=SimpleNamespace(id=501, chat_id=2002, chat_identifier=2002, chat_name="users-999-2002", sender_id=2002, sender_username="b1xx21", text="возврат", image_url=None))
        m2 = SimpleNamespace(message=SimpleNamespace(id=502, chat_id=2002, chat_identifier=2002, chat_name="users-999-2002", sender_id=2002, sender_username="b1xx21", text="«возврат»", image_url=None))
        await asyncio.gather(
            runner.on_new_message(m1, fp_bot),  # type: ignore[arg-type]
            runner.on_new_message(m2, fp_bot),  # type: ignore[arg-type]
        )
        await asyncio.sleep(0.2)
        assert refunded_orders == ["ORD_Q1"]
        assert store.get_vip_rental_by_order("ORD_Q1").status == "refunded"  # type: ignore[union-attr]
        assert len(store.list_queued_rentals_for_server(srv.id)) == 1  # only Wek4ik remains in queue!
        assert sum(1 for cid, _ in sent_fp_messages if cid == 2002) == 1

        # Active renter asking for refund MUST NOT be auto-refunded!
        m_act = SimpleNamespace(message=SimpleNamespace(id=503, chat_id=1001, chat_identifier=1001, chat_name="users-999-1001", sender_id=1001, sender_username="ActiveGuy", text="верни деньги", image_url=None))
        await runner.on_new_message(m_act, fp_bot)  # type: ignore[arg-type]
        await asyncio.sleep(0.18)
        assert "ORD_ACT1" not in refunded_orders
        assert any(cid == 1001 and "уже был выдан" in txt for cid, txt in sent_fp_messages)

        # Simultaneous 2-message AI burst merges into ONE single AI call + reply, and sees Wek4ik's paid order!
        g1 = SimpleNamespace(message=SimpleNamespace(id=601, chat_id=3003, chat_identifier=3003, chat_name="users-999-3003", sender_id=3003, sender_username="Wek4ik", text="Привет", image_url=None))
        g2 = SimpleNamespace(message=SimpleNamespace(id=602, chat_id=3003, chat_identifier=3003, chat_name="users-999-3003", sender_id=3003, sender_username="Wek4ik", text="А с друзьями можно?", image_url=None))
        await asyncio.gather(
            runner.on_new_message(g1, fp_bot),  # type: ignore[arg-type]
            runner.on_new_message(g2, fp_bot),  # type: ignore[arg-type]
        )
        await asyncio.sleep(0.2)
        assert len(ai_calls) == 1
        assert "ORD_Q2" in str(ai_calls[0][0]["content"])
        assert sum(1 for cid, _ in sent_fp_messages if cid == 3003) == 1

    asyncio.run(_run())
    store.close()


def test_link_first_auto_regen_eviction_catchup_and_no_ghost_bonus(tmp_path: Path) -> None:
    """Verify link-first auto-discovery, link rotation + eviction on expiry, no ghost active bonus, and missed-sale catch-up."""
    from types import SimpleNamespace
    from funpaybotengine.types.enums import OrderStatus
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner
    from src.roblox_vip import RobloxServerInfo

    store = MemoryStore(tmp_path / "vip_link_regen.db")
    # Legacy friend server/rule should migrate cleanly to link mode
    srv_bf = store.create_or_update_vip_server(name="Blox Fruits", access_mode="friend")
    store.set_vip_offer_rule(701, server_id=srv_bf.id, duration_hours=24.0, offer_title="VIP Blox Fruits 24ч", access_mode="friend")

    regen_counter = 0
    evicted_uids: list[int] = []
    unblocked_uids: list[int] = []

    class _LinkRobloxClient(RobloxClient):
        async def list_my_private_servers(self, cookie: str):
            return [
                RobloxServerInfo(
                    vip_server_id=88801,
                    name="Blox Fruits",
                    game_name="Blox Fruits [UPD]",
                    universe_id=994732206,
                    invite_link="https://www.roblox.com/share?code=INITIAL_CODE&type=Server",
                )
            ], "HTTP 200"

        async def resolve_usernames(self, usernames: list[str]) -> dict[str, RobloxUser]:
            known = {
                "doshik_228": RobloxUser(user_id=9001, username="Doshik_228", display_name="Doshik"),
                "pro_gamer77": RobloxUser(user_id=9002, username="Pro_Gamer77", display_name="ProGamer"),
            }
            return {u.lower(): known[u.lower()] for u in usernames if u.lower() in known}

        async def regenerate_vip_link(self, cookie: str, vip_server_id: int) -> RobloxActionResult:
            nonlocal regen_counter
            regen_counter += 1
            new_url = f"https://www.roblox.com/share?code=ROTATED_{regen_counter}&type=Server"
            return RobloxActionResult(ok=True, action="regen_link", detail="Rotated", new_invite_link=new_url)

        async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            evicted_uids.append(target_user_id)
            return RobloxActionResult(ok=True, action="evicted_and_unfriended", detail="Evicted")

        async def unblock_user(self, cookie: str, target_user_id: int) -> bool:
            unblocked_uids.append(target_user_id)
            return True

    svc = RobloxVipService(_make_settings(tmp_path), store, client=_LinkRobloxClient())
    svc.set_cookie("good_cookie")

    mig_s, mig_r = svc.migrate_all_to_link_mode()
    assert (mig_s, mig_r) == (1, 1)
    assert store.get_vip_server(srv_bf.id).access_mode == "link"  # type: ignore[union-attr]

    async def _run() -> None:
        # 1. Sale arrives BEFORE invite_link or vip_server_id were saved manually -> auto-discovers & sends link!
        s1 = await svc.handle_new_sale(
            order_id="ORD_L1",
            offer_id=701,
            buyer_name="LinkBuyer1",
            buyer_chat_id="5001",
            initial_nick="Doshik_228",
        )
        assert s1 is not None
        assert s1["rental"].status == "active"
        assert s1["rental"].roblox_user_id == 9001
        assert "INITIAL_CODE" in s1["buyer_message"]

        # 2. Second buyer queues behind Buyer 1
        s2 = await svc.handle_new_sale(
            order_id="ORD_L2",
            offer_id=701,
            buyer_name="LinkBuyer2",
            buyer_chat_id="5002",
        )
        assert s2 is not None and s2.get("queued") is True

        # 3. Buyer 1 (24h!) expires -> link MUST regenerate to ROTATED_1 AND evict user 9001
        exp_res = await svc.revoke_rental_access(s1["rental"], s1["server"])
        assert exp_res.ok is True
        assert regen_counter == 1
        assert 9001 in evicted_uids
        store.update_vip_rental(s1["rental"].id, status="expired")

        # 4. Queued Buyer 2 gets promoted with the NEW rotated link (NOT INITIAL_CODE!)
        promoted = await svc.activate_next_queued_rental(s1["server"])
        assert promoted is not None
        assert "ROTATED_1" in promoted["buyer_message"]
        assert "INITIAL_CODE" not in promoted["buyer_message"]

        # 5. Buyer 1 leaves 5-star review after expiry -> gets fresh link ROTATED_1 + unblock!
        store.update_vip_rental(promoted["rental"].id, status="expired")
        bonus = await svc.process_review_bonus(order_id="ORD_L1", rating=5)
        assert bonus is not None
        assert "ROTATED_1" in bonus["chat_message"]
        assert 9001 in unblocked_uids
        store.update_vip_rental(bonus["rental"].id, status="expired")

        # 6. Ghost active fix: friend-mode regrant failure MUST NOT leave status='active'
        srv_f = store.create_or_update_vip_server(name="YBA", access_mode="friend")
        r_f = store.create_vip_rental(
            order_id="ORD_GHOST",
            server_id=srv_f.id,
            offer_id=702,
            buyer_name="GhostBuyer",
            buyer_chat_id="5003",
            roblox_username="Pro_Gamer77",
            roblox_user_id=9002,
            access_mode="friend",
            duration_hours=1.0,
            status="expired",
            started_at=time.time() - 7200,
            expires_at=time.time() - 3600,
        )
        assert r_f is not None
        svc_cap = RobloxVipService(_make_settings(tmp_path), store, client=_StubRobloxClient(captcha_on_friend=True))
        svc_cap.set_cookie("good_cookie")
        ghost_res = await svc_cap.process_review_bonus(order_id="ORD_GHOST", rating=5)
        assert ghost_res is not None
        assert ghost_res["regrant_needed"] is True
        assert ghost_res["rental"].status == "pending_manual"
        assert ghost_res["rental"].expires_at is None

        # 7. Missed PAID order catch-up reconciliation (even when offer_id wasn't pre-bound!)
        base = _make_settings(tmp_path)
        settings = Settings(**{**base.__dict__, "dry_run": False})

        class _NoopAI:
            async def complete(self, messages, **kwargs):
                return AIResponse(text="ok", model="fake")

        sent_catchup: list[tuple[object, str]] = []

        class _CatchupBot:
            initialized = True
            userid = 999
            username = "NFDOJFDSFI"

            async def get_sales(self):
                return SimpleNamespace(
                    orders=[
                        SimpleNamespace(
                            id="ORD_CATCH1",
                            status=OrderStatus.PAID,
                            date_text="только что",
                            title="🎮 VIP Blox Fruits | ⏱ 1 ЧАС, VIP-сервер, 2 шт., Pro_Gamer77",
                            counterparty=SimpleNamespace(id=6001, username="MissedBuyer"),
                            total=SimpleNamespace(value=2.0, character="₽"),
                        )
                    ]
                )

            async def get_order_page(self, order_id: str):
                raise RuntimeError("HTTP 429 rate limited")

            async def get_chat_by_name(self, name: str):
                return SimpleNamespace(id=6001)

            async def send_message(self, chat_id, text: str):
                sent_catchup.append((chat_id, text))
                return SimpleNamespace(id=999)

        assistant = FunPayAIAssistant(settings, store, _NoopAI())  # type: ignore[arg-type]
        bridge = FunPayTelegramBridge(settings, store)
        bridge.vip = svc
        runner = FunPayBotRunner(settings, assistant, bridge=bridge)
        rec_count = await runner._reconcile_recent_paid_sales(_CatchupBot())  # type: ignore[arg-type]
        assert rec_count == 1
        rec_r = store.get_vip_rental_by_order("ORD_CATCH1")
        assert rec_r is not None and rec_r.duration_hours == 2.0
        assert any(cid == 6001 and "ROTATED_1" in txt for cid, txt in sent_catchup)

    asyncio.run(_run())
    store.close()


def test_payment_claim_sync_and_prompt_order_visibility(tmp_path: Path) -> None:
    """Verify AI prompt sees all paid orders (VIP + non-VIP + finished) and payment claims verify live sales."""
    from types import SimpleNamespace
    from funpaybotengine.types.enums import MessageType, OrderStatus
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner, _is_verified_system_sender

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.05})
    store = MemoryStore(settings.memory_db_path)

    captured_prompts: list[str] = []

    class _PromptSpyAI:
        async def complete(self, messages, **kwargs):
            sys_txt = str(messages[0].get("content", "")) if messages else ""
            if "Верни СТРОГО валидный JSON" in sys_txt:
                return AIResponse(text='{"operations": []}', model="fake")
            captured_prompts.append(sys_txt)
            return AIResponse(text="Вижу ваш оплаченный заказ!", model="fake")

    assistant = FunPayAIAssistant(settings, store, _PromptSpyAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)
    runner._last_counterparties_sync = time.time() + 9999

    # 1. Verify system sender spoofing check
    spoof_msg = SimpleNamespace(sender_id=9999, sender_username="Scammer", badge=None, meta=SimpleNamespace(type=MessageType.NON_SYSTEM))
    real_sys = SimpleNamespace(sender_id=0, sender_username="FunPay", badge=None, meta=SimpleNamespace(type=MessageType.NON_SYSTEM))
    assert _is_verified_system_sender(spoof_msg) is False  # type: ignore[arg-type]
    assert _is_verified_system_sender(real_sys) is True  # type: ignore[arg-type]

    # 2. Buyer has a non-VIP paid order + writes "я оплатил" -> runner syncs sales & AI prompt sees it!
    class _FakeStorage:
        async def is_message_sent_by_bot(self, msg_id: int) -> bool:
            return False

    sent_fp: list[tuple[object, str]] = []

    class _SalesBot:
        initialized = True
        userid = 999
        username = "NFDOJFDSFI"
        storage = _FakeStorage()

        async def get_sales(self):
            return SimpleNamespace(
                orders=[
                    SimpleNamespace(
                        id="ORD_NONVIP1",
                        status=OrderStatus.PAID,
                        title="💜 Фиолетовый декодер | Любой сервер",
                        counterparty=SimpleNamespace(id=7001, username="DecoBuyer"),
                        total=SimpleNamespace(value=78.84, character="₽"),
                    )
                ]
            )

        async def send_message(self, chat_id, text: str):
            sent_fp.append((chat_id, text))
            return SimpleNamespace(id=1001)

    async def _run() -> None:
        m = SimpleNamespace(
            message=SimpleNamespace(
                id=701,
                chat_id=7001,
                chat_identifier=7001,
                chat_name="users-999-7001",
                sender_id=7001,
                sender_username="DecoBuyer",
                text="Я оплатил заказ #ORD_NONVIP1",
                image_url=None,
                meta=SimpleNamespace(type=MessageType.NON_SYSTEM),
            )
        )
        await runner.on_new_message(m, _SalesBot())  # type: ignore[arg-type]
        await asyncio.sleep(0.15)
        assert len(captured_prompts) == 1
        assert "ORD_NONVIP1" in captured_prompts[0]
        assert "ОПЛАЧЕН НА FUNPAY" in captured_prompts[0]
        assert "сделать простенький скрипт на Python" in captured_prompts[0]
        assert any(cid == 7001 for cid, _ in sent_fp)

        # 3. Refunded FunPay order in queue MUST be dropped automatically on sync & skipped by activate_next_queued_rental
        srv_q = store.create_or_update_vip_server(
            name="Blox Fruits",
            access_mode="link",
            invite_link="https://www.roblox.com/share?code=Q_FRESH",
        )
        store.create_vip_rental(
            order_id="ORD_REF_Q1",
            server_id=srv_q.id,
            offer_id=10,
            buyer_name="RefBuyer1",
            buyer_chat_id="8001",
            access_mode="link",
            duration_hours=2.0,
            status="queued",
        )
        store.create_vip_rental(
            order_id="ORD_REF_Q2",
            server_id=srv_q.id,
            offer_id=10,
            buyer_name="ValidBuyer2",
            buyer_chat_id="8002",
            access_mode="link",
            duration_hours=2.0,
            status="queued",
        )
        cleared = runner._sync_refunded_orders_from_sales(
            SimpleNamespace(orders=[SimpleNamespace(id="ORD_REF_Q1", status=OrderStatus.REFUNDED)])
        )
        assert cleared == 1
        assert store.get_vip_rental_by_order("ORD_REF_Q1").status == "refunded"  # type: ignore[union-attr]
        prom = await runner.vip.activate_next_queued_rental(srv_q)
        assert prom is not None and prom["rental"].order_id == "ORD_REF_Q2"

    asyncio.run(_run())
    store.close()


def test_exhaustive_edge_cases_refund_variants_memory_guard_and_link_commands(tmp_path: Path) -> None:
    """Stress test refund phrase variants, memory curator guard, offer desc scrub, /ссылка, busy bonus queue, and 20-order queue shifts."""
    from types import SimpleNamespace
    from funpaybotengine.types.enums import MessageType
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner
    from src.memory_engine import SmartMemoryEngine
    from src.roblox_vip import RobloxServerInfo, is_refund_request_text
    from src.shop_sync import format_offer_fields

    # 1. All real Russian refund requests match, negated statements do NOT false-trigger
    for phrase in (
        "Верните тогда деньги",
        "верни мне бабки пожалуйста",
        "отмени мой заказ",
        "отмена очереди",
        "не буду столько ждать",
        "мне не надо уже",
        "возврат",
        "Воврат",
        "возрат",
        "вазврат",
    ):
        assert is_refund_request_text(phrase) is True, phrase
    for safe_phrase in (
        "а возврат есть?",
        "возврат невозможен после выдачи",
        "без возврата",
        "как зайти на сервер?",
        "брат",
    ):
        assert is_refund_request_text(safe_phrase) is False, safe_phrase

    # 2. Legacy friend-mode offer descriptions are scrubbed before reaching AI
    scrubbed = format_offer_fields({
        "описание": "⚡ АВТОВЫДАЧА VIP: Бот запросит ваш точный @username! Вход через друзей <13 лет."
    })
    assert len(scrubbed) == 1
    assert "персональной VIP-ссылкой" in scrubbed[0]
    assert "вход через друзей" not in scrubbed[0].lower()

    store = MemoryStore(tmp_path / "vip_stress.db")

    # 3. Memory curator forbids polluting global memory with old delivery/schedule/script myths
    class _PoisoningCuratorAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(
                text='{"operations": ['
                     '{"action":"add","scope":"global","fact_key":"work_hours","content":"Рабочее время 13:10-22:00","tags":["график"],"importance":5},'
                     '{"action":"add","scope":"global","fact_key":"vip_way","content":"Доступ на Steal a Brainrot идёт через друзей","tags":["vip"],"importance":5},'
                     '{"action":"add","scope":"global","fact_key":"valid_tip","content":"Для iOS помогает открыть ссылку через Safari","tags":["ios"],"importance":4}'
                     ']}',
                model="fake",
            )

    mem_engine = SmartMemoryEngine(store, _PoisoningCuratorAI())  # type: ignore[arg-type]

    async def _run() -> None:
        applied = await mem_engine.extract_and_apply(
            buyer_key="fp_user:1",
            recent_messages=[],
            latest_user_text="тест",
            latest_assistant_text="ок",
        )
        assert len(applied) == 1 and "valid_tip" in applied[0]
        globals_all = store.list_memories(scope="global")
        assert all("13:10" not in m.content and "через друзей" not in m.content for m in globals_all)

        # 4. Sync missing Roblox VIP server IDs & links automatically
        class _SyncClient(RobloxClient):
            async def list_my_private_servers(self, cookie: str):
                return [
                    RobloxServerInfo(
                        vip_server_id=44401,
                        name="Steal a Brainrot",
                        game_name="Steal a Brainrot",
                        universe_id=777001,
                        invite_link="https://www.roblox.com/share?code=SAB_AUTO_1",
                    )
                ], "HTTP 200"

        svc = RobloxVipService(_make_settings(tmp_path), store, client=_SyncClient())
        svc.set_cookie("good_cookie")
        srv_sab = store.create_or_update_vip_server(name="Steal a Brainrot", access_mode="link")
        store.set_vip_offer_rule(901, server_id=srv_sab.id, duration_hours=1.0, offer_title="VIP Steal a Brainrot 1ч", access_mode="link")

        sync_stats = await svc.sync_roblox_vip_servers_and_links()
        assert sync_stats["updated"] == 1
        fresh_sab = store.get_vip_server(srv_sab.id)
        assert fresh_sab is not None and fresh_sab.vip_server_id == 44401 and "SAB_AUTO_1" in fresh_sab.invite_link

        # 5. Post-expiry 5★ bonus when another renter is ALREADY active MUST queue, not double-book!
        s_old = await svc.handle_new_sale(order_id="ORD_S_OLD", offer_id=901, buyer_name="OldGuy", buyer_chat_id="9101")
        assert s_old is not None and s_old["rental"].status == "active"
        store.update_vip_rental(s_old["rental"].id, status="expired", expires_at=time.time() - 60)

        s_cur = await svc.handle_new_sale(order_id="ORD_S_CUR", offer_id=901, buyer_name="CurGuy", buyer_chat_id="9102")
        assert s_cur is not None and s_cur["rental"].status == "active"

        late_bonus = await svc.process_review_bonus(order_id="ORD_S_OLD", rating=5)
        assert late_bonus is not None
        assert late_bonus["rental"].status == "queued"
        assert "занят" in late_bonus["chat_message"] and "очереди" in late_bonus["chat_message"]

        # 6. /ссылка & /время + 10-order stress queue with refunds cleanly shifting ETA
        link_reply = await svc.build_chat_link_resend("9102")
        assert link_reply is not None and "SAB_AUTO_1" in link_reply
        time_reply = svc.build_chat_time_status("9102")
        assert "SAB_AUTO_1" in time_reply

        queued_orders: list[str] = []
        for idx in range(10):
            oid = f"ORD_STRESS_{idx}"
            queued_orders.append(oid)
            q_res = await svc.handle_new_sale(order_id=oid, offer_id=901, buyer_name=f"QBuyer{idx}", buyer_chat_id=f"95{idx:02d}")
            assert q_res is not None and q_res.get("queued") is True

        # Refund 3 queued orders via runner natural phrases
        base = _make_settings(tmp_path)
        settings = Settings(**{**base.__dict__, "dry_run": False, "debounce_seconds": 0.03})
        sent_stress: list[tuple[object, str]] = []

        class _StressBot:
            initialized = True
            userid = 999
            username = "NFDOJFDSFI"
            storage = SimpleNamespace(is_message_sent_by_bot=lambda mid: asyncio.sleep(0, result=False))

            async def get_order_page(self, order_id: str):
                return SimpleNamespace(order_status="PAID")

            async def refund(self, order_id: str) -> bool:
                return True

            async def send_message(self, chat_id, text: str):
                sent_stress.append((chat_id, text))
                return SimpleNamespace(id=2000 + len(sent_stress))

        assistant = FunPayAIAssistant(settings, store, _PoisoningCuratorAI())  # type: ignore[arg-type]
        bridge = FunPayTelegramBridge(settings, store)
        bridge.vip = svc
        runner = FunPayBotRunner(settings, assistant, bridge=bridge)
        runner._last_counterparties_sync = time.time() + 9999

        # Buyer in 9502 writes "Верните тогда деньги" -> refunded cleanly
        msg_ref = SimpleNamespace(
            message=SimpleNamespace(
                id=8101,
                chat_id=9502,
                chat_identifier=9502,
                chat_name="users-999-9502",
                sender_id=9502,
                sender_username="QBuyer2",
                text="Верните тогда деньги",
                image_url=None,
                meta=SimpleNamespace(type=MessageType.NON_SYSTEM),
            )
        )
        # Buyer in 9102 sends /ссылка -> gets fresh VIP link without touching AI
        msg_lnk = SimpleNamespace(
            message=SimpleNamespace(
                id=8102,
                chat_id=9102,
                chat_identifier=9102,
                chat_name="users-999-9102",
                sender_id=9102,
                sender_username="CurGuy",
                text="/ссылка",
                image_url=None,
                meta=SimpleNamespace(type=MessageType.NON_SYSTEM),
            )
        )
        await asyncio.gather(
            runner.on_new_message(msg_ref, _StressBot()),  # type: ignore[arg-type]
            runner.on_new_message(msg_lnk, _StressBot()),  # type: ignore[arg-type]
        )
        await asyncio.sleep(0.15)
        assert store.get_vip_rental_by_order("ORD_STRESS_2").status == "refunded"  # type: ignore[union-attr]
        assert any(cid == 9502 and "вернутся" in txt for cid, txt in sent_stress)
        assert any(cid == 9102 and "SAB_AUTO_1" in txt for cid, txt in sent_stress)

    asyncio.run(_run())
    store.close()


def test_tg_confirm_order_reminder_broadcast(tmp_path: Path) -> None:
    """Verify confirm-order broadcast only messages unconfirmed expired orders, never active/queued, and skips 12h duplicates."""
    from types import SimpleNamespace
    from funpaybotengine.types.enums import OrderStatus
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.telegram_bot import TelegramAssistantBot

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False})
    store = MemoryStore(settings.memory_db_path)

    class _NoopAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="ok", model="fake")

    assistant = FunPayAIAssistant(settings, store, _NoopAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    tg = TelegramAssistantBot(settings, assistant, bridge=bridge)

    srv = store.create_or_update_vip_server(name="Fisch", access_mode="link", invite_link="https://www.roblox.com/share?code=X1")
    # 1. Expired PAID rental -> SHOULD be reminded
    store.create_vip_rental(
        order_id="ORD_EXP1",
        server_id=srv.id,
        offer_id=1,
        buyer_name="BuyerExp",
        buyer_chat_id="101",
        access_mode="link",
        duration_hours=1.0,
        status="expired",
        started_at=time.time() - 7200,
        expires_at=time.time() - 3600,
    )
    # 2. Active PAID rental -> MUST NOT be reminded
    store.create_vip_rental(
        order_id="ORD_ACT1",
        server_id=srv.id,
        offer_id=1,
        buyer_name="BuyerAct",
        buyer_chat_id="102",
        access_mode="link",
        duration_hours=1.0,
        status="active",
        started_at=time.time() - 300,
        expires_at=time.time() + 3300,
    )
    # 3. Queued PAID rental -> MUST NOT be reminded
    store.create_vip_rental(
        order_id="ORD_QUE1",
        server_id=srv.id,
        offer_id=1,
        buyer_name="BuyerQue",
        buyer_chat_id="103",
        access_mode="link",
        duration_hours=1.0,
        status="queued",
    )

    sent_fp: list[tuple[object, str]] = []

    class _ConfirmBot:
        async def get_sales(self):
            return SimpleNamespace(
                orders=[
                    SimpleNamespace(id="ORD_EXP1", status=OrderStatus.PAID, title="VIP Fisch 1ч", counterparty=SimpleNamespace(username="BuyerExp")),
                    SimpleNamespace(id="ORD_ACT1", status=OrderStatus.PAID, title="VIP Fisch 1ч", counterparty=SimpleNamespace(username="BuyerAct")),
                    SimpleNamespace(id="ORD_QUE1", status=OrderStatus.PAID, title="VIP Fisch 1ч", counterparty=SimpleNamespace(username="BuyerQue")),
                    SimpleNamespace(id="ORD_OLD_CHAT", status=OrderStatus.PAID, title="VIP YBA 10ч", counterparty=SimpleNamespace(username="OldExp")),
                    SimpleNamespace(id="ORD_DONE", status=OrderStatus.COMPLETED, title="VIP Fisch 1ч", counterparty=SimpleNamespace(username="DoneBuyer")),
                ]
            )

        async def get_order_page(self, order_id: str):
            return SimpleNamespace(chat=SimpleNamespace(id=104))

        async def get_chat_history(self, chat_id: int):
            return [SimpleNamespace(text="⏱ Время аренды VIP-сервера «YBA» по заказу #ORD_OLD_CHAT закончилось, доступ закрыт.")]

        async def send_message(self, chat_id, text: str):
            sent_fp.append((chat_id, text))
            return SimpleNamespace(id=500 + len(sent_fp))

    bridge.attach_funpay_bot(_ConfirmBot())  # type: ignore[arg-type]

    # Verify TG keyboards expose the confirm-reminder button
    _, vip_kb = tg._render_vip_home()
    fp_kb = tg._build_fp_keyboard()
    assert any(btn.callback_data == "vip:remind_confirm" for row in vip_kb.inline_keyboard for btn in row)
    assert any(btn.callback_data == "vip:remind_confirm" for row in fp_kb.inline_keyboard for btn in row)

    async def _run() -> None:
        res1 = await bridge.broadcast_confirm_reminders()
        assert len(res1["sent"]) == 2
        assert res1["skipped_busy"] == 2
        assert len(sent_fp) == 2
        assert any(cid == 101 and "#ORD_EXP1" in txt and "подтвердите" in txt for cid, txt in sent_fp)
        assert any(cid == 104 and "#ORD_OLD_CHAT" in txt and "подтвердите" in txt for cid, txt in sent_fp)
        assert all(cid not in (102, 103) for cid, _ in sent_fp)

        # Second click right away skips already-reminded orders (zero spam!)
        res2 = await bridge.broadcast_confirm_reminders()
        assert len(res2["sent"]) == 0
        assert res2["skipped_reminded"] == 2
        assert len(sent_fp) == 2

    asyncio.run(_run())
    store.close()


def test_force_close_clear_stuck_and_stale_completed_cleanup(tmp_path: Path) -> None:
    """Verify force_close/clear_stuck free slots even on Roblox error and auto-close stale COMPLETED pending orders."""
    from types import SimpleNamespace
    from funpaybotengine.types.enums import OrderStatus
    from src.ai_client import AIResponse
    from src.assistant import FunPayAIAssistant
    from src.bridge import FunPayTelegramBridge
    from src.funpay_runner import FunPayBotRunner
    from src.telegram_bot import TelegramAssistantBot

    base = _make_settings(tmp_path)
    settings = Settings(**{**base.__dict__, "dry_run": False})
    store = MemoryStore(settings.memory_db_path)

    class _NoopAI:
        async def complete(self, messages, **kwargs):
            return AIResponse(text="ok", model="fake")

    class _FailingRevokeClient(_StubRobloxClient):
        async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
            return RobloxActionResult(ok=False, action="unfriend", detail="Roblox captcha", captcha_required=True)

    assistant = FunPayAIAssistant(settings, store, _NoopAI())  # type: ignore[arg-type]
    bridge = FunPayTelegramBridge(settings, store)
    bridge.vip = RobloxVipService(settings, store, client=_FailingRevokeClient())
    bridge.vip.set_cookie("good_cookie")
    tg = TelegramAssistantBot(settings, assistant, bridge=bridge)

    srv_yba = store.create_or_update_vip_server(name="YBA", access_mode="link", invite_link="https://www.roblox.com/share?code=YBA_LINK")
    srv_bf = store.create_or_update_vip_server(name="Blox Fruits", access_mode="friend")

    r_pending = store.create_vip_rental(
        order_id="ORD_PEND",
        server_id=srv_yba.id,
        offer_id=1,
        buyer_name="FreeBebra",
        buyer_chat_id="901",
        roblox_username="Free_Bebra",
        roblox_user_id=7701,
        access_mode="friend",
        duration_hours=1.0,
        status="pending_manual",
    )
    assert r_pending is not None
    # Backdate created_at by 3h to simulate stale confirmed order
    store._execute("UPDATE vip_rentals SET created_at = ? WHERE id = ?;", (time.time() - 10800, r_pending.id))

    store.create_vip_rental(
        order_id="ORD_Q_YBA",
        server_id=srv_yba.id,
        offer_id=1,
        buyer_name="abobac228",
        buyer_chat_id="902",
        access_mode="link",
        duration_hours=24.0,
        status="queued",
    )
    r_failed = store.create_vip_rental(
        order_id="ORD_REV_FAIL",
        server_id=srv_bf.id,
        offer_id=2,
        buyer_name="McGuy",
        buyer_chat_id="903",
        roblox_username="McmahonSylvia07",
        roblox_user_id=7702,
        access_mode="friend",
        duration_hours=3.0,
        status="revoke_failed",
    )
    assert r_failed is not None

    # TG UI exposes both clear_stuck & force_close buttons
    _, list_kb = tg._render_vip_rentals("active")
    _, detail_kb = tg._render_vip_rental_detail(r_failed.id)
    assert any(b.callback_data == "vip:clear_stuck" for row in list_kb.inline_keyboard for b in row)
    assert any(b.callback_data == f"vip:force_close:{r_failed.id}" for row in detail_kb.inline_keyboard for b in row)

    sent_fp: list[tuple[object, str]] = []

    class _FakeFpBot:
        async def get_order_page(self, order_id: str):
            return SimpleNamespace(order_status="PAID")

        async def get_sales(self):
            return SimpleNamespace(
                orders=[
                    SimpleNamespace(id="ORD_PEND", status=OrderStatus.COMPLETED, title="VIP YBA 1ч", counterparty=SimpleNamespace(username="FreeBebra")),
                ]
            )

        async def send_message(self, chat_id, text: str):
            sent_fp.append((chat_id, text))
            return SimpleNamespace(id=777 + len(sent_fp))

    bridge.attach_funpay_bot(_FakeFpBot())  # type: ignore[arg-type]
    runner = FunPayBotRunner(settings, assistant, bridge=bridge)

    async def _run() -> None:
        # 1. Stale COMPLETED pending_manual order auto-closes AND advances queued abobac228!
        await runner._reconcile_recent_paid_sales(_FakeFpBot())  # type: ignore[arg-type]
        assert store.get_vip_rental_by_order("ORD_PEND").status == "expired"  # type: ignore[union-attr]
        assert store.get_vip_rental_by_order("ORD_Q_YBA").status == "active"  # type: ignore[union-attr]
        assert any(cid == 902 and "YBA_LINK" in txt for cid, txt in sent_fp)

        # 2. clear_stuck force-closes remaining revoke_failed rental even when Roblox fails
        closed, kicked = await bridge.clear_stuck_vip_rentals()
        assert closed == 1 and kicked == 0
        assert store.get_vip_rental_by_id(r_failed.id).status == "revoked"  # type: ignore[union-attr]

    asyncio.run(_run())
    store.close()

