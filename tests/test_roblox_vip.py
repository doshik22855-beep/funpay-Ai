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
    assert r1 is not None and r1.server_id == srv_bf.id and r1.duration_hours == 1.0 and r1.access_mode == "friend"
    r2 = store.get_vip_offer_rule(102)
    assert r2 is not None and r2.server_id == srv_bf.id and r2.duration_hours == 3.0 and r2.access_mode == "friend"
    r3 = store.get_vip_offer_rule(103)
    assert r3 is not None and r3.server_id == srv_fisch.id and r3.duration_hours == 24.0 and r3.access_mode == "friend"
    r5 = store.get_vip_offer_rule(105)
    assert r5 is not None and r5.server_id == srv_yba.id and r5.duration_hours == 1.0 and r5.access_mode == "friend"
    assert store.get_vip_offer_rule(104) is None
    store.close()
