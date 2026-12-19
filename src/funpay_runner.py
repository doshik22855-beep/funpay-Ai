"""FunPay event listener with message debouncing, loop protection, and AI auto-replies."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import aiohttp
from funpaybotengine import Bot, Dispatcher, Router
from funpaybotengine.dispatching.events.builtin_events import (
    NewMessageEvent,
    NewPurchaseEvent,
    NewReviewEvent,
    NewSaleEvent,
    SaleClosedEvent,
)
from funpaybotengine.dispatching.filters.message_filters import MessageTypeFilter
from funpaybotengine.runner.config import RunnerConfig
from funpaybotengine.types import CurrentlyViewingOfferInfo, Message
from funpaybotengine.types.enums import MessageType, OrderStatus

from src.assistant import FunPayAIAssistant
from src.bridge import (
    HUMAN_TAKEOVER_SECONDS,
    get_chat_takeover_remaining,
    set_chat_human_takeover,
)
from src.config import Settings
from src.image_utils import MAX_IMAGE_BYTES, bytes_to_data_url
from src.roblox_vip import RobloxVipService, format_duration_human, is_refund_request_text
from src.shop_sync import (
    LOTS_LAST_WATCH_SETTING_KEY,
    fetch_offer_details_summary,
    get_offer_stock_info,
    load_lots_index,
    raise_profile_categories,
    sync_and_watch_lots,
    sync_profile_lots,
)
from src.text_sanitizer import sanitize_for_funpay

if TYPE_CHECKING:
    from src.bridge import FunPayTelegramBridge

logger = logging.getLogger(__name__)


@dataclass
class _PendingBatch:
    chat_id: int | str
    chat_name: str
    sender_id: int | None
    sender_username: str
    messages: list[tuple[int, str]] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None


_SYSTEM_NOTIFICATION_PATTERNS = (
    re.compile(r"подтвердил\w*\s+успешное\s+выполнение\s+заказа", re.IGNORECASE),
    re.compile(r"отправил\w*\s+деньги\s+продавц", re.IGNORECASE),
    re.compile(r"написал\w*\s+отзыв\s+к\s+заказу", re.IGNORECASE),
    re.compile(r"ответил\w*\s+на\s+отзыв\s+к\s+заказу", re.IGNORECASE),
    re.compile(r"(изменил|удалил)\w*\s+отзыв\s+к\s+заказу", re.IGNORECASE),
    re.compile(r"(покупатель|buyer)\s+.+\s+(оплатил|paid\s+for)\s+заказ", re.IGNORECASE),
    re.compile(r"(вернул\w*\s+деньги|оформил\w*\s+возврат|открыт\s+спор|переоткрыл\w*\s+заказ)", re.IGNORECASE),
    re.compile(r"confirmed\s+the\s+order|left\s+a\s+review|replied\s+to\s+the\s+review", re.IGNORECASE),
)


_PAID_NOTICE_RE = re.compile(
    r"(?:покупатель|buyer)\s+.+\s+(?:оплатил|paid\s+for)\s+заказ\s+#?([A-Z0-9]{5,14})",
    re.IGNORECASE,
)
_PAYMENT_CLAIM_RE = re.compile(
    r"(?:я\s+(?:уже\s+)?(?:оплатил|купил|заказал|перев[её]л)|оплатил\b|оплата\s+прошла|заказ\s+#[A-Z0-9]{5,14}|деньги\s+списал|чек\b|так\s+я\s+купил)",
    re.IGNORECASE,
)


def _is_verified_system_sender(
    message: Message,
    sender_id: int | None = None,
    sender_username: str = "",
) -> bool:
    """True only when FunPay itself (not a buyer faking text) sent the system message."""
    meta = getattr(message, "meta", None)
    if meta is not None and getattr(meta, "type", MessageType.NON_SYSTEM) != MessageType.NON_SYSTEM:
        return True
    sid = message.sender_id if sender_id is None else sender_id
    uname = (sender_username or getattr(message, "sender_username", "") or "").strip().lower()
    if sid == 0 or uname == "funpay":
        return True
    badge = getattr(message, "badge", None)
    badge_text = str(getattr(badge, "text", badge) or "").strip().lower()
    return any(tag in badge_text for tag in ("оповещ", "system", "notif"))


def _is_system_funpay_notification(
    message: Message,
    sender_id: int | None = None,
    sender_username: str = "",
    msg_text: str = "",
) -> bool:
    """Strictly block FunPay system/order/review alerts from reaching the AI."""
    meta = getattr(message, "meta", None)
    if meta is not None:
        mtype = getattr(meta, "type", MessageType.NON_SYSTEM)
        if mtype != MessageType.NON_SYSTEM:
            return True

    sid = message.sender_id if sender_id is None else sender_id
    uname = (sender_username or getattr(message, "sender_username", "") or "").strip().lower()
    if sid == 0 or uname == "funpay":
        return True

    badge = getattr(message, "badge", None)
    badge_text = str(getattr(badge, "text", badge) or "").strip().lower()
    if any(tag in badge_text for tag in ("оповещ", "system", "notif")):
        return True

    clean_text = " ".join((msg_text or getattr(message, "text", "") or "").split())
    if clean_text:
        for pat in _SYSTEM_NOTIFICATION_PATTERNS:
            if pat.search(clean_text):
                return True
    return False


def _parse_title_amount_and_nick(title: str) -> tuple[int, str]:
    """Extract quantity and trailing character nick from FunPay order preview title when order page fails."""
    qty = 1
    nick = ""
    raw = (title or "").strip()
    if not raw:
        return qty, nick
    m_qty = re.search(r",\s*(\d+)\s*шт\.?(?:,\s*(.+))?$", raw, re.IGNORECASE)
    if m_qty:
        try:
            qty = max(1, int(m_qty.group(1)))
        except ValueError:
            qty = 1
        tail = (m_qty.group(2) or "").strip()
        if tail and tail not in {"-", "—", ".", "none"} and not re.search(r"[₽$€]", tail):
            nick = tail
    return qty, nick


def _is_fresh_order_date_text(date_text: str) -> bool:
    low = (date_text or "").strip().lower()
    if not low:
        return False
    if "только что" in low or "секунд" in low:
        return True
    m_min = re.search(r"(\d+)\s*минут", low)
    if m_min and int(m_min.group(1)) <= 5:
        return True
    return False


def _is_private_chat(message: Message) -> bool:
    """Ensure we only respond in private buyer-seller chats, never public/flood chats."""
    if isinstance(message.chat_id, int):
        return True
    chat_name = str(message.chat_name or "")
    return chat_name.startswith("users-")


class FunPayBotRunner:
    """Connects FunPayBotEngine events to FunPayAIAssistant."""

    def __init__(
        self,
        settings: Settings,
        assistant: FunPayAIAssistant,
        bridge: FunPayTelegramBridge | None = None,
    ) -> None:
        self.settings = settings
        self.assistant = assistant
        self.bridge = bridge
        self.vip = bridge.vip if bridge is not None else RobloxVipService(settings, assistant.store)
        self._batches: dict[str, _PendingBatch] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._ingress_locks: dict[str, asyncio.Lock] = {}
        self._bg_tasks: set[asyncio.Task[object]] = set()
        self._last_sender_by_chat: dict[str, tuple[int | None, str]] = {}
        self._ignored_seller_ids: set[int] = set()
        self._ignored_seller_usernames: set[str] = set()
        self._sales_buyer_ids: set[int] = set()
        self._sales_buyer_usernames: set[str] = set()
        self._last_counterparties_sync: float = 0.0
        self._offer_details_cache: dict[int, tuple[float, list[str]]] = {}
        self._last_reconcile_ts: float = 0.0
        self._reconcile_backoff_until: float = 0.0
        self._last_claim_sync_ts: float = 0.0
        self._last_roblox_sync_ts: float = 0.0
        self._last_ai_reply_by_chat: dict[str, tuple[float, str]] = {}
        if bridge is not None:
            bridge.register_batch_canceller(self.cancel_chat_batch)

    def cancel_chat_batch(self, chat_key: str) -> None:
        batch = self._batches.pop(str(chat_key), None)
        if batch and batch.timer_task and not batch.timer_task.done():
            batch.timer_task.cancel()

    def _get_lock(self, chat_key: str) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_key)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_key] = lock
        return lock

    def _get_ingress_lock(self, chat_key: str) -> asyncio.Lock:
        lock = self._ingress_locks.get(chat_key)
        if lock is None:
            lock = asyncio.Lock()
            self._ingress_locks[chat_key] = lock
        return lock

    def _spawn_bg(self, coro: object) -> None:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _resolve_sender(self, bot: Bot, message: Message) -> tuple[int | None, str]:
        """Resolve sender even when `is_heading` is False (follow-up consecutive messages)."""
        chat_key = str(message.chat_identifier or "")
        if message.sender_id is not None or message.sender_username:
            sender = (message.sender_id, message.sender_username or "")
            if not _is_system_funpay_notification(message, sender[0], sender[1], ""):
                self._last_sender_by_chat[chat_key] = sender
            return sender

        cached = self._last_sender_by_chat.get(chat_key)
        if cached is not None:
            return cached

        # Fallback: inspect chat history backwards (newest -> oldest) skipping FunPay alerts
        if message.chat_id is not None:
            try:
                history = await bot.get_chat_history(chat_id=message.chat_id)
                for msg in reversed(history):
                    if msg.id <= message.id and (msg.sender_id is not None or msg.sender_username):
                        if _is_system_funpay_notification(msg, msg.sender_id, msg.sender_username or "", msg.text or ""):
                            continue
                        sender = (msg.sender_id, msg.sender_username or "")
                        self._last_sender_by_chat[chat_key] = sender
                        return sender
            except Exception as exc:
                logger.debug("Could not fetch chat history for sender lookup: %s", exc)

        return (None, str(message.chat_name or ""))

    async def _is_from_self(self, bot: Bot, message: Message, sender_id: int | None) -> bool:
        if await bot.storage.is_message_sent_by_bot(message.id):
            return True
        if sender_id is not None and bot.initialized and sender_id == bot.userid:
            return True
        return False

    async def _handle_owner_manual_message(self, message: Message, msg_text: str) -> None:
        """Silence AI for this chat when the owner manually types a reply on FunPay."""
        chat_id = message.chat_identifier
        if chat_id is None:
            return
        chat_key = str(chat_id)
        self.cancel_chat_batch(chat_key)
        set_chat_human_takeover(self.assistant.store, chat_key, seconds=HUMAN_TAKEOVER_SECONDS)
        logger.info(
            "Владелец сам ответил в чате %s — ИИ переведён в тишину на %d мин",
            chat_key,
            HUMAN_TAKEOVER_SECONDS // 60,
        )
        if msg_text:
            for buyer in self.assistant.store.list_recent_buyers(50):
                if buyer.get("last_chat_id") == chat_key:
                    self.assistant.store.add_message(
                        buyer_key=buyer["buyer_key"],
                        chat_id=chat_key,
                        role="assistant",
                        text=msg_text,
                        sender_name="Продавец",
                        funpay_msg_id=message.id,
                    )
                    break

    async def _fetch_lot_context(self, bot: Bot, sender_id: int | None) -> str | None:
        if sender_id is None:
            return None
        try:
            info = await bot.get_currently_viewing_offer(user_id=sender_id)
            if isinstance(info, CurrentlyViewingOfferInfo) and info.title:
                base = f"Покупатель сейчас смотрит лот #{info.id}: {info.title}"
                offer_id = getattr(info, "id", None)
                if isinstance(offer_id, int):
                    now = time.time()
                    cached = self._offer_details_cache.get(offer_id)
                    if cached and (now - cached[0]) < 600:
                        details = cached[1]
                    else:
                        details = await fetch_offer_details_summary(bot, offer_id)
                        self._offer_details_cache[offer_id] = (now, details)
                    if details:
                        base += "\nХарактеристики и описание этого лота:\n- " + "\n- ".join(details[:6])
                return base
        except Exception as exc:
            logger.debug("Failed to fetch currently viewing offer for %s: %s", sender_id, exc)
        return None

    def _is_exception_user(self, sender_id: int | None, sender_username: str) -> bool:
        exceptions = set(self.settings.funpay_exception_users)
        if not exceptions:
            return False
        if sender_username and sender_username.strip().lower() in exceptions:
            return True
        if sender_id is not None and str(sender_id) in exceptions:
            return True
        return False

    def _is_ignored_purchase_seller(self, sender_id: int | None, sender_username: str) -> bool:
        if self._is_exception_user(sender_id, sender_username):
            return False
        if sender_id is not None and sender_id in self._ignored_seller_ids:
            return True
        uname = sender_username.strip().lower()
        return bool(uname and uname in self._ignored_seller_usernames)

    async def _refresh_counterparties(self, bot: Bot, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_counterparties_sync) < 900:
            return
        try:
            sales_ids: set[int] = set()
            sales_names: set[str] = set()
            sales_batch = await bot.get_sales()
            for order in sales_batch.orders:
                cp = getattr(order, "counterparty", None)
                if cp is not None:
                    if getattr(cp, "id", None) is not None:
                        sales_ids.add(int(cp.id))
                    if getattr(cp, "username", None):
                        sales_names.add(str(cp.username).strip().lower())

            purchase_ids: set[int] = set()
            purchase_names: set[str] = set()
            from_id: str | None = None
            for _ in range(5):
                batch = await bot.get_purchases(from_order_id=from_id)
                for order in batch.orders:
                    cp = getattr(order, "counterparty", None)
                    if cp is not None:
                        if getattr(cp, "id", None) is not None:
                            purchase_ids.add(int(cp.id))
                        if getattr(cp, "username", None):
                            purchase_names.add(str(cp.username).strip().lower())
                if not getattr(batch, "has_more", False) or not getattr(batch, "next_order_id", None):
                    break
                from_id = batch.next_order_id

            self._sales_buyer_ids = sales_ids
            self._sales_buyer_usernames = sales_names
            self._ignored_seller_ids = purchase_ids - sales_ids
            self._ignored_seller_usernames = purchase_names - sales_names
            self._last_counterparties_sync = now
            logger.info(
                "Фильтр продавцов обновлён: игнорируем %d продавцов из покупок (исключения: %s)",
                len(self._ignored_seller_usernames),
                ", ".join(self.settings.funpay_exception_users) or "нет",
            )
        except Exception as exc:
            logger.warning("Не удалось обновить список покупок/продаж: %s", exc)

    async def on_new_purchase(self, event: NewPurchaseEvent, bot: Bot) -> None:
        """Automatically add seller from a brand new purchase to ignore list (unless exception)."""
        try:
            preview = await event.get_order_preview()
            cp = getattr(preview, "counterparty", None)
            if cp is None:
                return
            cid = getattr(cp, "id", None)
            cname = str(getattr(cp, "username", "") or "").strip().lower()
            if self._is_exception_user(cid, cname):
                return
            if cid is not None and cid not in self._sales_buyer_ids:
                self._ignored_seller_ids.add(int(cid))
            if cname and cname not in self._sales_buyer_usernames:
                self._ignored_seller_usernames.add(cname)
            logger.info("Добавлен продавец из новой покупки в игнор-лист: %s", cname or cid)
        except Exception as exc:
            logger.debug("Could not process NewPurchaseEvent counterparty: %s", exc)

    async def _download_image(self, url: str) -> tuple[bytes, str, str] | None:
        """Download a FunPay chat image and return `(raw_bytes, ext, data_url)`."""
        try:
            timeout = aiohttp.ClientTimeout(total=15)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.warning("Failed to download image %s: HTTP %s", url, resp.status)
                        return None
                    data = await resp.content.read(MAX_IMAGE_BYTES + 1)
                    if not data or len(data) > MAX_IMAGE_BYTES:
                        logger.warning("Skipped image %s (empty or >8MB)", url)
                        return None
                    data_url, ext = bytes_to_data_url(data, resp.headers.get("Content-Type"))
                    return data, ext, data_url
        except Exception as exc:
            logger.warning("Error downloading image %s: %s", url, exc)
            return None

    async def _send_delayed_order_greeting(
        self,
        bot: Bot,
        chat_id: int | str,
        order_id: str,
        auto_delivered: bool,
        custom_body: str = "",
    ) -> None:
        await asyncio.sleep(4.0)
        chat_key = str(chat_id)
        if self.settings.dry_run:
            return
        if get_chat_takeover_remaining(self.assistant.store, chat_key) > 0:
            return
        if custom_body.strip():
            body = custom_body.strip()
        else:
            if self.bridge and (self.bridge.paused or not self.bridge.auto_greet_enabled):
                return
            body = (
                f"Спасибо за заказ #{order_id}! Товар с автовыдачей уже отправлен — "
                "если будут вопросы по запуску или настройке, напишите сюда, помогу!"
                if auto_delivered
                else f"Спасибо за заказ #{order_id}! Напишите, пожалуйста, нужные детали в этот чат — скоро всё оформим!"
            )
        prefix = self.settings.funpay_reply_prefix
        text = sanitize_for_funpay(f"{prefix}\n{body}" if prefix else body)
        try:
            await bot.send_message(chat_id=chat_id, text=text)
            self.assistant.store.set_setting(f"greeted_order_{order_id}", "1")
        except Exception as exc:
            logger.debug("Failed to send greeting for order %s: %s", order_id, exc)

    async def _send_delayed_order_thanks(
        self,
        bot: Bot,
        chat_id: int | str,
        order_id: str,
    ) -> None:
        await asyncio.sleep(5.0)
        chat_key = str(chat_id)
        if self.settings.dry_run:
            return
        if self.assistant.store.get_setting(f"thanked_order_{order_id}", "") == "1":
            return
        if self.bridge and (self.bridge.paused or not self.bridge.auto_thank_enabled):
            return
        if get_chat_takeover_remaining(self.assistant.store, chat_key) > 0:
            return
        body = (
            f"Спасибо за подтверждение заказа #{order_id}! "
            "Если всё прошло отлично и есть минутка — буду очень рад вашему отзыву!"
        )
        prefix = self.settings.funpay_reply_prefix
        text = sanitize_for_funpay(f"{prefix}\n{body}" if prefix else body)
        try:
            await bot.send_message(chat_id=chat_id, text=text)
            self.assistant.store.set_setting(f"thanked_order_{order_id}", "1")
        except Exception as exc:
            logger.debug("Failed to send thank-you for order %s: %s", order_id, exc)

    async def on_new_sale(self, event: NewSaleEvent, bot: Bot) -> None:
        """Record new sale, notify Telegram, and optionally greet buyer in order chat."""
        try:
            preview = await event.get_order_preview()
            event_chat_id = (
                getattr(getattr(event, "message", None), "chat_identifier", None)
                or getattr(getattr(event, "message", None), "chat_id", None)
            )
            await self._process_sale_preview(preview, bot, event=event, event_chat_id=event_chat_id)
        except Exception as exc:
            logger.exception("Could not process NewSaleEvent: %s", exc)

    async def _process_sale_preview(
        self,
        preview: object,
        bot: Bot,
        *,
        event: object | None = None,
        event_chat_id: int | str | None = None,
    ) -> bool:
        """Process a paid sale from either real-time `NewSaleEvent` or background catch-up reconciliation."""
        order_id = str(getattr(preview, "id", "") or "").strip()
        if not order_id:
            return False
        cp = getattr(preview, "counterparty", None)
        buyer_name = str(getattr(cp, "username", "") or "Покупатель")
        buyer_id = getattr(cp, "id", None)
        title = str(getattr(preview, "title", "") or "")
        total = getattr(preview, "total", None)
        total_val = getattr(total, "value", None)
        total_char = str(getattr(total, "character", "₽") or "₽")
        total_float = float(total_val) if isinstance(total_val, (int, float)) else None
        total_text = f"{total_val} {total_char}" if total_val is not None else "—"

        order_chat_id: int | str | None = event_chat_id
        auto_delivered = False
        order_sub_id: int | None = None
        fallback_amt, fallback_nick = _parse_title_amount_and_nick(title)
        order_amount: int = fallback_amt
        order_short_title: str = title
        initial_nick: str = fallback_nick

        order_page = await self._fetch_order_page_safe(event, bot, order_id)
        if order_page is not None:
            page_chat_id = getattr(getattr(order_page, "chat", None), "id", None)
            if page_chat_id is not None:
                order_chat_id = page_chat_id
            auto_delivered = bool(getattr(order_page, "delivered_goods", None))
            order_sub_id = getattr(order_page, "order_subcategory_id", None)
            raw_amt = getattr(order_page, "amount", None)
            if isinstance(raw_amt, int) and raw_amt > 0:
                order_amount = raw_amt
            short_d = getattr(order_page, "short_description", None)
            if short_d:
                order_short_title = str(short_d)
            order_data = getattr(order_page, "data", None)
            if isinstance(order_data, dict):
                for key_name in ("имя персонажа", "ник", "никнейм", "username", "nickname", "character name"):
                    val = str(order_data.get(key_name) or "").strip()
                    if val and val not in {"-", "—", "none"}:
                        initial_nick = val
                        break

        if order_chat_id is None and buyer_name and callable(getattr(bot, "get_chat_by_name", None)):
            try:
                found_chat = await bot.get_chat_by_name(buyer_name)
                if found_chat is not None:
                    order_chat_id = getattr(found_chat, "id", None)
            except Exception as exc:
                logger.debug("Fallback get_chat_by_name(%s) failed: %s", buyer_name, exc)

        self.assistant.store.record_sale(
            order_id=order_id,
            buyer_name=buyer_name,
            title=title,
            total_value=total_float,
            currency=total_char,
        )
        if buyer_id is not None:
            bkey = f"fp_user:{int(buyer_id)}"
            self.assistant.store.upsert_buyer(
                bkey,
                username=buyer_name,
                user_id=int(buyer_id),
                chat_id=str(order_chat_id) if order_chat_id is not None else "",
            )
            self.assistant.store.add_memory(
                scope="buyer",
                buyer_key=bkey,
                fact_key=f"order_{order_id}",
                content=f"Купил «{title}» (заказ #{order_id}, сумма {total_text})",
                tags=["заказ", "покупка"],
                importance=5,
            )

        if self.bridge:
            await self.bridge.notify_new_sale(
                order_id=order_id,
                buyer_name=buyer_name,
                title=title,
                total_text=total_text,
                chat_id=str(order_chat_id) if order_chat_id is not None else None,
            )

        custom_post_msg = ""
        matched_offer_id: int | None = None
        lookup_title = order_short_title or title
        if self.bridge and lookup_title:
            matched = self.bridge.find_offer_by_title(lookup_title, sub_id=order_sub_id) or self.bridge.find_offer_by_title(title, sub_id=order_sub_id)
            if matched:
                oid = int(matched["offer_id"])
                matched_offer_id = oid
                sid = int(matched["sub_id"])
                custom_post_msg = self.bridge.get_lot_post_message(oid)
                if matched.get("auto_delivery"):
                    try:
                        refilled = await self.bridge.auto_refill_offer_if_needed(sid, oid, target_count=500)
                        stock_info = refilled or await get_offer_stock_info(bot, sid, oid)
                        if stock_info.auto_delivery and len(stock_info.secret_lines) <= 2:
                            await self.bridge.notify_low_stock([stock_info])
                    except Exception:
                        pass

        vip_sale_res = None
        if order_chat_id is not None:
            vip_sale_res = await self.vip.handle_new_sale(
                order_id=order_id,
                offer_id=matched_offer_id,
                buyer_name=buyer_name,
                buyer_chat_id=str(order_chat_id),
                offer_title=lookup_title,
                quantity=order_amount,
                initial_nick=initial_nick,
            )
        if vip_sale_res is not None:
            self.assistant.store.set_setting(f"greeted_order_{order_id}", "1")
            bmsg = sanitize_for_funpay(vip_sale_res["buyer_message"])
            if bmsg:
                if self.settings.dry_run:
                    logger.info("[DRY_RUN] VIP sale msg to %s:\n%s", order_chat_id, bmsg)
                else:
                    try:
                        await bot.send_message(chat_id=order_chat_id, text=bmsg)
                    except Exception as exc:
                        logger.warning("Failed to send VIP sale message to %s: %s", order_chat_id, exc)
            if self.bridge and vip_sale_res.get("admin_notice"):
                await self.bridge.notify_vip_event(
                    vip_sale_res["admin_notice"],
                    rental=vip_sale_res.get("rental"),
                    show_manual_confirm=bool(vip_sale_res.get("needs_manual")),
                )
            return True

        if (
            order_chat_id is not None
            and (custom_post_msg or not self.bridge or self.bridge.auto_greet_enabled)
            and self.assistant.store.get_setting(f"greeted_order_{order_id}", "") != "1"
        ):
            asyncio.create_task(
                self._send_delayed_order_greeting(
                    bot,
                    order_chat_id,
                    order_id,
                    auto_delivered,
                    custom_body=custom_post_msg,
                )
            )
        return False

    def _sync_refunded_orders_from_sales(self, sales: object) -> int:
        """Remove refunded queue items and auto-close stale COMPLETED stuck rentals (`pending_manual`/`revoke_failed`)."""
        cleared = 0
        now = time.time()
        freed_server_ids: set[int] = set()
        for o in (getattr(sales, "orders", None) or [])[:50]:
            st = getattr(o, "status", None)
            oid = str(getattr(o, "id", "") or "").strip()
            if not oid:
                continue
            r = self.vip.store.get_vip_rental_by_order(oid)
            if r is None:
                continue
            if st == OrderStatus.REFUNDED and r.status in {"queued", "waiting_nick", "pending_manual"}:
                self.vip.store.update_vip_rental(
                    r.id,
                    status="refunded",
                    last_error="Возвращён на FunPay (синхронизировано)",
                )
                for m in self.vip.store.list_vip_rental_members(r.id):
                    self.vip.store.update_vip_rental_member_status(m.id, "revoked")
                cleared += 1
                logger.info("💸 Удалили возвращённый заказ #%s (%s) из очереди VIP", oid, r.buyer_name)
            elif st == OrderStatus.COMPLETED and r.status in {"pending_manual", "waiting_nick", "revoke_failed"}:
                min_age = max(3600.0, float(r.duration_hours) * 3600.0)
                if (now - float(r.created_at)) >= min_age:
                    self.vip.store.update_vip_rental(
                        r.id,
                        status="expired",
                        last_error="",
                    )
                    for m in self.vip.store.list_vip_rental_members(r.id):
                        self.vip.store.update_vip_rental_member_status(m.id, "expired")
                    freed_server_ids.add(r.server_id)
                    cleared += 1
                    logger.info("🧹 Автозакрыт старый подтверждённый заказ #%s (%s, %s)", oid, r.buyer_name, r.status)
        self._pending_freed_servers = getattr(self, "_pending_freed_servers", set()) | freed_server_ids
        return cleared

    async def _seed_preboot_orders(self, bot: Bot) -> None:
        """Mark old pre-boot PAID orders as skipped for catch-up and purge already-refunded queue entries."""
        getter = getattr(bot, "get_sales", None)
        if not callable(getter):
            return
        try:
            sales = await getter()
        except Exception as exc:
            logger.debug("Pre-boot get_sales seed skipped: %s", exc)
            return
        self._sync_refunded_orders_from_sales(sales)
        for sid in list(getattr(self, "_pending_freed_servers", set())):
            self._pending_freed_servers.discard(sid)
            srv = self.vip.store.get_vip_server(sid)
            if srv is not None:
                if self.bridge:
                    await self.bridge.dispatch_next_queued(srv)
                else:
                    await self.vip.activate_next_queued_rental(srv, bot=bot)
        for o in (getattr(sales, "orders", None) or [])[:40]:
            oid = str(getattr(o, "id", "") or "").strip()
            if not oid or getattr(o, "status", None) != OrderStatus.PAID:
                continue
            if self.vip.store.get_vip_rental_by_order(oid) is not None:
                continue
            if self.assistant.store.get_setting(f"vip_merged_order_{oid}"):
                continue
            if self.assistant.store.get_setting(f"greeted_order_{oid}") == "1":
                continue
            if not _is_fresh_order_date_text(str(getattr(o, "date_text", "") or "")):
                self.assistant.store.set_setting(f"vip_preboot_order_{oid}", "1")

    async def _reconcile_recent_paid_sales(self, bot: Bot) -> int:
        """Catch any recent PAID VIP orders missed by FunPay events (e.g. 429 or brief restart)."""
        if time.time() < self._reconcile_backoff_until:
            return 0
        getter = getattr(bot, "get_sales", None)
        if not callable(getter):
            return 0
        try:
            sales = await getter()
        except Exception as exc:
            if "429" in str(exc):
                self._reconcile_backoff_until = time.time() + 180.0
            logger.debug("Order catch-up get_sales failed: %s", exc)
            return 0

        self._sync_refunded_orders_from_sales(sales)
        for sid in list(getattr(self, "_pending_freed_servers", set())):
            self._pending_freed_servers.discard(sid)
            srv = self.vip.store.get_vip_server(sid)
            if srv is not None:
                if self.bridge:
                    await self.bridge.dispatch_next_queued(srv)
                else:
                    await self.vip.activate_next_queued_rental(srv, bot=bot)
        recovered = 0
        for o in (getattr(sales, "orders", None) or [])[:15]:
            if getattr(o, "status", None) != OrderStatus.PAID:
                continue
            oid = str(getattr(o, "id", "") or "").strip()
            if not oid:
                continue
            if self.vip.store.get_vip_rental_by_order(oid) is not None:
                continue
            if self.assistant.store.get_setting(f"vip_merged_order_{oid}"):
                continue
            if self.assistant.store.get_setting(f"greeted_order_{oid}") == "1":
                continue
            if self.assistant.store.get_setting(f"vip_preboot_order_{oid}") == "1":
                continue
            title_low = str(getattr(o, "title", "") or "").lower()
            if "vip" not in title_low and "вип" not in title_low and "приват" not in title_low:
                continue
            try:
                ok = await self._process_sale_preview(o, bot)
                if ok:
                    recovered += 1
                    logger.info("♻️ Подхвачен пропущенный VIP-заказ #%s", oid)
            except Exception as exc:
                logger.debug("Failed to catch up order %s: %s", oid, exc)
            await asyncio.sleep(0.6)
        return recovered

    async def _catchup_order_by_id(
        self,
        bot: Bot,
        order_id: str,
        *,
        chat_id: int | str | None = None,
    ) -> bool:
        """Fetch and deliver a specific order ID from a verified FunPay payment alert."""
        oid = (order_id or "").strip().upper()
        if not oid:
            return False
        if self.vip.store.get_vip_rental_by_order(oid) is not None:
            return False
        if self.assistant.store.get_setting(f"vip_merged_order_{oid}"):
            return False
        # Give native NewSaleEvent ~1.5s to process first so we don't duplicate
        await asyncio.sleep(1.5)
        if self.vip.store.get_vip_rental_by_order(oid) is not None or self.assistant.store.get_setting(f"vip_merged_order_{oid}"):
            return False
        getter = getattr(bot, "get_order_page", None)
        if not callable(getter):
            return False
        try:
            page = await getter(oid)
        except Exception as exc:
            logger.debug("System-alert order catchup %s failed: %s", oid, exc)
            return False
        if page is None:
            return False
        cp = getattr(page, "counterparty", None) or getattr(page, "buyer", None)
        data = getattr(page, "data", None) or {}
        short_d = str(getattr(page, "short_description", "") or data.get("краткое описание") or "")
        cat = str(data.get("категория") or "")
        title = short_d or cat or f"Заказ #{oid}"
        preview = type(
            "_AlertPreview",
            (),
            {
                "id": oid,
                "title": title,
                "counterparty": cp,
                "total": None,
            },
        )()
        page_chat = getattr(getattr(page, "chat", None), "id", None) or chat_id
        return await self._process_sale_preview(preview, bot, event_chat_id=page_chat)

    async def _sync_chat_recent_sales(
        self,
        bot: Bot,
        *,
        chat_key: str,
        buyer_name: str,
        msg_text: str = "",
    ) -> bool:
        """On explicit payment claims (`я оплатил`), verify live FunPay sales so AI never misses paid orders."""
        now = time.time()
        if now < self._reconcile_backoff_until or (now - self._last_claim_sync_ts) < 8.0:
            return False
        getter = getattr(bot, "get_sales", None)
        if not callable(getter):
            return False
        self._last_claim_sync_ts = now
        try:
            sales = await getter()
        except Exception as exc:
            if "429" in str(exc):
                self._reconcile_backoff_until = time.time() + 180.0
            logger.debug("Payment claim sales check failed: %s", exc)
            return False

        clean_buyer = (buyer_name or "").strip().lower()
        m_oid = re.search(r"#([A-Z0-9]{5,14})", msg_text or "", re.IGNORECASE)
        mentioned_oid = m_oid.group(1).upper() if m_oid else ""
        delivered_vip_now = False

        for o in (getattr(sales, "orders", None) or [])[:25]:
            oid = str(getattr(o, "id", "") or "").strip()
            if not oid:
                continue
            cp = getattr(o, "counterparty", None)
            o_buyer = str(getattr(cp, "username", "") or "").strip().lower()
            if not ((clean_buyer and o_buyer == clean_buyer) or (mentioned_oid and oid.upper() == mentioned_oid)):
                continue

            o_title = str(getattr(o, "title", "") or "")
            o_total = getattr(o, "total", None)
            o_val = getattr(o_total, "value", None)
            o_cur = str(getattr(o_total, "character", "₽") or "₽")
            self.assistant.store.record_sale(
                order_id=oid,
                buyer_name=str(getattr(cp, "username", "") or buyer_name),
                title=o_title,
                total_value=float(o_val) if isinstance(o_val, (int, float)) else None,
                currency=o_cur,
            )

            if (
                getattr(o, "status", None) == OrderStatus.PAID
                and self.vip.store.get_vip_rental_by_order(oid) is None
                and not self.assistant.store.get_setting(f"vip_merged_order_{oid}")
            ):
                t_low = o_title.lower()
                if "vip" in t_low or "вип" in t_low or "приват" in t_low:
                    try:
                        cid_arg: int | str = int(chat_key) if str(chat_key).isdigit() else chat_key
                        if await self._process_sale_preview(o, bot, event_chat_id=cid_arg):
                            delivered_vip_now = True
                    except Exception as exc:
                        logger.debug("Payment claim VIP catchup failed for %s: %s", oid, exc)
        return delivered_vip_now

    async def _fetch_order_page_safe(self, event: object, bot: Bot, order_id: str) -> object | None:
        """Fetch OrderPage via event method if present (NewReviewEvent) or `bot.get_order_page(order_id)`."""
        getter = getattr(event, "get_order_page", None)
        if callable(getter):
            try:
                return await getter()
            except Exception as exc:
                logger.debug("event.get_order_page failed for %s: %s", order_id, exc)
        if order_id:
            bot_getter = getattr(bot, "get_order_page", None)
            if callable(bot_getter):
                try:
                    return await bot_getter(order_id)
                except Exception as exc:
                    logger.debug("bot.get_order_page(%s) failed: %s", order_id, exc)
        return None

    async def on_sale_closed(self, event: SaleClosedEvent, bot: Bot) -> None:
        """Send a polite thank-you note after order confirmation if the owner isn't handling the chat."""
        try:
            order_id = str(getattr(getattr(getattr(event, "message", None), "meta", None), "order_id", "") or "")
            if not order_id and callable(getattr(event, "get_order_preview", None)):
                preview = await event.get_order_preview()
                order_id = str(getattr(preview, "id", "") or "")
            chat_id: int | str | None = (
                getattr(getattr(event, "message", None), "chat_identifier", None)
                or getattr(getattr(event, "message", None), "chat_id", None)
            )
            order_page = await self._fetch_order_page_safe(event, bot, order_id)
            if order_page is not None:
                order_id = str(getattr(order_page, "order_id", "") or order_id)
                chat_id = getattr(getattr(order_page, "chat", None), "id", None) or chat_id
            if not order_id or chat_id is None:
                return
            if self.bridge and not self.bridge.auto_thank_enabled:
                return
            if self.assistant.store.get_setting(f"thanked_order_{order_id}", "") == "1":
                return
            asyncio.create_task(self._send_delayed_order_thanks(bot, chat_id, order_id))
        except Exception as exc:
            logger.exception("Could not process SaleClosedEvent: %s", exc)

    async def on_new_review(self, event: NewReviewEvent, bot: Bot) -> None:
        """Forward new reviews to Telegram and optionally post an AI reply to 4-5 star reviews."""
        try:
            order_page = await event.get_order_page()
            order_id = str(getattr(order_page, "order_id", "") or "")
            review = getattr(order_page, "review", None)
            if not order_id or review is None:
                return
            if getattr(review, "reply", None):
                return

            rating = getattr(review, "rating", None)
            review_text = str(getattr(review, "text", "") or "").strip()
            buyer_name = str(getattr(review, "sender_username", "") or "Покупатель")
            title = str(getattr(order_page, "short_description", "") or "")

            ai_reply_sent: str | None = None
            auto_on = not self.bridge or self.bridge.auto_review_reply_enabled
            if auto_on and not self.settings.dry_run and (rating is None or rating >= 4):
                reply_text = ""
                try:
                    resp = await self.assistant.ai.complete([
                        {
                            "role": "system",
                            "content": (
                                "Напиши короткий, дружелюбный и живой ответ продавца на отзыв покупателя на FunPay "
                                "(1-2 предложения, без Markdown и без воды)."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Товар: {title or 'заказ'}\nОценка: {rating or 5}/5\nОтзыв от {buyer_name}: {review_text or '(без текста)'}",
                        },
                    ])
                    reply_text = sanitize_for_funpay(resp.text)[:450]
                except Exception:
                    reply_text = ""
                if not reply_text:
                    reply_text = f"Спасибо большое за отзыв и заказ #{order_id}! Будем рады видеть вас снова!"
                try:
                    await bot.review(order_id=order_id, text=reply_text, rating=0)
                    ai_reply_sent = reply_text
                except Exception as exc:
                    logger.warning("Failed to reply to review for order %s: %s", order_id, exc)

            if self.bridge:
                await self.bridge.notify_new_review(
                    order_id=order_id,
                    buyer_name=buyer_name,
                    rating=rating,
                    review_text=review_text,
                    ai_reply=ai_reply_sent,
                )
                if rating is not None and rating <= 3 and self.bridge.notify_enabled:
                    await self.bridge.notify_vip_event(
                        f"🚨 <b>Низкий отзыв ({rating}★) на заказ #{order_id}!</b>\n"
                        f"Покупатель: {buyer_name}\n"
                        f"Текст: {review_text or '(без текста)'}\n"
                        f"<i>Проверьте чат — возможно, можно решить вопрос и покупатель поправит оценку!</i>"
                    )

            vip_bonus = await self.vip.process_review_bonus(order_id=order_id, rating=rating)
            if vip_bonus is not None:
                b_rental = vip_bonus.get("rental")
                order_chat_id = (
                    getattr(getattr(order_page, "chat", None), "id", None)
                    or (b_rental.buyer_chat_id if b_rental else None)
                )
                chat_msg = sanitize_for_funpay(vip_bonus.get("chat_message", ""))
                if order_chat_id and chat_msg:
                    if self.settings.dry_run:
                        logger.info("[DRY_RUN] VIP review bonus msg to %s:\n%s", order_chat_id, chat_msg)
                    else:
                        try:
                            cid: int | str = int(order_chat_id) if str(order_chat_id).isdigit() else str(order_chat_id)
                            await bot.send_message(chat_id=cid, text=chat_msg)
                        except Exception as exc:
                            logger.warning("Failed to send VIP review bonus chat message: %s", exc)
                if self.bridge and b_rental is not None:
                    b_hrs = format_duration_human(float(vip_bonus.get("bonus_hours", 1.0)))
                    notice = (
                        f"🎁 <b>Бонус за отзыв начислен!</b> (+{b_hrs})\n"
                        f"Заказ: <code>#{order_id}</code> · Roblox: <b>{b_rental.roblox_username or 'по ссылке'}</b>"
                    )
                    if vip_bonus.get("regrant_needed"):
                        notice += "\n⚠️ Аренда уже истекла — добавьте игрока обратно в Roblox и подтвердите!"
                    await self.bridge.notify_vip_event(
                        notice,
                        rental=b_rental,
                        show_manual_confirm=bool(vip_bonus.get("regrant_needed")),
                    )
        except Exception as exc:
            logger.exception("Could not process NewReviewEvent: %s", exc)

    async def _deliver_vip_chat_payload(
        self,
        *,
        bot: Bot,
        batch: _PendingBatch,
        chat_key: str,
        buyer_key: str,
        buyer_name: str,
        combined_text: str,
        msg_ids: list[int],
        reply_body: str,
    ) -> None:
        self.assistant.store.upsert_buyer(
            buyer_key,
            username=buyer_name,
            user_id=batch.sender_id,
            chat_id=chat_key,
        )
        self.assistant.store.add_message(
            buyer_key=buyer_key,
            chat_id=chat_key,
            role="user",
            text=combined_text,
            sender_name=buyer_name,
            funpay_msg_id=msg_ids[0] if msg_ids else None,
        )
        if reply_body:
            if self.settings.dry_run:
                logger.info("[DRY_RUN] VIP reply to %s:\n%s", buyer_name, reply_body)
            else:
                try:
                    sent = await bot.send_message(chat_id=batch.chat_id, text=reply_body)
                    if sent is not None:
                        self._last_sender_by_chat[chat_key] = (bot.userid, bot.username or "")
                except Exception as exc:
                    logger.warning("Failed to send VIP reply to %s: %s", chat_key, exc)
            self.assistant.store.add_message(
                buyer_key=buyer_key,
                chat_id=chat_key,
                role="assistant",
                sender_name=self.settings.funpay_reply_prefix,
                text=reply_body,
            )

    async def _flush_batch(self, bot: Bot, chat_key: str) -> None:
        await asyncio.sleep(self.settings.debounce_seconds)

        batch = self._batches.pop(chat_key, None)
        if not batch or not batch.messages:
            return

        async with self._get_lock(chat_key):
            # Coalesce any late messages that arrived in this chat right before lock acquisition
            extra_batch = self._batches.pop(chat_key, None)
            if extra_batch and extra_batch.messages:
                if extra_batch.timer_task and not extra_batch.timer_task.done():
                    extra_batch.timer_task.cancel()
                batch.messages.extend(extra_batch.messages)
                batch.image_urls.extend(extra_batch.image_urls)

            combined_text = "\n".join(text for _, text in batch.messages if text).strip()
            msg_ids = [msg_id for msg_id, _ in batch.messages]
            if not combined_text and not batch.image_urls:
                return

            downloaded_images: list[tuple[bytes, str]] = []
            image_data_urls: list[str] = []
            for img_url in batch.image_urls[:3]:
                res = await self._download_image(img_url)
                if res is not None:
                    raw_bytes, ext, data_url = res
                    downloaded_images.append((raw_bytes, ext))
                    image_data_urls.append(data_url)

            if not combined_text and not image_data_urls:
                return

            buyer_key = (
                f"fp_user:{batch.sender_id}"
                if batch.sender_id is not None
                else f"fp_chat:{chat_key}"
            )
            buyer_name = batch.sender_username or f"Покупатель {batch.sender_id or chat_key}"
            try:
                lot_context = await asyncio.wait_for(
                    self._fetch_lot_context(bot, batch.sender_id),
                    timeout=2.5,
                )
            except Exception:
                lot_context = None

            logger.info(
                "Incoming message batch from %s (chat=%s, imgs=%d): %s",
                buyer_name,
                chat_key,
                len(image_data_urls),
                (combined_text or "[скриншот]").replace("\n", " | "),
            )

            paused = bool(self.bridge and self.bridge.paused)
            takeover_rem = get_chat_takeover_remaining(self.assistant.store, chat_key)

            # Buyer `/время` (or `/dhtvz` wrong-layout) returns live remaining VIP time & queue ETA immediately
            if combined_text and not paused and re.fullmatch(r"[/!](?:время|time|dhtvz)", combined_text.strip(), re.IGNORECASE):
                status_text = sanitize_for_funpay(self.vip.build_chat_time_status(chat_key))
                await self._deliver_vip_chat_payload(
                    bot=bot,
                    batch=batch,
                    chat_key=chat_key,
                    buyer_key=buyer_key,
                    buyer_name=buyer_name,
                    combined_text=combined_text,
                    msg_ids=msg_ids,
                    reply_body=status_text,
                )
                return

            # Buyer `/ссылка` (or `/ccskrf` wrong-layout) resends active VIP link immediately
            if combined_text and not paused and (
                re.fullmatch(r"[/!](?:ссылк\w*|link|ccskrf)", combined_text.strip(), re.IGNORECASE)
                or re.search(r"(?:скинь|дай|повтори|пришли)\s+(?:ещ[её]\s+раз\s+)?(?:ту\s+же\s+)?ссылк\w*(?:\s+ещ[её]\s+раз)?", combined_text, re.IGNORECASE)
            ):
                link_text = await self.vip.build_chat_link_resend(chat_key)
                if link_text:
                    await self._deliver_vip_chat_payload(
                        bot=bot,
                        batch=batch,
                        chat_key=chat_key,
                        buyer_key=buyer_key,
                        buyer_name=buyer_name,
                        combined_text=combined_text,
                        msg_ids=msg_ids,
                        reply_body=sanitize_for_funpay(link_text),
                    )
                    return

            # Automatic refund & waitlist/queue removal for unstarted VIP orders (`queued` / `waiting_nick` / `pending_manual`)
            if combined_text and not paused and is_refund_request_text(combined_text):
                refund_res = await self.vip.process_refund_request(
                    chat_id=chat_key,
                    bot=bot,
                    dry_run=self.settings.dry_run,
                )
                if refund_res is not None:
                    reply_body = sanitize_for_funpay(refund_res.get("buyer_message", ""))
                    await self._deliver_vip_chat_payload(
                        bot=bot,
                        batch=batch,
                        chat_key=chat_key,
                        buyer_key=buyer_key,
                        buyer_name=buyer_name,
                        combined_text=combined_text,
                        msg_ids=msg_ids,
                        reply_body=reply_body,
                    )
                    if self.bridge and refund_res.get("admin_notice"):
                        await self.bridge.notify_vip_event(
                            refund_res["admin_notice"],
                            rental=refund_res.get("rental"),
                        )
                    return

            # Paid VIP waiting_nick delivery stays active even if the owner replied manually pre-sale.
            if combined_text:
                vip_nick_res = await self.vip.process_buyer_nick_message(
                    chat_id=chat_key,
                    text=combined_text,
                )
                if vip_nick_res is not None:
                    reply_body = sanitize_for_funpay(vip_nick_res.get("buyer_message", ""))
                    await self._deliver_vip_chat_payload(
                        bot=bot,
                        batch=batch,
                        chat_key=chat_key,
                        buyer_key=buyer_key,
                        buyer_name=buyer_name,
                        combined_text=combined_text,
                        msg_ids=msg_ids,
                        reply_body=reply_body,
                    )
                    if self.bridge and vip_nick_res.get("admin_notice"):
                        await self.bridge.notify_vip_event(
                            vip_nick_res["admin_notice"],
                            rental=vip_nick_res.get("rental"),
                            show_manual_confirm=bool(vip_nick_res.get("needs_manual")),
                        )
                    return

            if not paused and combined_text and _PAYMENT_CLAIM_RE.search(combined_text):
                if await self._sync_chat_recent_sales(
                    bot,
                    chat_key=chat_key,
                    buyer_name=buyer_name,
                    msg_text=combined_text,
                ):
                    return

            if paused or takeover_rem > 0:
                self.assistant.store.upsert_buyer(
                    buyer_key,
                    username=buyer_name,
                    user_id=batch.sender_id,
                    chat_id=chat_key,
                )
                self.assistant.store.add_message(
                    buyer_key=buyer_key,
                    chat_id=chat_key,
                    role="user",
                    text=combined_text or "[Скриншот]",
                    sender_name=buyer_name,
                    funpay_msg_id=msg_ids[0] if msg_ids else None,
                )
                if self.bridge:
                    await self.bridge.notify_buyer_message(
                        chat_id=chat_key,
                        buyer_name=buyer_name,
                        user_text=combined_text or "[Скриншот]",
                        ai_reply=None,
                        images=downloaded_images,
                        lot_context=lot_context,
                        takeover_remaining_sec=takeover_rem,
                    )
                logger.info(
                    "Skip AI reply for chat %s (paused=%s, takeover=%.0fs)",
                    chat_key,
                    paused,
                    takeover_rem,
                )
                return

            try:
                outcome = await self.assistant.handle_buyer_message(
                    buyer_key=buyer_key,
                    chat_id=chat_key,
                    buyer_name=buyer_name,
                    user_text=combined_text,
                    buyer_user_id=batch.sender_id,
                    funpay_msg_ids=msg_ids,
                    lot_context=lot_context,
                    image_data_urls=image_data_urls or None,
                    extract_memory=False,
                )
            except Exception as exc:
                logger.exception("Failed to generate AI reply for chat %s: %s", chat_key, exc)
                return

            self._spawn_bg(
                self.assistant.extract_memories_background(
                    buyer_key=buyer_key,
                    latest_user_text=combined_text or "[Скриншот]",
                    latest_assistant_text=outcome.reply_text,
                )
            )

            if outcome.memory_updates:
                logger.info("Memory updates for %s: %s", buyer_name, "; ".join(outcome.memory_updates))

            final_text = outcome.reply_text
            prefix = self.settings.funpay_reply_prefix
            if prefix and not final_text.startswith(prefix):
                final_text = sanitize_for_funpay(f"{prefix}\n{final_text}")

            if self.settings.dry_run:
                logger.info(
                    "[DRY_RUN] Would send to %s (model=%s, mem=%d+%d):\n%s",
                    buyer_name,
                    outcome.model_used,
                    outcome.recalled_buyer_count,
                    outcome.recalled_global_count,
                    final_text,
                )
                if self.bridge:
                    await self.bridge.notify_buyer_message(
                        chat_id=chat_key,
                        buyer_name=buyer_name,
                        user_text=combined_text or "[Скриншот]",
                        ai_reply=f"[DRY_RUN] {final_text}",
                        images=downloaded_images,
                        lot_context=lot_context,
                        needs_human=outcome.needs_human,
                    )
                return

            try:
                if get_chat_takeover_remaining(self.assistant.store, chat_key) > 0:
                    logger.info("Owner intervened during AI generation for chat %s — dropping AI reply", chat_key)
                    return
                if self.bridge and self.bridge.paused:
                    return
                prev_reply = self._last_ai_reply_by_chat.get(chat_key)
                if prev_reply and (time.time() - prev_reply[0]) < 15.0 and prev_reply[1] == final_text:
                    logger.info("Skipping duplicate AI reply to chat %s within 15s", chat_key)
                    return
                sent = await bot.send_message(chat_id=batch.chat_id, text=final_text)
                self._last_ai_reply_by_chat[chat_key] = (time.time(), final_text)
                if sent is not None:
                    self._last_sender_by_chat[chat_key] = (bot.userid, bot.username or "")
                logger.info(
                    "Sent AI reply to %s (model=%s, mem=%d+%d)",
                    buyer_name,
                    outcome.model_used,
                    outcome.recalled_buyer_count,
                    outcome.recalled_global_count,
                )
                if self.bridge:
                    await self.bridge.notify_buyer_message(
                        chat_id=chat_key,
                        buyer_name=buyer_name,
                        user_text=combined_text or "[Скриншот]",
                        ai_reply=final_text,
                        images=downloaded_images,
                        lot_context=lot_context,
                        needs_human=outcome.needs_human,
                    )
            except Exception as exc:
                logger.exception("Failed to send FunPay message to chat %s: %s", chat_key, exc)

    async def on_new_message(self, event: NewMessageEvent, bot: Bot) -> None:
        """Handle incoming FunPay non-system chat message with per-chat debouncing."""
        message = event.message
        if not _is_private_chat(message):
            return

        msg_text = (message.text or "").strip()
        msg_image = (message.image_url or "").strip()
        if not msg_text and not msg_image:
            logger.debug("Skipping empty message %s in chat %s", message.id, message.chat_identifier)
            return

        if _is_system_funpay_notification(message, msg_text=msg_text):
            if msg_text and _is_verified_system_sender(message):
                m_paid = _PAID_NOTICE_RE.search(msg_text)
                if m_paid:
                    self._spawn_bg(self._catchup_order_by_id(bot, m_paid.group(1), chat_id=message.chat_identifier))
            logger.debug("Skipping FunPay system notification in chat %s: %s", message.chat_identifier, msg_text[:80])
            return

        # Ignore auto-replies from another AI bot to prevent infinite bot-to-bot loops
        clean_head = msg_text.lstrip("\u2061\u200b\u200c\u200d🤖 ")
        if clean_head.startswith("[AI-ассистент]"):
            logger.info("Пропускаем авто-сообщение чужого AI-бота в чате %s", message.chat_identifier)
            return

        if self.assistant.store.has_funpay_message(message.id):
            return

        sender_id, sender_username = await self._resolve_sender(bot, message)
        if _is_system_funpay_notification(message, sender_id, sender_username, msg_text):
            if msg_text and _is_verified_system_sender(message, sender_id, sender_username):
                m_paid = _PAID_NOTICE_RE.search(msg_text)
                if m_paid:
                    self._spawn_bg(self._catchup_order_by_id(bot, m_paid.group(1), chat_id=message.chat_identifier))
            logger.debug("Skipping FunPay notification after sender resolution in chat %s", message.chat_identifier)
            return
        if await bot.storage.is_message_sent_by_bot(message.id):
            return
        if sender_id is not None and bot.initialized and sender_id == bot.userid:
            await self._handle_owner_manual_message(message, msg_text)
            return

        if time.time() - self._last_counterparties_sync >= 900:
            self._spawn_bg(self._refresh_counterparties(bot))
        if self._is_ignored_purchase_seller(sender_id, sender_username):
            logger.info(
                "Игнорируем сообщение от продавца (из ваших покупок): %s (id=%s)",
                sender_username or message.chat_name,
                sender_id,
            )
            return

        chat_id = message.chat_identifier
        if chat_id is None:
            return
        chat_key = str(chat_id)

        async with self._get_ingress_lock(chat_key):
            batch = self._batches.get(chat_key)
            if batch is None:
                batch = _PendingBatch(
                    chat_id=chat_id,
                    chat_name=str(message.chat_name or ""),
                    sender_id=sender_id,
                    sender_username=sender_username,
                )
                self._batches[chat_key] = batch
            else:
                if batch.sender_id is None and sender_id is not None:
                    batch.sender_id = sender_id
                if not batch.sender_username and sender_username:
                    batch.sender_username = sender_username
                if batch.timer_task and not batch.timer_task.done():
                    batch.timer_task.cancel()

            batch.messages.append((message.id, msg_text))
            if msg_image:
                batch.image_urls.append(msg_image)
            batch.timer_task = asyncio.create_task(self._flush_batch(bot, chat_key))

    async def run(self) -> None:
        """Start FunPay bot polling loop."""
        if not self.settings.funpay_golden_key:
            raise ValueError(
                "FUNPAY_GOLDEN_KEY не задан в .env. "
                "Укажите golden_key для запуска на FunPay или используйте `python main.py --cli` для теста."
            )

        bot = Bot(golden_key=self.settings.funpay_golden_key, proxy=self.settings.funpay_proxy)
        await bot.update()
        if self.bridge:
            self.bridge.attach_funpay_bot(bot)
        logger.info(
            "Авторизация FunPay успешна: %s (id=%s) | DRY_RUN=%s | Модель=%s",
            bot.username,
            bot.userid,
            self.settings.dry_run,
            self.settings.ai_model,
        )

        purged = self.assistant.store.purge_memories_by_substrings(
            (
                "сервер общий",
                "другие арендаторы",
                "почти пустой",
                "пусто или почти",
                "пустой или почти",
                "13:10",
                "рабочее время",
                "через друзей",
                "в друзья",
                "заявку в друзья",
                "доступ идёт через",
                "добавить в друзья",
                "private servers",
                "servers -> private",
                "простенький скрипт",
                "скрипт на python",
                "скрипт на пайтон",
            )
        )
        if purged:
            logger.info("Очищено устаревших записей памяти (про общий сервер): %d", purged)

        catalog_path = self.settings.shop_knowledge_path.parent / "lots_catalog.md"
        # Seed VIP bindings immediately (0ms) from DB cache or local lots_catalog.md so event loop starts without 45s delay
        cached_idx = load_lots_index(self.assistant.store)
        if not cached_idx and catalog_path.exists():
            try:
                seed_idx: list[dict[str, object]] = []
                for line in catalog_path.read_text(encoding="utf-8").splitlines():
                    m_lot = re.match(r"^-\s*\[#(\d+)\]\s*(.+?)(?:\s+—\s+.+)?$", line.strip())
                    if m_lot:
                        seed_idx.append({"offer_id": int(m_lot.group(1)), "title": m_lot.group(2), "sub_name": ""})
                cached_idx = seed_idx
            except Exception as exc:
                logger.debug("Failed to seed VIP lots from %s: %s", catalog_path, exc)
        if cached_idx:
            vip_created, vip_bound = self.vip.sync_servers_from_lots_index(cached_idx, only_missing=True)
            if vip_created or vip_bound:
                logger.info(
                    "Мгновенная пред-привязка VIP на старте: серверов=%d, привязок=%d",
                    vip_created,
                    vip_bound,
                )

        mig_s, mig_r = self.vip.migrate_all_to_link_mode()
        if mig_s or mig_r:
            logger.info("Переключено на режим VIP-ссылки с регенерацией: серверов=%d, лотов=%d", mig_s, mig_r)

        async def _startup_background_sync() -> None:
            """Sync full offer catalog and counterparty list in background without blocking listen_events."""
            try:
                count = await sync_profile_lots(bot, catalog_path, store=self.assistant.store)
                logger.info("Фоновая синхронизация лотов завершена (%s): %d", catalog_path, count)
                vip_c, vip_b = self.vip.sync_servers_from_lots_index(
                    load_lots_index(self.assistant.store),
                    only_missing=True,
                )
                if vip_c or vip_b:
                    logger.info("Допривязка VIP после фоновой синхронизации: серверов=%d, лотов=%d", vip_c, vip_b)
            except Exception as exc:
                logger.warning("Не удалось автоматически загрузить лоты профиля: %s", exc)
            await self._seed_preboot_orders(bot)
            try:
                rbx_sync = await self.vip.sync_roblox_vip_servers_and_links()
                if rbx_sync.get("found"):
                    logger.info("Roblox VIP синхронизация на старте: %s", rbx_sync)
            except Exception as exc:
                logger.debug("Startup Roblox VIP link sync skipped: %s", exc)
            self._last_roblox_sync_ts = time.time()
            await self._refresh_counterparties(bot, force=True)

        startup_sync_task = asyncio.create_task(_startup_background_sync())

        async def _smart_monitor_loop() -> None:
            """Check per-category FunPay raise timers every 30s and watch lot changes every 15m."""
            while True:
                await asyncio.sleep(30)
                if self.bridge and self.bridge.auto_raise_enabled:
                    try:
                        raised, _ = await raise_profile_categories(bot, self.assistant.store, due_only=True)
                        if raised:
                            logger.info("Подняты лоты по таймингу: %s", ", ".join(raised))
                            await self.bridge.notify_lots_raised(raised)
                    except Exception as exc:
                        logger.debug("Smart raise tick failed: %s", exc)

                watch_on = True if not self.bridge else self.bridge.lots_watch_enabled
                if watch_on:
                    raw_ts = self.assistant.store.get_setting(LOTS_LAST_WATCH_SETTING_KEY, "0")
                    last_ts = int(raw_ts) if raw_ts.isdigit() else 0
                    if time.time() - last_ts >= 15 * 60:
                        try:
                            cnt, changes = await sync_and_watch_lots(bot, catalog_path, self.assistant.store)
                            logger.info("Слежка за лотами: проверено %d шт., изменений: %d", cnt, len(changes))
                            self.vip.sync_servers_from_lots_index(
                                load_lots_index(self.assistant.store),
                                only_missing=True,
                            )
                            if changes and self.bridge:
                                await self.bridge.notify_lot_changes(changes, cnt)
                            if self.bridge:
                                await self.bridge.check_and_notify_low_stock(threshold=2)
                        except Exception as exc:
                            logger.debug("Lots watch tick failed: %s", exc)

                try:
                    to_remind, to_expire = await self.vip.find_due_events()
                    lots_idx = load_lots_index(self.assistant.store) if to_remind else []
                    for rental, server in to_remind:
                        self.assistant.store.update_vip_rental(rental.id, reminded_at=time.time())
                        if rental.buyer_chat_id:
                            bonus_h = self.vip.get_review_bonus_hours()
                            rem_hint = ""
                            if not rental.review_bonus_granted and bonus_h > 0:
                                rem_hint = f"\n🎁 Успейте оставить отзыв 5★ прямо сейчас — бот сразу добавит +{format_duration_human(bonus_h)} к таймеру!"
                            upsell_line = self.vip.build_expiry_upsell_text(server.id, lots_idx)
                            msg = (
                                f"⏳ Напоминание: ваша аренда VIP-сервера «{server.name}» скоро заканчивается! "
                                f"Проверить остаток можно командой /время.{upsell_line}{rem_hint}"
                            )
                            if self.bridge:
                                await self.bridge.send_funpay_bot_message(rental.buyer_chat_id, msg)
                            elif not self.settings.dry_run:
                                cid = int(rental.buyer_chat_id) if rental.buyer_chat_id.isdigit() else rental.buyer_chat_id
                                await bot.send_message(chat_id=cid, text=sanitize_for_funpay(msg))

                    for rental, server in to_expire:
                        res = await self.vip.revoke_rental_access(rental, server)
                        if res.ok:
                            updated = self.assistant.store.update_vip_rental(rental.id, status="expired", last_error="")
                            if rental.buyer_chat_id:
                                end_msg = self.vip.build_expiry_buyer_message(rental, server)
                                if self.bridge:
                                    await self.bridge.send_funpay_bot_message(rental.buyer_chat_id, end_msg)
                                elif not self.settings.dry_run:
                                    cid = int(rental.buyer_chat_id) if rental.buyer_chat_id.isdigit() else rental.buyer_chat_id
                                    await bot.send_message(chat_id=cid, text=sanitize_for_funpay(end_msg))
                            if self.bridge and self.bridge.notify_enabled:
                                extra = f"\n🔄 Новая ссылка: <code>{res.new_invite_link}</code>" if res.new_invite_link else ""
                                await self.bridge.notify_vip_event(
                                    f"⏹ <b>VIP-аренда завершена</b>\n"
                                    f"Сервер: <b>{server.name}</b> · Игрок: <b>{rental.roblox_username or rental.buyer_name}</b>\n"
                                    f"Итог: {res.detail}{extra}",
                                    rental=updated,
                                )
                            if self.bridge:
                                await self.bridge.dispatch_next_queued(server)
                            else:
                                next_q = await self.vip.activate_next_queued_rental(server, bot=bot)
                                if next_q is not None and not self.settings.dry_run:
                                    q_chat = getattr(next_q.get("rental"), "buyer_chat_id", None)
                                    q_msg = sanitize_for_funpay(next_q.get("buyer_message", ""))
                                    if q_chat and q_msg:
                                        q_cid = int(q_chat) if str(q_chat).isdigit() else q_chat
                                        await bot.send_message(chat_id=q_cid, text=q_msg)
                        else:
                            failed = self.assistant.store.update_vip_rental(
                                rental.id,
                                status="revoke_failed",
                                last_error=res.detail,
                            )
                            if self.bridge:
                                prof = (
                                    f"\n<a href=\"https://www.roblox.com/users/{rental.roblox_user_id}/profile\">Профиль Roblox</a>"
                                    if rental.roblox_user_id
                                    else ""
                                )
                                await self.bridge.notify_vip_event(
                                    f"⚠️ <b>Не удалось автоматически убрать игрока [VIP_RENTAL#{rental.id}]</b>\n"
                                    f"Причина: {res.detail}\n"
                                    f"Сервер: <b>{server.name}</b> · Игрок: <b>{rental.roblox_username or rental.buyer_name}</b>{prof}",
                                    rental=failed,
                                    show_revoke_retry=True,
                                )
                except Exception as exc:
                    logger.debug("VIP rental monitor tick failed: %s", exc)

                if time.time() - self._last_reconcile_ts >= 120:
                    self._last_reconcile_ts = time.time()
                    await self._reconcile_recent_paid_sales(bot)

                if time.time() - self._last_roblox_sync_ts >= 3600:
                    self._last_roblox_sync_ts = time.time()
                    try:
                        await self.vip.sync_roblox_vip_servers_and_links()
                    except Exception as exc:
                        logger.debug("Hourly Roblox VIP sync failed: %s", exc)

                # Quietly check Roblox cookie health every 30 min (alert max once per 2h)
                cookie = self.vip.get_cookie()
                if cookie and self.bridge and self.bridge.notify_enabled:
                    raw_chk = self.assistant.store.get_setting("roblox_cookie_last_check_ts", "0")
                    last_chk = float(raw_chk) if raw_chk.replace(".", "", 1).isdigit() else 0.0
                    if time.time() - last_chk >= 1800:
                        self.assistant.store.set_setting("roblox_cookie_last_check_ts", str(int(time.time())))
                        try:
                            me = await self.vip.client.get_authenticated_user(cookie)
                            if me is None:
                                raw_al = self.assistant.store.get_setting("roblox_cookie_alert_ts", "0")
                                last_al = float(raw_al) if raw_al.replace(".", "", 1).isdigit() else 0.0
                                if time.time() - last_al >= 7200:
                                    self.assistant.store.set_setting("roblox_cookie_alert_ts", str(int(time.time())))
                                    await self.bridge.notify_vip_event(
                                        "🚨 <b>Cookie Roblox отвязался или аккаунт на проверке!</b>\n"
                                        "Автовыдача VIP сейчас не сможет добавлять игроков в друзья.\n"
                                        "Обновите <code>Cookie Roblox</code> в меню <code>/vip</code>!"
                                    )
                        except Exception:
                            pass

                # Daily friend-list vacuum (every 6h): remove lingering expired contacts safely
                if cookie:
                    raw_vc = self.assistant.store.get_setting("vip_friends_cleanup_ts", "0")
                    last_vc = float(raw_vc) if raw_vc.replace(".", "", 1).isdigit() else 0.0
                    if time.time() - last_vc >= 21600:
                        self.assistant.store.set_setting("vip_friends_cleanup_ts", str(int(time.time())))
                        try:
                            clean_stats = await self.vip.cleanup_stale_friends()
                            if clean_stats["removed"] > 0:
                                logger.info(
                                    "🧹 Авто-пылесос друзей Roblox: удалено %d зависших (всего было %d)",
                                    clean_stats["removed"],
                                    clean_stats["checked"],
                                )
                        except Exception as exc:
                            logger.debug("Friends cleanup tick failed: %s", exc)

        monitor_task = asyncio.create_task(_smart_monitor_loop())

        router = Router(name="ai_assistant_router")
        router.on_new_message(
            MessageTypeFilter.NON_SYSTEM,
            handler_id="ai_on_new_message",
        )(self.on_new_message)
        router.on_new_purchase(handler_id="ai_on_new_purchase")(self.on_new_purchase)
        router.on_new_sale(handler_id="ai_on_new_sale")(self.on_new_sale)
        router.on_sale_closed(handler_id="ai_on_sale_closed")(self.on_sale_closed)
        router.on_new_review(handler_id="ai_on_new_review")(self.on_new_review)

        dp = Dispatcher()
        dp.connect_router(router)

        runner_cfg = RunnerConfig(
            interval=self.settings.runner_interval,
            discover_purchases=True,
        )
        try:
            await bot.listen_events(dp, config=runner_cfg)
        finally:
            startup_sync_task.cancel()
            monitor_task.cancel()
            for batch in list(self._batches.values()):
                if batch.timer_task and not batch.timer_task.done():
                    batch.timer_task.cancel()
            try:
                await bot.session.close()
            except Exception:
                pass
