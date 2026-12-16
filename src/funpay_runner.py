"""FunPay event listener with message debouncing, loop protection, and AI auto-replies."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import aiohttp
from funpaybotengine import Bot, Dispatcher, Router
from funpaybotengine.dispatching.events.builtin_events import (
    NewMessageEvent,
    NewPurchaseEvent,
    NewSaleEvent,
)
from funpaybotengine.dispatching.filters.message_filters import MessageTypeFilter
from funpaybotengine.runner.config import RunnerConfig
from funpaybotengine.types import CurrentlyViewingOfferInfo, Message

from src.assistant import FunPayAIAssistant
from src.bridge import (
    HUMAN_TAKEOVER_SECONDS,
    get_chat_takeover_remaining,
    set_chat_human_takeover,
)
from src.config import Settings
from src.image_utils import MAX_IMAGE_BYTES, bytes_to_data_url
from src.shop_sync import (
    LOTS_LAST_WATCH_SETTING_KEY,
    fetch_offer_details_summary,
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
        self._batches: dict[str, _PendingBatch] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._last_sender_by_chat: dict[str, tuple[int | None, str]] = {}
        self._ignored_seller_ids: set[int] = set()
        self._ignored_seller_usernames: set[str] = set()
        self._sales_buyer_ids: set[int] = set()
        self._sales_buyer_usernames: set[str] = set()
        self._last_counterparties_sync: float = 0.0
        self._offer_details_cache: dict[int, tuple[float, list[str]]] = {}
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

    async def _resolve_sender(self, bot: Bot, message: Message) -> tuple[int | None, str]:
        """Resolve sender even when `is_heading` is False (follow-up consecutive messages)."""
        chat_key = str(message.chat_identifier or "")
        if message.sender_id is not None or message.sender_username:
            sender = (message.sender_id, message.sender_username or "")
            self._last_sender_by_chat[chat_key] = sender
            return sender

        cached = self._last_sender_by_chat.get(chat_key)
        if cached is not None:
            return cached

        # Fallback: fetch recent chat history backwards to identify the heading sender
        if message.chat_id is not None:
            try:
                history = await bot.get_chat_history(chat_id=message.chat_id)
                for msg in history:
                    if msg.id <= message.id and (msg.sender_id is not None or msg.sender_username):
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

    async def on_new_sale(self, event: NewSaleEvent, bot: Bot) -> None:
        """Record new sale for daily stats and forward notification to Telegram admin."""
        try:
            preview = await event.get_order_preview()
            order_id = str(getattr(preview, "id", ""))
            cp = getattr(preview, "counterparty", None)
            buyer_name = str(getattr(cp, "username", "") or "Покупатель")
            buyer_id = getattr(cp, "id", None)
            title = str(getattr(preview, "title", "") or "")
            total = getattr(preview, "total", None)
            total_val = getattr(total, "value", None)
            total_char = str(getattr(total, "character", "₽") or "₽")
            total_float = float(total_val) if isinstance(total_val, (int, float)) else None
            total_text = f"{total_val} {total_char}" if total_val is not None else "—"

            if order_id:
                self.assistant.store.record_sale(
                    order_id=order_id,
                    buyer_name=buyer_name,
                    title=title,
                    total_value=total_float,
                    currency=total_char,
                )
                if buyer_id is not None:
                    bkey = f"fp_user:{int(buyer_id)}"
                    self.assistant.store.upsert_buyer(bkey, username=buyer_name, user_id=int(buyer_id))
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
                )
        except Exception as exc:
            logger.debug("Could not process NewSaleEvent: %s", exc)

    async def _flush_batch(self, bot: Bot, chat_key: str) -> None:
        await asyncio.sleep(self.settings.debounce_seconds)

        batch = self._batches.pop(chat_key, None)
        if not batch or not batch.messages:
            return

        async with self._get_lock(chat_key):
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
            lot_context = await self._fetch_lot_context(bot, batch.sender_id)

            logger.info(
                "Incoming message batch from %s (chat=%s, imgs=%d): %s",
                buyer_name,
                chat_key,
                len(image_data_urls),
                (combined_text or "[скриншот]").replace("\n", " | "),
            )

            paused = bool(self.bridge and self.bridge.paused)
            takeover_rem = get_chat_takeover_remaining(self.assistant.store, chat_key)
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
                )
            except Exception as exc:
                logger.exception("Failed to generate AI reply for chat %s: %s", chat_key, exc)
                return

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
                sent = await bot.send_message(chat_id=batch.chat_id, text=final_text)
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

        # Ignore auto-replies from another AI bot to prevent infinite bot-to-bot loops
        clean_head = msg_text.lstrip("\u2061\u200b\u200c\u200d🤖 ")
        if clean_head.startswith("[AI-ассистент]"):
            logger.info("Пропускаем авто-сообщение чужого AI-бота в чате %s", message.chat_identifier)
            return

        if self.assistant.store.has_funpay_message(message.id):
            return

        sender_id, sender_username = await self._resolve_sender(bot, message)
        if await bot.storage.is_message_sent_by_bot(message.id):
            return
        if sender_id is not None and bot.initialized and sender_id == bot.userid:
            await self._handle_owner_manual_message(message, msg_text)
            return

        await self._refresh_counterparties(bot)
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

        catalog_path = self.settings.shop_knowledge_path.parent / "lots_catalog.md"
        try:
            count = await sync_profile_lots(bot, catalog_path, store=self.assistant.store)
            logger.info("Синхронизировано и изучено лотов профиля в %s: %d", catalog_path, count)
        except Exception as exc:
            logger.warning("Не удалось автоматически загрузить лоты профиля: %s", exc)

        await self._refresh_counterparties(bot, force=True)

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
                            if changes and self.bridge:
                                await self.bridge.notify_lot_changes(changes, cnt)
                        except Exception as exc:
                            logger.debug("Lots watch tick failed: %s", exc)

        monitor_task = asyncio.create_task(_smart_monitor_loop())

        router = Router(name="ai_assistant_router")
        router.on_new_message(
            MessageTypeFilter.NON_SYSTEM,
            handler_id="ai_on_new_message",
        )(self.on_new_message)
        router.on_new_purchase(handler_id="ai_on_new_purchase")(self.on_new_purchase)
        router.on_new_sale(handler_id="ai_on_new_sale")(self.on_new_sale)

        dp = Dispatcher()
        dp.connect_router(router)

        runner_cfg = RunnerConfig(
            interval=self.settings.runner_interval,
            discover_purchases=True,
        )
        try:
            await bot.listen_events(dp, config=runner_cfg)
        finally:
            monitor_task.cancel()
            for batch in list(self._batches.values()):
                if batch.timer_task and not batch.timer_task.done():
                    batch.timer_task.cancel()
            try:
                await bot.session.close()
            except Exception:
                pass
