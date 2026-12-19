"""Bridge connecting FunPayBotRunner and TelegramAssistantBot for live control."""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from aiogram.enums import ParseMode
from aiogram.types import BufferedInputFile, InlineKeyboardButton, InlineKeyboardMarkup
from funpaybotengine.types.enums import OrderStatus

from src.config import Settings
from src.memory_store import MemoryStore, VipRentalRecord, VipServerRecord
from src.roblox_vip import RobloxVipService, format_duration_human, format_expiry_msk
from src.shop_sync import (
    LOTS_CATALOG_SETTING_KEY,
    LOTS_COUNT_SETTING_KEY,
    LOTS_LAST_WATCH_SETTING_KEY,
    OfferStockInfo,
    append_offer_secrets,
    find_low_stock_offers,
    format_raise_schedule_lines,
    get_offer_stock_info,
    load_lots_index,
    raise_profile_categories,
    sync_and_watch_lots,
    toggle_offer_active,
    toggle_offer_auto_delivery,
)
from src.text_sanitizer import sanitize_for_funpay

if TYPE_CHECKING:
    from aiogram import Bot as TgBot
    from funpaybotengine import Bot as FpBot

logger = logging.getLogger(__name__)

# Freeze AI indefinitely (30 days) once owner intervenes in a chat, until resumed via button
HUMAN_TAKEOVER_SECONDS = 30 * 24 * 3600
_TAKEOVER_SETTING_KEY = "fp_chat_takeovers"

QUICK_TEMPLATES: dict[str, tuple[str, str]] = {
    "issued": (
        "✅ Товар выдан",
        "Здравствуйте! Товар/услуга по вашему заказу готовы и выданы. Проверьте, пожалуйста — если всё отлично, подтвердите заказ на FunPay!",
    ),
    "working": (
        "👋 Скоро сделаю",
        "Привет! Заказ/сообщение вижу, уже в процессе — скоро всё отправлю, спасибо за ожидание!",
    ),
    "guide": (
        "🔧 Как запустить",
        "Подсказка по запуску: распакуйте файлы, прочитайте инструкцию в комплекте и напишите сюда, если возникнет ошибка или понадобится помощь!",
    ),
}


def _load_takeovers(store: MemoryStore) -> dict[str, float]:
    raw = store.get_setting(_TAKEOVER_SETTING_KEY, "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        now = time.time()
        return {
            str(k): float(v)
            for k, v in data.items()
            if isinstance(v, (int, float)) and float(v) > now
        }
    except Exception:
        return {}


def get_chat_takeover_remaining(
    store: MemoryStore,
    chat_id: str,
    *,
    now: float | None = None,
) -> float:
    """Return remaining mute seconds for `chat_id` while the owner handles it manually."""
    ts = time.time() if now is None else now
    raw = store.get_setting(_TAKEOVER_SETTING_KEY, "")
    if not raw:
        return 0.0
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return 0.0
        until = float(data.get(str(chat_id), 0.0) or 0.0)
        return max(0.0, until - ts)
    except Exception:
        return 0.0


def set_chat_human_takeover(
    store: MemoryStore,
    chat_id: str,
    *,
    seconds: float = HUMAN_TAKEOVER_SECONDS,
    now: float | None = None,
) -> float:
    """Silence AI auto-replies in `chat_id` for `seconds` while the owner replies manually."""
    ts = time.time() if now is None else now
    takeovers = {
        k: v
        for k, v in _load_takeovers(store).items()
        if v > ts
    }
    if seconds > 0:
        until = ts + seconds
        takeovers[str(chat_id)] = until
    else:
        takeovers.pop(str(chat_id), None)
        until = 0.0
    store.set_setting(_TAKEOVER_SETTING_KEY, json.dumps(takeovers, ensure_ascii=False))
    return until


def clear_chat_human_takeover(store: MemoryStore, chat_id: str) -> None:
    """Resume AI auto-replies in `chat_id` immediately."""
    takeovers = _load_takeovers(store)
    if str(chat_id) in takeovers:
        takeovers.pop(str(chat_id), None)
        store.set_setting(_TAKEOVER_SETTING_KEY, json.dumps(takeovers, ensure_ascii=False))


class FunPayTelegramBridge:
    """Shared coordinator for Telegram notifications, remote replies, and pause state."""

    def __init__(self, settings: Settings, store: MemoryStore) -> None:
        self.settings = settings
        self.store = store
        self._fp_bot: FpBot | None = None
        self._tg_bot: TgBot | None = None
        self._cancel_batch_cb: Callable[[str], None] | None = None
        self.vip = RobloxVipService(settings, store)

    def register_batch_canceller(self, cb: Callable[[str], None]) -> None:
        self._cancel_batch_cb = cb

    def cancel_pending_reply(self, chat_id: str) -> None:
        if self._cancel_batch_cb is not None:
            self._cancel_batch_cb(str(chat_id))

    def set_chat_takeover(self, chat_id: str, active: bool, seconds: float = HUMAN_TAKEOVER_SECONDS) -> float:
        if active:
            self.cancel_pending_reply(chat_id)
            return set_chat_human_takeover(self.store, chat_id, seconds=seconds)
        clear_chat_human_takeover(self.store, chat_id)
        return 0.0

    def get_chat_takeover_remaining(self, chat_id: str) -> float:
        return get_chat_takeover_remaining(self.store, chat_id)

    def attach_funpay_bot(self, fp_bot: FpBot) -> None:
        self._fp_bot = fp_bot

    def attach_telegram_bot(self, tg_bot: TgBot) -> None:
        self._tg_bot = tg_bot

    @property
    def fp_ready(self) -> bool:
        return self._fp_bot is not None

    @property
    def admin_id(self) -> int | None:
        if self.settings.telegram_admin_id is not None:
            return self.settings.telegram_admin_id
        raw = self.store.get_setting("tg_admin_id", "")
        return int(raw) if raw.isdigit() else None

    def is_admin(self, user_id: int) -> bool:
        adm = self.admin_id
        return adm is not None and adm == user_id

    def bind_admin(self, user_id: int, secret: str) -> bool:
        """Bind Telegram user as admin using trailing >=4 chars of FUNPAY_GOLDEN_KEY."""
        if self.settings.telegram_admin_id is not None:
            return user_id == self.settings.telegram_admin_id
        token = self.settings.funpay_golden_key.strip()
        cleaned = secret.strip()
        if len(cleaned) >= 4 and token and token.endswith(cleaned):
            self.store.set_setting("tg_admin_id", str(user_id))
            return True
        return False

    @property
    def paused(self) -> bool:
        return self.store.get_setting("fp_paused", "0") == "1"

    def set_paused(self, paused: bool) -> None:
        self.store.set_setting("fp_paused", "1" if paused else "0")

    @property
    def notify_enabled(self) -> bool:
        return self.store.get_setting("fp_notify", "1") == "1"

    def set_notify_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_notify", "1" if enabled else "0")

    @property
    def auto_raise_enabled(self) -> bool:
        return self.store.get_setting("fp_auto_raise", "0") == "1"

    def set_auto_raise_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_auto_raise", "1" if enabled else "0")

    @property
    def lots_watch_enabled(self) -> bool:
        return self.store.get_setting("fp_lots_watch", "1") == "1"

    def set_lots_watch_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_lots_watch", "1" if enabled else "0")

    @property
    def auto_greet_enabled(self) -> bool:
        return self.store.get_setting("fp_auto_greet", "1") == "1"

    def set_auto_greet_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_auto_greet", "1" if enabled else "0")

    @property
    def auto_thank_enabled(self) -> bool:
        return self.store.get_setting("fp_auto_thank", "1") == "1"

    def set_auto_thank_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_auto_thank", "1" if enabled else "0")

    @property
    def auto_review_reply_enabled(self) -> bool:
        return self.store.get_setting("fp_auto_review_reply", "1") == "1"

    def set_auto_review_reply_enabled(self, enabled: bool) -> None:
        self.store.set_setting("fp_auto_review_reply", "1" if enabled else "0")

    async def notify_buyer_message(
        self,
        *,
        chat_id: str,
        buyer_name: str,
        user_text: str,
        ai_reply: str | None,
        images: list[tuple[bytes, str]] | None = None,
        lot_context: str | None = None,
        needs_human: bool = False,
        takeover_remaining_sec: float = 0.0,
    ) -> None:
        if not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return

        lines = [
            f"<b>💬 FunPay</b> · <b>{html.escape(buyer_name)}</b> <code>[FP#{html.escape(chat_id)}]</code>",
        ]
        if takeover_remaining_sec > 0:
            lines.append("🤫 <b>ИИ остановлен в этом чате</b> (вы перехватили диалог)")
        elif needs_human:
            lines.append("🚨 <b>НУЖЕН ПРОДАВЕЦ</b> — клиент просит скидку, возврат или админа!")
        if lot_context:
            lines.append(f"📦 <i>{html.escape(lot_context[:400])}</i>")
        if user_text:
            lines.append(f"👤: {html.escape(user_text[:1000])}")
        if ai_reply:
            lines.append(f"🤖: {html.escape(ai_reply[:1500])}")
        elif takeover_remaining_sec <= 0 and self.paused:
            lines.append("⏸ <i>Автоответ на паузе — сделайте Reply, чтобы ответить вручную.</i>")
        lines.append("<i>↳ Сделайте Reply, чтобы написать клиенту (ИИ сразу замолчит в этом чате).</i>")

        if takeover_remaining_sec > 0:
            action_kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="🤖 Вернуть ИИ в этот чат", callback_data=f"chat_ai_on:{chat_id}")],
                    [InlineKeyboardButton(text="⚡ Быстрые шаблоны", callback_data=f"tpl_menu:{chat_id}")],
                ]
            )
        else:
            action_kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(text="🤫 Остановить ИИ тут", callback_data=f"chat_ai_off:{chat_id}"),
                        InlineKeyboardButton(text="⚡ Шаблоны", callback_data=f"tpl_menu:{chat_id}"),
                    ]
                ]
            )

        caption = "\n".join(lines)
        try:
            if images:
                img_bytes, ext = images[0]
                photo = BufferedInputFile(img_bytes, filename=f"screenshot.{ext}")
                if len(caption) <= 1000:
                    await self._tg_bot.send_photo(
                        chat_id=self.admin_id,
                        photo=photo,
                        caption=caption,
                        reply_markup=action_kb,
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    await self._tg_bot.send_photo(chat_id=self.admin_id, photo=photo)
                    await self._tg_bot.send_message(
                        chat_id=self.admin_id,
                        text=caption[:4000],
                        reply_markup=action_kb,
                        parse_mode=ParseMode.HTML,
                    )
            else:
                await self._tg_bot.send_message(
                    chat_id=self.admin_id,
                    text=caption[:4000],
                    reply_markup=action_kb,
                    parse_mode=ParseMode.HTML,
                )
        except Exception as exc:
            logger.warning("Failed to send TG notification: %s", exc)

    async def notify_new_sale(
        self,
        *,
        order_id: str,
        buyer_name: str,
        title: str,
        total_text: str,
        chat_id: str | None = None,
    ) -> None:
        if not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return
        tag = f" <code>[FP#{html.escape(chat_id)}]</code>" if chat_id else ""
        text = (
            f"💰 <b>Новый заказ на FunPay!</b>{tag}\n"
            f"Заказ: <code>#{html.escape(order_id)}</code>\n"
            f"Покупатель: <b>{html.escape(buyer_name)}</b>\n"
            f"Лот: {html.escape(title)}\n"
            f"Сумма: <b>{html.escape(total_text)}</b>"
        )
        kb = None
        if chat_id:
            kb = InlineKeyboardMarkup(
                inline_keyboard=[[
                    InlineKeyboardButton(text="⚡ Выдать по шаблону", callback_data=f"tpl_menu:{chat_id}"),
                    InlineKeyboardButton(text="🤫 Стоп ИИ тут", callback_data=f"chat_ai_off:{chat_id}"),
                ]]
            )
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text=text,
                reply_markup=kb,
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            logger.warning("Failed to send TG sale notification: %s", exc)

    async def notify_new_review(
        self,
        *,
        order_id: str,
        buyer_name: str,
        rating: int | None,
        review_text: str,
        ai_reply: str | None = None,
    ) -> None:
        if not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return
        stars = f"{'⭐' * max(1, min(5, rating))} ({rating}/5)" if rating else "без оценки"
        warn = "🚨 <b>Низкая оценка — проверьте заказ вручную!</b>\n" if (rating is not None and rating <= 3) else ""
        lines = [
            f"🌟 <b>Новый отзыв на FunPay!</b> {stars}",
            f"{warn}Заказ: <code>#{html.escape(order_id)}</code> · От: <b>{html.escape(buyer_name)}</b>",
            f"<blockquote>{html.escape(review_text or '(пустой отзыв)')}</blockquote>",
        ]
        if ai_reply:
            lines.append(f"🤖 <b>Ответ под отзывом:</b> {html.escape(ai_reply)}")
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text="\n".join(lines)[:4000],
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            logger.warning("Failed to send TG review notification: %s", exc)

    async def send_manual_reply(self, chat_id: str, text: str) -> str:
        """Send a human reply from Telegram directly into the FunPay chat and mute AI there."""
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        cleaned = sanitize_for_funpay(text)
        if not cleaned:
            raise ValueError("Пустой текст сообщения.")
        target_chat: int | str = int(chat_id) if chat_id.isdigit() else chat_id
        sent = await self._fp_bot.send_message(chat_id=target_chat, text=cleaned)
        # Immediately put this chat on human takeover so the AI stays silent while owner talks
        self.set_chat_takeover(str(chat_id), True)
        # Persist owner's reply in short-term chat history if buyer is known
        for b in self.store.list_recent_buyers(50):
            if b.get("last_chat_id") == str(chat_id):
                self.store.add_message(
                    buyer_key=b["buyer_key"],
                    chat_id=str(chat_id),
                    role="assistant",
                    text=cleaned,
                    sender_name="Продавец",
                    funpay_msg_id=getattr(sent, "id", None),
                )
                break
        return cleaned

    async def sync_lots(self) -> tuple[int, list[str]]:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        catalog_path = self.settings.shop_knowledge_path.parent / "lots_catalog.md"
        return await sync_and_watch_lots(self._fp_bot, catalog_path, self.store)

    async def raise_lots(self, *, due_only: bool = False) -> tuple[list[str], list[str]]:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        return await raise_profile_categories(self._fp_bot, self.store, due_only=due_only)

    def get_lots_index(self) -> list[dict]:
        return load_lots_index(self.store)

    def find_offer_by_title(self, title: str, sub_id: int | None = None) -> dict | None:
        clean = " ".join((title or "").lower().split())
        if not clean:
            return None
        lots = self.get_lots_index()
        for item in lots:
            if sub_id is not None and int(item.get("sub_id", 0)) != int(sub_id):
                continue
            cand = " ".join(str(item.get("title") or "").lower().split())
            if cand and (cand == clean or cand in clean or clean in cand):
                return item
        if sub_id is not None:
            for item in lots:
                cand = " ".join(str(item.get("title") or "").lower().split())
                if cand and (cand == clean or cand in clean or clean in cand):
                    return item
        return None

    def _load_post_messages(self) -> dict[str, str]:
        raw = self.store.get_setting("fp_lot_post_messages", "")
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if str(v).strip()}
        except Exception:
            pass
        return {}

    def get_lot_post_message(self, offer_id: int) -> str:
        return self._load_post_messages().get(str(offer_id), "")

    def set_lot_post_message(self, offer_id: int, text: str) -> None:
        msgs = self._load_post_messages()
        cleaned = (text or "").strip()
        if cleaned:
            msgs[str(offer_id)] = cleaned
        else:
            msgs.pop(str(offer_id), None)
        self.store.set_setting("fp_lot_post_messages", json.dumps(msgs, ensure_ascii=False))

    def _load_infinite_stock_ids(self) -> set[str]:
        raw = self.store.get_setting("fp_infinite_stock_offers", "[]")
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return {str(x) for x in data}
        except Exception:
            pass
        return set()

    def is_infinite_stock(self, offer_id: int) -> bool:
        return str(offer_id) in self._load_infinite_stock_ids()

    def set_infinite_stock(self, offer_id: int, enabled: bool) -> bool:
        ids = self._load_infinite_stock_ids()
        if enabled:
            ids.add(str(offer_id))
        else:
            ids.discard(str(offer_id))
        self.store.set_setting("fp_infinite_stock_offers", json.dumps(sorted(ids)))
        return enabled

    async def auto_refill_offer_if_needed(self, sub_id: int, offer_id: int, target_count: int = 250) -> OfferStockInfo | None:
        if self._fp_bot is None or not self.is_infinite_stock(offer_id):
            return None
        info = await get_offer_stock_info(self._fp_bot, sub_id, offer_id)
        if not info.auto_delivery or not info.secret_lines:
            return info
        missing = target_count - len(info.secret_lines)
        min_batch = 30 if target_count >= 150 else 1
        if missing < min_batch:
            return info
        base_line = info.secret_lines[0]
        for batch in (missing, min(missing, 50), min(missing, 10)):
            if batch <= 0:
                continue
            try:
                return await append_offer_secrets(self._fp_bot, sub_id, offer_id, [base_line] * batch, store=self.store)
            except Exception as exc:
                if "много товаров" in str(exc).lower():
                    continue
                raise
        return info

    async def get_offer_stock(self, sub_id: int, offer_id: int) -> OfferStockInfo:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        return await get_offer_stock_info(self._fp_bot, sub_id, offer_id)

    async def add_offer_stock(self, sub_id: int, offer_id: int, raw_text: str) -> tuple[int, OfferStockInfo]:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        new_lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
        if not new_lines:
            raise ValueError("Отправьте хотя бы одну непустую строку товара.")
        info = await append_offer_secrets(self._fp_bot, sub_id, offer_id, new_lines, store=self.store)
        return len(new_lines), info

    async def toggle_offer_autodelivery(self, sub_id: int, offer_id: int) -> OfferStockInfo:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        return await toggle_offer_auto_delivery(self._fp_bot, sub_id, offer_id, store=self.store)

    async def toggle_offer_active(self, sub_id: int, offer_id: int) -> OfferStockInfo:
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        return await toggle_offer_active(self._fp_bot, sub_id, offer_id)

    async def notify_low_stock(self, low_items: list[OfferStockInfo]) -> None:
        if not low_items or not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return
        now = time.time()
        fresh: list[OfferStockInfo] = []
        for item in low_items:
            key = f"low_stock_notified_{item.offer_id}"
            last_ts_raw = self.store.get_setting(key, "0")
            last_ts = float(last_ts_raw) if last_ts_raw.replace(".", "", 1).isdigit() else 0.0
            if now - last_ts >= 6 * 3600:
                fresh.append(item)
                self.store.set_setting(key, str(int(now)))
        if not fresh:
            return

        for item in fresh[:4]:
            rem = len(item.secret_lines)
            badge = "🚨 <b>ТОВАР ЗАКОНЧИЛСЯ (0 шт.)!</b>" if rem == 0 else f"⚠️ <b>Мало товара на складе: {rem} шт.</b>"
            text = (
                f"{badge}\n"
                f"Лот: <b>{html.escape(item.title)}</b>\n"
                f"Цена: {html.escape(item.price)} · Нажмите ниже, чтобы сразу докинуть строки в автовыдачу:"
            )
            kb = InlineKeyboardMarkup(
                inline_keyboard=[[
                    InlineKeyboardButton(
                        text="📦 Открыть склад и пополнить",
                        callback_data=f"stock_lot:{item.sub_id}:{item.offer_id}",
                    )
                ]]
            )
            try:
                await self._tg_bot.send_message(
                    chat_id=self.admin_id,
                    text=text,
                    reply_markup=kb,
                    parse_mode=ParseMode.HTML,
                )
            except Exception as exc:
                logger.debug("Failed to send low stock alert: %s", exc)

    async def check_and_notify_low_stock(self, threshold: int = 2) -> list[OfferStockInfo]:
        if self._fp_bot is None:
            return []
        low = await find_low_stock_offers(self._fp_bot, self.store, threshold=threshold)
        await self.notify_low_stock(low)
        return low

    async def notify_lot_changes(self, changes: list[str], total_count: int) -> None:
        if not changes or not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return
        preview = "\n".join(html.escape(c) for c in changes[:10])
        if len(changes) > 10:
            preview += f"\n… и ещё {len(changes) - 10} изм."
        text = (
            f"👀 <b>Слежка за лотами FunPay</b>\n"
            f"Обнаружены изменения в профиле (активных лотов: <b>{total_count}</b>), ИИ уже переучил каталог:\n\n"
            f"<blockquote>{preview}</blockquote>"
        )
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text=text[:4000],
                parse_mode=ParseMode.HTML,
                disable_notification=True,
            )
        except Exception as exc:
            logger.debug("Failed to notify lot changes: %s", exc)

    async def notify_lots_raised(self, raised_names: list[str]) -> None:
        if not raised_names or not self._tg_bot or not self.admin_id or not self.notify_enabled:
            return
        text = f"🚀 <b>Лоты подняты по таймингу:</b> {', '.join(html.escape(n) for n in raised_names)}"
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text=text,
                parse_mode=ParseMode.HTML,
                disable_notification=True,
            )
        except Exception as exc:
            logger.debug("Failed to notify lot raise: %s", exc)

    def format_learned_lots(self) -> str:
        catalog_path = self.settings.shop_knowledge_path.parent / "lots_catalog.md"
        text = self.store.get_setting(LOTS_CATALOG_SETTING_KEY, "").strip()
        if not text and catalog_path.exists():
            try:
                text = catalog_path.read_text(encoding="utf-8").strip()
            except Exception:
                text = ""

        count = self.store.get_setting(LOTS_COUNT_SETTING_KEY, "0") or "0"
        raise_status = "🟢 В тайминг (активно)" if self.auto_raise_enabled else "⏹ Выключено"
        watch_status = "👀 Каждые 15 мин" if self.lots_watch_enabled else "⏹ Выключено"
        last_watch_raw = self.store.get_setting(LOTS_LAST_WATCH_SETTING_KEY, "")
        if last_watch_raw.isdigit():
            mins_ago = max(0, int((time.time() - int(last_watch_raw)) // 60))
            last_watch_str = f"{mins_ago} мин назад"
        else:
            last_watch_str = "ещё не проверялось"

        schedule_lines = format_raise_schedule_lines(self.store)
        parts = [
            f"📦 <b>Лоты, тайминг поднятия и слежка</b> ({count} шт.)\n",
            "<blockquote>"
            f"🚀 <b>Авто-поднятие:</b> {raise_status}\n"
            f"👀 <b>Слежка за лотами:</b> {watch_status} ({last_watch_str})"
            "</blockquote>\n",
            "<b>Таймер категорий FunPay:</b>",
            *schedule_lines,
        ]

        if text:
            bullet_lines = [
                line.strip()
                for line in text.splitlines()
                if line.strip().startswith(("## ", "- [#", "• "))
            ]
            preview = "\n".join(bullet_lines[:22])
            if len(bullet_lines) > 22:
                preview += f"\n… и ещё {len(bullet_lines) - 22} строк(и)"
            parts.append("\n<b>Каталог в памяти ИИ:</b>")
            parts.append(f"<blockquote>{html.escape(preview[:2200])}</blockquote>")
        else:
            parts.append("\n<i>Каталог пока пустой — нажмите «🔄 Изучить сейчас».</i>")

        return "\n".join(parts)[:4000]

    def format_daily_report(self, hours: int = 24) -> str:
        stats = self.store.get_period_stats(hours=hours)
        if stats.sales_totals:
            money_str = ", ".join(f"{val:.2f} {cur}" for cur, val in stats.sales_totals.items())
        else:
            money_str = "0 ₽"
        db_kind = "PostgreSQL (вечная)" if self.store.is_postgres else "SQLite (локальная)"
        return (
            f"📊 <b>Сводка FunPay за {stats.hours}ч</b>\n"
            f"━━━━━━━━━━━━━━\n"
            f"👥 Покупателей писало: <b>{stats.active_buyers}</b>\n"
            f"📩 Входящих сообщений: <b>{stats.buyer_messages}</b>\n"
            f"🤖 Ответов отправлено: <b>{stats.ai_replies}</b>\n"
            f"🧠 Новых фактов в памяти: <b>{stats.new_memories}</b>\n"
            f"💰 Новых заказов: <b>{stats.sales_count}</b> ({html.escape(money_str)})\n"
            f"🗄 База памяти: <i>{db_kind}</i>"
        )

    async def send_daily_report(self, hours: int = 24) -> bool:
        if not self._tg_bot or not self.admin_id:
            return False
        text = self.format_daily_report(hours=hours)
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text=text,
                parse_mode=ParseMode.HTML,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to send daily report: %s", exc)
            return False

    async def daily_report_loop(self) -> None:
        """Send an automatic daily summary at `daily_report_hour` MSK (UTC+3)."""
        target_hour = self.settings.daily_report_hour
        if target_hour < 0 or target_hour > 23:
            return
        msk = dt.timezone(dt.timedelta(hours=3))
        while True:
            await asyncio.sleep(60)
            if not self._tg_bot or not self.admin_id:
                continue
            now_msk = dt.datetime.now(msk)
            today_str = now_msk.date().isoformat()
            if now_msk.hour == target_hour and self.store.get_setting("last_daily_report_date", "") != today_str:
                if await self.send_daily_report(hours=24):
                    self.store.set_setting("last_daily_report_date", today_str)

    # ------------------------------------------------------------------
    # Roblox VIP helpers & Telegram notifications
    # ------------------------------------------------------------------

    async def send_funpay_bot_message(self, chat_id: int | str, text: str) -> bool:
        """Send an automated VIP system message to a FunPay chat without human-takeover lock."""
        clean = sanitize_for_funpay(text)
        if not clean:
            return False
        if self.settings.dry_run:
            logger.info("[DRY_RUN] VIP message to FP chat %s:\n%s", chat_id, clean)
            return True
        if self._fp_bot is None:
            return False
        cid: int | str = int(chat_id) if str(chat_id).isdigit() else str(chat_id)
        try:
            await self._fp_bot.send_message(chat_id=cid, text=clean)
            return True
        except Exception as exc:
            logger.warning("Failed to send VIP message to FP chat %s: %s", chat_id, exc)
            return False

    async def notify_vip_event(
        self,
        html_text: str,
        *,
        rental: VipRentalRecord | None = None,
        show_manual_confirm: bool = False,
        show_revoke_retry: bool = False,
    ) -> None:
        if not self._tg_bot or not self.admin_id:
            return
        rows: list[list[InlineKeyboardButton]] = []
        if rental is not None:
            if show_manual_confirm:
                rows.append([
                    InlineKeyboardButton(
                        text="✅ Подтвердить выдачу (старт таймера)",
                        callback_data=f"vip:confirm:{rental.id}",
                    )
                ])
            if show_revoke_retry:
                rows.append([
                    InlineKeyboardButton(text="🔄 Повторить кик", callback_data=f"vip:revoke:{rental.id}"),
                    InlineKeyboardButton(text="✅ Кикнул вручную", callback_data=f"vip:mark_exp:{rental.id}"),
                ])
            if rental.status in {"active", "pending_manual"} and not show_manual_confirm:
                rows.append([
                    InlineKeyboardButton(text="⏱ +1 ч", callback_data=f"vip:ext:{rental.id}:1"),
                    InlineKeyboardButton(text="⛔ Кикнуть сейчас", callback_data=f"vip:revoke:{rental.id}"),
                ])
        rows.append([InlineKeyboardButton(text="🎮 Панель VIP-серверов", callback_data="vip:home")])
        try:
            await self._tg_bot.send_message(
                chat_id=self.admin_id,
                text=html_text[:4000],
                reply_markup=InlineKeyboardMarkup(inline_keyboard=rows),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
        except Exception as exc:
            logger.debug("Failed to notify TG about VIP event: %s", exc)

    async def confirm_vip_rental(self, rental_id: int) -> tuple[VipRentalRecord | None, bool]:
        rental, _, buyer_msg = await self.vip.confirm_manual_grant(rental_id)
        if rental is None:
            return None, False
        sent = False
        if rental.buyer_chat_id and buyer_msg:
            sent = await self.send_funpay_bot_message(rental.buyer_chat_id, buyer_msg)
        return rental, sent

    async def extend_vip_rental_admin(self, rental_id: int, extra_hours: float) -> VipRentalRecord | None:
        rental = self.store.get_vip_rental_by_id(rental_id)
        if rental is None:
            return None
        was_revoked = rental.status in {"expired", "revoke_failed", "revoked"}
        updated = self.store.extend_vip_rental(rental_id, extra_hours, mark_review_bonus=False)
        if updated is None:
            return None
        server = self.store.get_vip_server(updated.server_id)
        if was_revoked and server is not None and updated.access_mode in {"friend", "whitelist"}:
            await self.vip.grant_rental_access(updated, server)
        if updated.buyer_chat_id:
            await self.send_funpay_bot_message(
                updated.buyer_chat_id,
                f"⏱ Ваша VIP-аренда продлена ещё на +{format_duration_human(extra_hours)} (до {format_expiry_msk(updated.expires_at)}).",
            )
        return updated

    async def dispatch_next_queued(self, server: VipServerRecord) -> None:
        """Promote and deliver the next queued VIP rental for `server` when a slot frees up."""
        next_q = await self.vip.activate_next_queued_rental(server, bot=self._fp_bot)
        if next_q is None:
            return
        q_rental = next_q.get("rental")
        q_chat = getattr(q_rental, "buyer_chat_id", None)
        q_msg = sanitize_for_funpay(next_q.get("buyer_message", ""))
        if q_chat and q_msg:
            await self.send_funpay_bot_message(q_chat, q_msg)
        if next_q.get("admin_notice"):
            await self.notify_vip_event(
                next_q["admin_notice"],
                rental=q_rental,
                show_manual_confirm=bool(next_q.get("needs_manual")),
            )

    async def revoke_vip_rental_admin(self, rental_id: int) -> tuple[VipRentalRecord | None, bool, str]:
        rental = self.store.get_vip_rental_by_id(rental_id)
        if rental is None:
            return None, False, "Аренда не найдена"
        server = self.store.get_vip_server(rental.server_id)
        if server is None:
            updated = self.store.update_vip_rental(rental.id, status="revoked", last_error="")
            return updated, True, "Закрыто (сервер удалён)"
        res = await self.vip.revoke_rental_access(rental, server)
        if res.ok:
            updated = self.store.update_vip_rental(rental.id, status="revoked", last_error="")
            if rental.buyer_chat_id:
                await self.send_funpay_bot_message(
                    rental.buyer_chat_id,
                    self.vip.build_expiry_buyer_message(rental, server),
                )
            await self.dispatch_next_queued(server)
            return updated, True, res.detail
        updated = self.store.update_vip_rental(rental.id, status="revoke_failed", last_error=res.detail)
        return updated, False, res.detail

    async def force_close_vip_rental(self, rental_id: int) -> tuple[VipRentalRecord | None, bool, str]:
        """Try Roblox kick/regen, then force-close the rental and advance queue even if Roblox errors."""
        rental = self.store.get_vip_rental_by_id(rental_id)
        if rental is None:
            return None, False, "Аренда не найдена"
        server = self.store.get_vip_server(rental.server_id)
        kick_ok = True
        detail = "Слот освобождён принудительно"
        if server is not None:
            try:
                res = await self.vip.revoke_rental_access(rental, server)
                kick_ok = res.ok
                detail = res.detail or detail
            except Exception as exc:
                kick_ok = False
                detail = str(exc)[:140]
        updated = self.store.update_vip_rental(
            rental.id,
            status="revoked",
            last_error="" if kick_ok else f"Принудительно закрыто ({detail[:100]})",
        )
        for m in self.store.list_vip_rental_members(rental.id):
            self.store.update_vip_rental_member_status(m.id, "revoked")
        if server is not None:
            await self.dispatch_next_queued(server)
        return updated, kick_ok, detail

    async def clear_stuck_vip_rentals(self) -> tuple[int, int]:
        """Force-close all stuck `revoke_failed` and `pending_manual` rentals and advance queues."""
        stuck = self.store.list_vip_rentals(statuses=("revoke_failed", "pending_manual"), limit=100)
        closed = 0
        kicked = 0
        for r in stuck:
            upd, ok, _ = await self.force_close_vip_rental(r.id)
            if upd is not None:
                closed += 1
                if ok:
                    kicked += 1
        return closed, kicked

    async def broadcast_confirm_reminders(self) -> dict[str, Any]:
        """Remind buyers whose VIP rental already expired/finished to confirm their unconfirmed PAID FunPay orders."""
        if self._fp_bot is None:
            raise RuntimeError("FunPay-бот сейчас не подключён.")
        sales = await self._fp_bot.get_sales()
        orders = getattr(sales, "orders", None) or []
        now = time.time()
        servers = {s.id: s for s in self.store.list_vip_servers()}

        sent_items: list[str] = []
        failed_items: list[str] = []
        skipped_busy = 0
        skipped_reminded = 0

        for o in orders:
            st = getattr(o, "status", None)
            if st != OrderStatus.PAID and "PAID" not in str(st):
                continue
            oid = str(getattr(o, "id", "") or "").strip()
            if not oid:
                continue
            buyer_name = str(getattr(getattr(o, "counterparty", None), "username", "") or "Покупатель")
            title = str(getattr(o, "title", "") or "")

            last_rem_raw = self.store.get_setting(f"confirm_reminded_order_{oid}", "").strip()
            last_rem = float(last_rem_raw) if last_rem_raw.replace(".", "", 1).isdigit() else 0.0
            if last_rem and (now - last_rem) < 12 * 3600:
                skipped_reminded += 1
                continue

            rental = self.store.get_vip_rental_by_order(oid)
            if rental is None:
                merged_id = self.store.get_setting(f"vip_merged_order_{oid}", "").strip()
                if merged_id.isdigit():
                    rental = self.store.get_vip_rental_by_id(int(merged_id))

            chat_id = ""
            srv_name = "VIP"
            bonus_ok = False
            eligible = False

            if rental is not None:
                srv = servers.get(rental.server_id)
                srv_name = srv.name if srv else "VIP"
                chat_id = str(rental.buyer_chat_id or "")
                if rental.status in {"queued", "waiting_nick", "pending_manual"}:
                    skipped_busy += 1
                    continue
                if rental.status == "active" and (rental.expires_at is None or rental.expires_at > now):
                    skipped_busy += 1
                    continue
                eligible = True
                bonus_ok = not rental.review_bonus_granted and self.vip.get_review_bonus_hours() > 0
            elif "vip" in title.lower() or "вип" in title.lower() or "приват" in title.lower():
                # Fallback for pre-DB historical orders: only remind if FunPay chat literally shows expiry notice!
                if callable(getattr(self._fp_bot, "get_order_page", None)) and callable(getattr(self._fp_bot, "get_chat_history", None)):
                    try:
                        page = await self._fp_bot.get_order_page(oid)
                        cid = getattr(getattr(page, "chat", None), "id", None)
                        if cid:
                            await asyncio.sleep(0.4)
                            hist = await self._fp_bot.get_chat_history(cid)
                            for m in reversed(hist or []):
                                m_txt = str(getattr(m, "text", "") or "")
                                if "Время аренды VIP-сервера" in m_txt and "закончилось" in m_txt:
                                    eligible = True
                                    chat_id = str(cid)
                                    bonus_ok = self.vip.get_review_bonus_hours() > 0
                                    break
                        await asyncio.sleep(0.4)
                    except Exception as exc:
                        logger.debug("Confirm reminder history lookup skipped for %s: %s", oid, exc)

            if not eligible:
                skipped_busy += 1
                continue
            if not chat_id:
                failed_items.append(f"#{oid} ({buyer_name}: нет chat_id)")
                continue

            bonus_h = self.vip.get_review_bonus_hours()
            bonus_line = (
                f"\n🎁 При желании за честный отзыв 5★ бот автоматически добавит ещё +{format_duration_human(bonus_h)}!"
                if bonus_ok and bonus_h > 0
                else ""
            )
            msg = (
                f"👋 Здравствуйте! Время аренды VIP-сервера «{srv_name}» по заказу #{oid} уже завершилось.\n"
                f"✅ Если всё прошло отлично, пожалуйста, подтвердите выполнение заказа на FunPay!{bonus_line}"
            )
            ok = await self.send_funpay_bot_message(chat_id, msg)
            if ok:
                self.store.set_setting(f"confirm_reminded_order_{oid}", str(int(now)))
                sent_items.append(f"#{oid} · {buyer_name} ({srv_name})")
            else:
                failed_items.append(f"#{oid} ({buyer_name})")
            await asyncio.sleep(0.55)

        return {
            "sent": sent_items,
            "failed": failed_items,
            "skipped_busy": skipped_busy,
            "skipped_reminded": skipped_reminded,
        }
