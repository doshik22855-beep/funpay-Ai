"""Telegram bot with multi-mode AI chat and FunPay buyer simulator."""

from __future__ import annotations

import asyncio
import html
import io
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)

from src.assistant import FunPayAIAssistant
from src.bridge import QUICK_TEMPLATES
from src.config import Settings
from src.image_utils import bytes_to_data_url
from src.roblox_vip import format_duration_human, format_remaining_human
from src.shop_sync import load_lots_index

if TYPE_CHECKING:
    from src.bridge import FunPayTelegramBridge

logger = logging.getLogger(__name__)
_FP_CHAT_TAG_RE = re.compile(r"\[FP#([^\]]+)\]")
_STOCK_ADD_TAG_RE = re.compile(r"\[STOCK_ADD#(\d+)#(\d+)\]")
_LOT_POSTMSG_TAG_RE = re.compile(r"\[LOT_POSTMSG#(\d+)#(\d+)\]")
_VIP_COOKIE_TAG_RE = re.compile(r"\[VIP_COOKIE\]")
_VIP_ADD_SERVER_TAG_RE = re.compile(r"\[VIP_ADD_SERVER\]")
_VIP_EDIT_LINK_TAG_RE = re.compile(r"\[VIP_EDIT_LINK#(\d+)\]")
_VIP_TEST_NICK_TAG_RE = re.compile(r"\[VIP_TEST_NICK\]")

MODE_INFO: dict[str, tuple[str, str]] = {
    "gpt": (
        "💬 Свободный GPT",
        "Ты умный, универсальный и понятный ИИ-ассистент. Отвечай точно, по делу и на языке пользователя.",
    ),
    "coder": (
        "💻 Кодер / Dev",
        "Ты опытный Python/JS/DevOps разработчик. Пиши чистый, рабочий код, сразу указывай важные нюансы и не лей воду.",
    ),
    "bro": (
        "😎 Бро / Дружеский",
        "Ты дружелюбный собеседник и «свой бро». Общайся на «ты», живо, с лёгким юмором, но без кринжа и по сути вопроса.",
    ),
    "custom": (
        "✍️ Свой промпт",
        "Ты полезный ИИ-ассистент. Следуй пользовательскому системному промпту.",
    ),
    "funpay": (
        "🛒 FunPay-симулятор",
        "",
    ),
}

MODEL_LABELS: dict[str, str] = {
    "deepseek/deepseek-v4.1-flash-1214-free": "⚡ DeepSeek v4.1 Flash (1214-free)",
    "z-ai/glm-5.3-flash-free": "✨ GLM 5.3 Flash (free)",
    "deepseek/deepseek-v4.1-flash-1017-free": "🧠 DeepSeek v4.1 Flash (1017-free)",
}

DELAY_PRESETS = (10.0, 2.0, 0.0)


@dataclass
class _SimBatch:
    chat_id: int
    user_id: int
    username: str
    messages: list[str] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None


def _mode_label(mode: str) -> str:
    return MODE_INFO.get(mode, (mode, ""))[0]


def _model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def _split_telegram_text(text: str, limit: int = 3900) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while len(rest) > limit:
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = rest.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


class TelegramAssistantBot:
    """Telegram interface mirroring free AI modes and FunPay buyer simulation."""

    def __init__(
        self,
        settings: Settings,
        assistant: FunPayAIAssistant,
        bridge: FunPayTelegramBridge | None = None,
    ) -> None:
        self.settings = settings
        self.assistant = assistant
        self.bridge = bridge
        self._sim_batches: dict[int, _SimBatch] = {}
        self._user_locks: dict[int, asyncio.Lock] = {}

    def _get_lock(self, user_id: int) -> asyncio.Lock:
        lock = self._user_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            self._user_locks[user_id] = lock
        return lock

    def _get_state(self, user_id: int):
        return self.assistant.store.get_tg_state(
            user_id,
            default_model=self.settings.ai_model,
            default_sim_delay=self.settings.telegram_sim_delay_seconds,
        )

    def _build_mode_keyboard(self, current_mode: str, sim_delay: float, show_thinking: bool) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        for key in ("gpt", "coder", "bro", "custom", "funpay"):
            label = _mode_label(key)
            prefix = "✅ " if key == current_mode else ""
            rows.append([InlineKeyboardButton(text=f"{prefix}{label}", callback_data=f"mode:{key}")])

        think_label = "🧠 Мысли + память: ВКЛ" if show_thinking else "🧠 Мысли + память: ВЫКЛ"
        rows.append([
            InlineKeyboardButton(text=f"⏱ Задержка FP: {int(sim_delay)}с", callback_data="toggle:delay"),
            InlineKeyboardButton(text=think_label, callback_data="toggle:thinking"),
        ])
        rows.append([
            InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
        ])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def _build_model_keyboard(self, current_model: str) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        for model_id in self.settings.model_chain:
            prefix = "✅ " if model_id == current_model else ""
            rows.append([
                InlineKeyboardButton(
                    text=f"{prefix}{_model_label(model_id)}",
                    callback_data=f"model:{model_id}",
                )
            ])
        rows.append([
            InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
        ])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def _build_main_reply_keyboard(self) -> ReplyKeyboardMarkup:
        """Compact 2x2 persistent bottom bar for one-tap navigation inside Telegram."""
        return ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton(text="🏠 Меню"), KeyboardButton(text="🛒 Пульт FunPay")],
                [KeyboardButton(text="🎮 VIP Roblox"), KeyboardButton(text="📜 Правила")],
            ],
            resize_keyboard=True,
            is_persistent=True,
            input_field_placeholder="Напишите сообщение или выберите раздел…",
        )

    def _build_home_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="🛒 Магазин FunPay", callback_data="nav:fp"),
                    InlineKeyboardButton(text="🎮 VIP Roblox", callback_data="vip:home"),
                ],
                [
                    InlineKeyboardButton(text="🤖 ИИ и настройки", callback_data="nav:ai"),
                    InlineKeyboardButton(text="📊 Сводка 24ч", callback_data="nav:report"),
                ],
            ]
        )

    def _build_ai_hub_keyboard(self, user_id: int) -> InlineKeyboardMarkup:
        state = self._get_state(user_id)
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text=f"🎭 Режим: {_mode_label(state.mode)}", callback_data="nav:mode"),
                    InlineKeyboardButton(text="🧠 Модель ИИ", callback_data="nav:model"),
                ],
                [
                    InlineKeyboardButton(text="📜 Правила ИИ", callback_data="nav:rules"),
                    InlineKeyboardButton(text="🗂 Память ИИ", callback_data="nav:memory"),
                ],
                [
                    InlineKeyboardButton(text="⚙️ Статус", callback_data="nav:status"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _format_ai_hub_text(self, user_id: int) -> str:
        state = self._get_state(user_id)
        rules_count = sum(
            1 for m in self.assistant.store.list_memories(scope="global")
            if m.fact_key.startswith("owner_rule_")
        )
        think = "ВКЛ" if state.show_thinking else "ВЫКЛ"
        return (
            "🤖 <b>ИИ и настройки</b>\n\n"
            "<blockquote>"
            f"🎭 <b>Режим:</b> {html.escape(_mode_label(state.mode))}\n"
            f"🧠 <b>Модель:</b> {html.escape(_model_label(state.model))}\n"
            f"📜 <b>Правил магазина:</b> {rules_count}\n"
            f"💭 <b>Мысли и память:</b> {think}"
            "</blockquote>\n\n"
            "<i>Выберите, что настроить:</i>"
        )

    def _build_status_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _build_rules_keyboard(self) -> InlineKeyboardMarkup:
        rules = [
            m for m in self.assistant.store.list_memories(scope="global")
            if m.fact_key.startswith("owner_rule_")
        ]
        rows: list[list[InlineKeyboardButton]] = []
        for rule in rules[:10]:
            short = rule.content.strip()
            if len(short) > 26:
                short = short[:25] + "…"
            rows.append([
                InlineKeyboardButton(
                    text=f"🗑 Удалить #{rule.id} — {short}",
                    callback_data=f"rule_del:{rule.id}",
                )
            ])
        rows.append([InlineKeyboardButton(text="🎓 Добавить правило", callback_data="nav:teach")])
        rows.append([
            InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
        ])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def _build_teach_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="📜 К списку правил", callback_data="nav:rules")],
                [
                    InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _build_report_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="🔄 Обновить", callback_data="nav:report")],
                [
                    InlineKeyboardButton(text="🛒 Магазин FunPay", callback_data="nav:fp"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _build_memory_keyboard(self, show_clear: bool = True) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        if show_clear:
            rows.append([InlineKeyboardButton(text="🧹 Очистить память симулятора", callback_data="reset:memory")])
        rows.append([
            InlineKeyboardButton(text="⬅️ К ИИ", callback_data="nav:ai"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
        ])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def _format_home_text(self, user_id: int, first_name: str) -> str:
        state = self._get_state(user_id)
        name = html.escape(first_name or "друг")
        db_kind = "PostgreSQL" if self.assistant.store.is_postgres else "SQLite"
        fp_state = (
            "⏸ Пауза" if (self.bridge and self.bridge.paused)
            else ("🟢 Активен" if (self.bridge and self.bridge.fp_ready) else "⚪️ Выкл")
        )
        raise_state = "🟢 авто" if (self.bridge and self.bridge.auto_raise_enabled) else "⏹ выкл"
        lots_count = self.assistant.store.get_setting("lots_catalog_count", "0") or "0"
        vip_servers = len(self.assistant.store.list_vip_servers())
        vip_active = len(
            self.assistant.store.list_vip_rentals(
                statuses=("active", "waiting_nick", "pending_manual", "revoke_failed"),
                limit=200,
            )
        )
        return (
            f"🎛 <b>Главное меню</b> — {name}\n\n"
            "<blockquote>"
            f"🛒 <b>FunPay:</b> {fp_state} · {lots_count} лотов · Поднятие: {raise_state}\n"
            f"🎮 <b>VIP Roblox:</b> {vip_servers} серв. · {vip_active} активных аренд\n"
            f"🧠 <b>ИИ:</b> {html.escape(_model_label(state.model))} · {html.escape(_mode_label(state.mode))}\n"
            f"🗄 <b>База:</b> {db_kind}"
            "</blockquote>\n\n"
            "<i>Выберите нужный раздел ниже 👇</i>"
        )

    def _format_mode_text(self, user_id: int) -> str:
        state = self._get_state(user_id)
        desc = (
            f"Симулятор FunPay: {int(state.sim_delay_seconds)}с задержка, префикс, лоты, память и правила магазина."
            if state.mode == "funpay"
            else "В свободных режимах бот отвечает сразу без FunPay-задержки."
        )
        return (
            "🎭 <b>Выбор режима общения</b>\n\n"
            f"<blockquote><b>Активен:</b> {html.escape(_mode_label(state.mode))}\n"
            f"{html.escape(desc)}</blockquote>\n\n"
            "Нажмите на нужный режим или настройте параметры симулятора:"
        )

    async def cmd_start(self, message: Message) -> None:
        if not message.from_user:
            return
        name = message.from_user.first_name or message.from_user.username or "друг"
        await message.answer(
            "👋 На связи! Кнопки быстрого доступа внизу 👇",
            reply_markup=self._build_main_reply_keyboard(),
            disable_notification=True,
        )
        await message.answer(
            self._format_home_text(message.from_user.id, name),
            reply_markup=self._build_home_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    def _build_fp_keyboard(self) -> InlineKeyboardMarkup:
        assert self.bridge is not None
        pause_btn = (
            "▶️ Включить автоответы" if self.bridge.paused else "⏸ Пауза автоответов"
        )
        notify_btn = (
            "🔔 Уведомления: ВКЛ" if self.bridge.notify_enabled else "🔕 Уведомления: ВЫКЛ"
        )
        raise_btn = (
            "🚀 Поднятие: ВКЛ" if self.bridge.auto_raise_enabled else "🚀 Поднятие: ВЫКЛ"
        )
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=pause_btn, callback_data="fp:toggle_pause")],
                [
                    InlineKeyboardButton(text=notify_btn, callback_data="fp:toggle_notify"),
                    InlineKeyboardButton(text=raise_btn, callback_data="fp:toggle_raise"),
                ],
                [
                    InlineKeyboardButton(text="📦 Лоты и таймер", callback_data="nav:lots"),
                    InlineKeyboardButton(text="📦 Склад выдачи", callback_data="stock:list:0"),
                ],
                [
                    InlineKeyboardButton(text="⚡ Авто-фичи", callback_data="fp:auto_menu"),
                    InlineKeyboardButton(text="👥 Клиенты", callback_data="fp:memories"),
                ],
                [InlineKeyboardButton(text="✅ Попросить подтвердить заказы", callback_data="vip:remind_confirm")],
                [InlineKeyboardButton(text="⬅️ Назад в меню", callback_data="nav:home")],
            ]
        )

    def _build_auto_features_keyboard(self) -> InlineKeyboardMarkup:
        assert self.bridge is not None
        greet_btn = f"🤝 Привет заказчику: {'ВКЛ' if self.bridge.auto_greet_enabled else 'ВЫКЛ'}"
        thank_btn = f"⭐ Спасибо за закрытие: {'ВКЛ' if self.bridge.auto_thank_enabled else 'ВЫКЛ'}"
        rev_btn = f"💬 Ответ на отзывы: {'ВКЛ' if self.bridge.auto_review_reply_enabled else 'ВЫКЛ'}"
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=greet_btn, callback_data="fp:toggle_greet")],
                [InlineKeyboardButton(text=thank_btn, callback_data="fp:toggle_thank")],
                [InlineKeyboardButton(text=rev_btn, callback_data="fp:toggle_review_reply")],
                [
                    InlineKeyboardButton(text="🛒 Пульт FunPay", callback_data="nav:fp"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _format_auto_features_text(self) -> str:
        assert self.bridge is not None
        g = "✅ ВКЛ" if self.bridge.auto_greet_enabled else "⏹ ВЫКЛ"
        t = "✅ ВКЛ" if self.bridge.auto_thank_enabled else "⏹ ВЫКЛ"
        r = "✅ ВКЛ" if self.bridge.auto_review_reply_enabled else "⏹ ВЫКЛ"
        return (
            "⚡ <b>Авто-фичи по заказам и отзывам</b>\n\n"
            "<blockquote>"
            f"🤝 <b>Приветствие после оплаты:</b> {g}\n"
            f"⭐ <b>Благодарность после подтверждения:</b> {t}\n"
            f"💬 <b>Авто-ответ на отзывы 4–5★:</b> {r}\n"
            "🛑 <b>Перехват диалога:</b> если вы пишете сами — ИИ сразу замолкает в этом чате"
            "</blockquote>\n\n"
            "<i>Нажмите на нужный пункт ниже, чтобы включить или выключить:</i>"
        )

    def _build_lots_keyboard(self) -> InlineKeyboardMarkup:
        raise_btn = (
            "⬆️ Авто-поднятие: ВКЛ"
            if (self.bridge and self.bridge.auto_raise_enabled)
            else "⬆️ Авто-поднятие: ВЫКЛ"
        )
        watch_btn = (
            "👀 Слежка за лотами: ВКЛ"
            if (not self.bridge or self.bridge.lots_watch_enabled)
            else "👀 Слежка за лотами: ВЫКЛ"
        )
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="🚀 Поднять сейчас", callback_data="fp:raise_lots"),
                    InlineKeyboardButton(text="🔄 Переизучить", callback_data="fp:sync_lots"),
                ],
                [
                    InlineKeyboardButton(text=raise_btn, callback_data="fp:toggle_raise"),
                    InlineKeyboardButton(text=watch_btn, callback_data="fp:toggle_watch"),
                ],
                [
                    InlineKeyboardButton(text="📦 Склад автовыдачи", callback_data="stock:list:0"),
                    InlineKeyboardButton(text="💡 Микро-лоты", callback_data="fp:micro_lots"),
                ],
                [
                    InlineKeyboardButton(text="🛒 Пульт FunPay", callback_data="nav:fp"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )

    def _render_stock_list(self, page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
        assert self.bridge is not None
        lots = self.bridge.get_lots_index()
        if not lots:
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="🔄 Загрузить лоты с FunPay", callback_data="fp:sync_lots")],
                    [InlineKeyboardButton(text="⬅️ В пульт FunPay", callback_data="nav:fp")],
                ]
            )
            return (
                "📦 <b>Склад автовыдачи FunPay</b>\n\n"
                "Список лотов пока не загружен — нажмите <b>«🔄 Загрузить лоты с FunPay»</b>.",
                kb,
            )

        per_page = 6
        total_pages = max(1, (len(lots) + per_page - 1) // per_page)
        page = max(0, min(page, total_pages - 1))
        chunk = lots[page * per_page : (page + 1) * per_page]

        auto_cnt = sum(1 for x in lots if x.get("auto_delivery"))
        text = (
            f"📦 <b>Склад и менеджер автовыдачи</b> (стр. {page + 1}/{total_pages})\n\n"
            f"<blockquote>Всего лотов: <b>{len(lots)}</b> | С автовыдачей: <b>{auto_cnt}</b></blockquote>\n\n"
            "Нажмите на любой лот ниже, чтобы пополнить склад, включить автовыдачу или задать инструкцию после покупки:"
        )
        rows: list[list[InlineKeyboardButton]] = []
        for item in chunk:
            mark = "⚡ " if item.get("auto_delivery") else "📄 "
            title = str(item.get("title") or f"Лот #{item['offer_id']}").strip()
            short = title[:34] + ("…" if len(title) > 34 else "")
            rows.append([
                InlineKeyboardButton(
                    text=f"{mark}{short} ({item.get('price', '')})",
                    callback_data=f"stock_lot:{item['sub_id']}:{item['offer_id']}",
                )
            ])

        nav_row: list[InlineKeyboardButton] = []
        if page > 0:
            nav_row.append(InlineKeyboardButton(text="◀️ Назад", callback_data=f"stock:list:{page - 1}"))
        nav_row.append(InlineKeyboardButton(text="🔍 Проверить остатки", callback_data="stock_check"))
        if page + 1 < total_pages:
            nav_row.append(InlineKeyboardButton(text="Вперёд ▶️", callback_data=f"stock:list:{page + 1}"))
        rows.append(nav_row)
        rows.append([
            InlineKeyboardButton(text="🛒 Пульт FunPay", callback_data="nav:fp"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
        ])
        return text, InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_stock_lot_view(self, info: Any) -> tuple[str, InlineKeyboardMarkup]:
        assert self.bridge is not None
        ad_label = "✅ ВКЛ" if info.auto_delivery else "⏹ ВЫКЛ"
        act_label = "🟢 Показан" if info.active else "⏸ Скрыт"
        stock_cnt = len(info.secret_lines)
        inf_on = self.bridge.is_infinite_stock(info.offer_id)
        custom_post = self.bridge.get_lot_post_message(info.offer_id)
        custom_preview = (custom_post[:100] + "…") if len(custom_post) > 100 else (custom_post or "стандартное приветствие")

        preview_lines = []
        for idx, line in enumerate(info.secret_lines[:3], start=1):
            clipped = (line[:55] + "…") if len(line) > 55 else line
            preview_lines.append(f"{idx}. <code>{html.escape(clipped)}</code>")
        stock_block = "\n".join(preview_lines) if preview_lines else "<i>(склад автовыдачи пуст)</i>"

        text = (
            f"📦 <b>Управление лотом</b> <code>#{info.offer_id}</code>\n"
            f"<b>{html.escape(info.title)}</b>\n\n"
            "<blockquote>"
            f"💰 <b>Цена:</b> {html.escape(info.price)} | 👁 <b>Видимость:</b> {act_label}\n"
            f"⚡ <b>Автовыдача FunPay:</b> {ad_label}\n"
            f"🗄 <b>В складе строк:</b> <b>{stock_cnt} шт.</b> (Наличие: {info.amount})\n"
            f"♾ <b>Авто-досыпка до 500:</b> {'✅ ВКЛ (бесконечный склад)' if inf_on else '⏹ ВЫКЛ'}\n"
            f"📝 <b>Авто-инструкция бота:</b> {html.escape(custom_preview)}"
            "</blockquote>\n\n"
            f"<b>Первые позиции склада:</b>\n{stock_block}"
        )
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="➕ Пополнить склад автовыдачи", callback_data=f"stock_add:{info.sub_id}:{info.offer_id}")],
                [
                    InlineKeyboardButton(text=f"⚡ Автовыдача: {'ВКЛ' if info.auto_delivery else 'ВЫКЛ'}", callback_data=f"stock_tgl_ad:{info.sub_id}:{info.offer_id}"),
                    InlineKeyboardButton(text=f"👁 Лот: {'Показан' if info.active else 'Скрыт'}", callback_data=f"stock_tgl_act:{info.sub_id}:{info.offer_id}"),
                ],
                [InlineKeyboardButton(text=f"♾ Бесконечный склад: {'ВКЛ' if inf_on else 'ВЫКЛ'}", callback_data=f"stock_tgl_inf:{info.sub_id}:{info.offer_id}")],
                [InlineKeyboardButton(text="📝 Задать авто-инструкцию после покупки", callback_data=f"stock_msg:{info.sub_id}:{info.offer_id}")],
                [
                    InlineKeyboardButton(text="⬅️ К складу", callback_data="stock:list:0"),
                    InlineKeyboardButton(text="🛒 Пульт", callback_data="nav:fp"),
                ],
            ]
        )
        return text, kb

    async def cmd_stock(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge or not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        text, kb = self._render_stock_list(0)
        await message.answer(text, reply_markup=kb, parse_mode=ParseMode.HTML)

    # ------------------------------------------------------------------
    # Roblox VIP Auto-Rent Panel (/vip)
    # ------------------------------------------------------------------

    def _render_vip_home(self, twin_line: str | None = None) -> tuple[str, InlineKeyboardMarkup]:
        assert self.bridge is not None
        vip = self.bridge.vip
        servers = self.assistant.store.list_vip_servers()
        rules = self.assistant.store.list_vip_offer_rules()
        active_rentals = self.assistant.store.list_vip_rentals(
            statuses=("active", "waiting_nick", "pending_manual", "revoke_failed"),
            limit=200,
        )
        cookie_set = bool(vip.get_cookie())
        cookie_txt = twin_line or ("🟢 Cookie подключён" if cookie_set else "⚪ Cookie не задан (работают ссылки / ручной режим)")
        bonus_h = vip.get_review_bonus_hours()
        bonus_txt = f"🎁 +{format_duration_human(bonus_h)} за отзыв" if bonus_h > 0 else "⏹ Бонус за отзыв ВЫКЛ"
        rot_txt = "🔄 Сброс ссылок: ВКЛ" if vip.get_auto_rotate_hourly_links() else "🔄 Сброс ссылок: ВЫКЛ"

        text = (
            "🎮 <b>VIP-серверы Roblox</b>\n\n"
            "<blockquote>"
            f"🍪 <b>Аккаунт:</b> {cookie_txt}\n"
            f"🖥 <b>Серверы:</b> {len(servers)} · 🔗 <b>Лоты:</b> {len(rules)} · 👥 <b>Аренды:</b> {len(active_rentals)}\n"
            f"🎁 <b>Бонус за отзыв:</b> {bonus_txt} · {rot_txt}"
            "</blockquote>\n\n"
            "<i>По умолчанию бот сразу отправляет VIP-ссылку, по истечении времени перегенерирует её (старая ссылка умирает) и продлевает +1ч за отзыв.</i>"
        )
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text=f"🖥 Серверы ({len(servers)})", callback_data="vip:servers"),
                    InlineKeyboardButton(text=f"🔗 Лоты ({len(rules)})", callback_data="vip:rules"),
                ],
                [
                    InlineKeyboardButton(text=f"👥 Арендаторы ({len(active_rentals)})", callback_data="vip:rentals:active"),
                    InlineKeyboardButton(text=bonus_txt, callback_data="vip:toggle_bonus"),
                ],
                [
                    InlineKeyboardButton(text=rot_txt, callback_data="vip:toggle_rotate"),
                    InlineKeyboardButton(text="🔗 Всё в режим Ссылок", callback_data="vip:all_link"),
                ],
                [
                    InlineKeyboardButton(text="🍪 Cookie Roblox", callback_data="vip:cookie_prompt"),
                    InlineKeyboardButton(text="🔍 Импорт серверов", callback_data="vip:discover"),
                ],
                [
                    InlineKeyboardButton(text="👥 Вкл. Friends Allowed везде", callback_data="vip:enable_friends_all"),
                    InlineKeyboardButton(text="✅ Попросить подтвердить", callback_data="vip:remind_confirm"),
                ],
                [
                    InlineKeyboardButton(text="🧪 Тест выдачи (по нику)", callback_data="vip:test_prompt"),
                    InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                ],
            ]
        )
        return text, kb

    def _render_vip_servers(self) -> tuple[str, InlineKeyboardMarkup]:
        servers = self.assistant.store.list_vip_servers()
        mode_labels = {"link": "🔗 ссылка", "friend": "🤝 друзья", "whitelist": "🛡 whitelist"}
        lines = ["🖥 <b>Ваши VIP-серверы Roblox</b>\n"]
        rows: list[list[InlineKeyboardButton]] = []
        if not servers:
            lines.append("<i>Пока нет ни одного сервера. Нажмите «➕ Добавить сервер» или «🔍 Импорт из Roblox».</i>")
        else:
            for srv in servers:
                active_cnt = self.assistant.store.count_active_vip_rentals(srv.id)
                m_lbl = mode_labels.get(srv.access_mode, srv.access_mode)
                link_mark = "🔗" if srv.invite_link else "⚠️ нет ссылки"
                lines.append(f"• <b>{html.escape(srv.name)}</b> ({m_lbl}) · занято: <b>{active_cnt}</b> · {link_mark}")
                rows.append([
                    InlineKeyboardButton(
                        text=f"⚙️ {srv.name[:24]} ({m_lbl})",
                        callback_data=f"vip:srv:{srv.id}",
                    )
                ])
        rows.append([
            InlineKeyboardButton(text="➕ Добавить вручную", callback_data="vip:add_srv_prompt"),
            InlineKeyboardButton(text="🔍 Импорт из Roblox", callback_data="vip:discover"),
        ])
        rows.append([
            InlineKeyboardButton(text="⚡ Создать из VIP-лотов FunPay", callback_data="vip:sync_from_lots"),
            InlineKeyboardButton(text="👥 Вкл. Friends Allowed везде", callback_data="vip:enable_friends_all"),
        ])
        rows.append([
            InlineKeyboardButton(text="⬅️ К VIP-панели", callback_data="vip:home"),
        ])
        return "\n".join(lines)[:4000], InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_server_detail(self, server_id: int) -> tuple[str, InlineKeyboardMarkup]:
        srv = self.assistant.store.get_vip_server(server_id)
        if srv is None:
            return "❌ Сервер не найден.", InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="⬅️ К серверам", callback_data="vip:servers")]]
            )
        mode_labels = {
            "link": "🔗 Выдача VIP-ссылки (30 дн / общий доступ)",
            "friend": "🤝 Добавление в друзья (почасовая)",
            "whitelist": "🛡 Whitelist по нику (если указан VIP Server ID)",
        }
        link_txt = html.escape(srv.invite_link) if srv.invite_link else "<i>не задана</i>"
        rid_txt = str(srv.vip_server_id) if srv.vip_server_id else "<i>не указан</i>"
        text = (
            f"🖥 <b>{html.escape(srv.name)}</b>\n\n"
            "<blockquote>"
            f"⚙️ <b>Режим по умолчанию:</b> {mode_labels.get(srv.access_mode, srv.access_mode)}\n"
            f"🆔 <b>Roblox Server ID:</b> <code>{rid_txt}</code>\n"
            f"🔗 <b>Ссылка:</b> {link_txt}"
            "</blockquote>\n\n"
            "<i>Нажмите на режим ниже, чтобы переключить способ выдачи по умолчанию:</i>"
        )
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=("✅ " if srv.access_mode == "link" else "") + "🔗 Ссылка",
                        callback_data=f"vip:srv_mode:{srv.id}:link",
                    ),
                    InlineKeyboardButton(
                        text=("✅ " if srv.access_mode == "friend" else "") + "🤝 Друзья",
                        callback_data=f"vip:srv_mode:{srv.id}:friend",
                    ),
                    InlineKeyboardButton(
                        text=("✅ " if srv.access_mode == "whitelist" else "") + "🛡 Whitelist",
                        callback_data=f"vip:srv_mode:{srv.id}:whitelist",
                    ),
                ],
                [InlineKeyboardButton(text="🔗 Изменить VIP-ссылку / ID", callback_data=f"vip:edit_link:{srv.id}")],
                [InlineKeyboardButton(text="🗑 Удалить сервер", callback_data=f"vip:del_srv:{srv.id}")],
                [InlineKeyboardButton(text="⬅️ К серверам", callback_data="vip:servers")],
            ]
        )
        return text, kb

    def _render_vip_rules(self) -> tuple[str, InlineKeyboardMarkup]:
        rules = self.assistant.store.list_vip_offer_rules()
        servers = {s.id: s for s in self.assistant.store.list_vip_servers()}
        lines = ["🔗 <b>Лоты FunPay, привязанные к VIP-аренде</b>\n"]
        rows: list[list[InlineKeyboardButton]] = []
        if not rules:
            lines.append("<i>Пока ни один лот не привязан. Нажмите «➕ Привязать лот FunPay»!</i>")
        else:
            for r in rules:
                srv = servers.get(r.server_id)
                srv_name = srv.name if srv else f"#{r.server_id}"
                mode = r.access_mode or (srv.access_mode if srv else "link")
                dur = format_duration_human(r.duration_hours)
                title = html.escape((r.offer_title or f"Лот #{r.offer_id}")[:36])
                lines.append(f"• <b>{title}</b> → <b>{html.escape(srv_name)}</b> · <b>{dur}</b> ({mode})")
                rows.append([
                    InlineKeyboardButton(
                        text=f"❌ Отвязать: {title[:22]} ({dur})",
                        callback_data=f"vip:rule_del:{r.offer_id}",
                    )
                ])
        rows.append([
            InlineKeyboardButton(text="⚡ Авто-привязать все VIP лоты", callback_data="vip:autobind"),
        ])
        rows.append([
            InlineKeyboardButton(text="➕ Создать серверы из лотов + связать", callback_data="vip:sync_from_lots"),
        ])
        rows.append([InlineKeyboardButton(text="➕ Привязать вручную", callback_data="vip:bind_list:0")])
        rows.append([InlineKeyboardButton(text="⬅️ К VIP-панели", callback_data="vip:home")])
        return "\n".join(lines)[:4000], InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_bind_list(self, page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
        items = load_lots_index(self.assistant.store)
        if not items:
            return (
                "📦 Список лотов FunPay пока пуст — сначала откройте «📦 Лоты и таймер» → «🔄 Изучить сейчас».",
                InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:rules")]]),
            )
        # Prioritize Roblox / VIP offers first
        sorted_items = sorted(
            items,
            key=lambda x: (0 if ("vip" in str(x.get("title", "")).lower() or "вип" in str(x.get("title", "")).lower() or "blox" in str(x.get("sub_name", "")).lower() or "roblox" in str(x.get("sub_name", "")).lower()) else 1, -int(x.get("offer_id", 0))),
        )
        per_page = 8
        total_pages = max(1, (len(sorted_items) + per_page - 1) // per_page)
        page = max(0, min(page, total_pages - 1))
        chunk = sorted_items[page * per_page : (page + 1) * per_page]
        bound_ids = {r.offer_id for r in self.assistant.store.list_vip_offer_rules()}

        rows: list[list[InlineKeyboardButton]] = []
        for it in chunk:
            oid = int(it["offer_id"])
            mark = "✅ " if oid in bound_ids else "🎮 "
            title = str(it.get("title") or f"Лот #{oid}")[:30]
            price = str(it.get("price") or "")
            rows.append([
                InlineKeyboardButton(text=f"{mark}{title} ({price})", callback_data=f"vip:pick_offer:{oid}")
            ])
        nav_row: list[InlineKeyboardButton] = []
        if page > 0:
            nav_row.append(InlineKeyboardButton(text="◀️", callback_data=f"vip:bind_list:{page - 1}"))
        nav_row.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="vip:noop"))
        if page + 1 < total_pages:
            nav_row.append(InlineKeyboardButton(text="▶️", callback_data=f"vip:bind_list:{page + 1}"))
        rows.append(nav_row)
        rows.append([InlineKeyboardButton(text="⬅️ К привязанным лотам", callback_data="vip:rules")])
        return "🔗 <b>Выберите лот FunPay для привязки к VIP-серверу:</b>", InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_pick_server(self, offer_id: int) -> tuple[str, InlineKeyboardMarkup]:
        servers = self.assistant.store.list_vip_servers()
        if not servers:
            return (
                "⚠️ Сначала добавьте хотя бы 1 VIP-сервер!",
                InlineKeyboardMarkup(inline_keyboard=[
                    [InlineKeyboardButton(text="➕ Добавить сервер", callback_data="vip:add_srv_prompt")],
                    [InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:bind_list:0")],
                ]),
            )
        rows = [
            [InlineKeyboardButton(text=f"🖥 {srv.name}", callback_data=f"vip:pick_srv:{offer_id}:{srv.id}")]
            for srv in servers
        ]
        rows.append([InlineKeyboardButton(text="⬅️ К выбору лота", callback_data="vip:bind_list:0")])
        return f"🖥 <b>К какому VIP-серверу привязать лот #{offer_id}?</b>", InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_pick_duration(self, offer_id: int, server_id: int) -> tuple[str, InlineKeyboardMarkup]:
        presets = [
            ("⏱ 1 час", "1"),
            ("⏱ 2 часа", "2"),
            ("⏱ 3 часа", "3"),
            ("⏱ 5 часов", "5"),
            ("⏱ 12 часов", "12"),
            ("📅 24 часа (сутки)", "24"),
        ]
        rows: list[list[InlineKeyboardButton]] = []
        for i in range(0, len(presets), 2):
            pair = presets[i : i + 2]
            rows.append([
                InlineKeyboardButton(text=lbl, callback_data=f"vip:pick_dur:{offer_id}:{server_id}:{hrs}")
                for lbl, hrs in pair
            ])
        rows.append([InlineKeyboardButton(text="⬅️ Назад", callback_data=f"vip:pick_offer:{offer_id}")])
        return "⏱ <b>Выберите срок аренды для этого лота:</b>", InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_pick_mode(self, offer_id: int, server_id: int, hours: str) -> tuple[str, InlineKeyboardMarkup]:
        rows = [
            [InlineKeyboardButton(text="🤝 Друзья по нику (добавить → кик + удалить)", callback_data=f"vip:bind_save:{offer_id}:{server_id}:{hours}:friend")],
            [InlineKeyboardButton(text="🛡 Whitelist по нику (если есть Server ID)", callback_data=f"vip:bind_save:{offer_id}:{server_id}:{hours}:whitelist")],
            [InlineKeyboardButton(text="🔗 Авто-ссылка сразу", callback_data=f"vip:bind_save:{offer_id}:{server_id}:{hours}:link")],
            [InlineKeyboardButton(text="⬅️ Назад", callback_data=f"vip:pick_srv:{offer_id}:{server_id}")],
        ]
        return "⚙️ <b>Как бот должен выдавать доступ при покупке этого лота?</b>", InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_rentals(self, mode: str = "active") -> tuple[str, InlineKeyboardMarkup]:
        if mode == "all":
            rentals = self.assistant.store.list_vip_rentals(limit=12)
            title = "👥 <b>Последние аренды VIP (все статусы)</b>"
        else:
            rentals = self.assistant.store.list_vip_rentals(
                statuses=("active", "waiting_nick", "queued", "pending_manual", "revoke_failed"),
                limit=15,
            )
            title = "👥 <b>Активные арендаторы VIP</b>"

        servers = {s.id: s for s in self.assistant.store.list_vip_servers()}
        status_emoji = {
            "active": "🟢",
            "waiting_nick": "✏️",
            "queued": "⏳",
            "pending_manual": "🚨",
            "expired": "⏹",
            "revoke_failed": "⚠️",
            "revoked": "⛔",
            "refunded": "💸",
        }
        lines = [title + "\n"]
        rows: list[list[InlineKeyboardButton]] = []
        if not rentals:
            lines.append("<i>Список пока пуст.</i>")
        else:
            for r in rentals:
                srv = servers.get(r.server_id)
                srv_name = srv.name if srv else f"#{r.server_id}"
                nick = r.roblox_username or r.buyer_name
                members = self.assistant.store.list_vip_rental_members(r.id)
                k_tag = f" (+{len(members)})" if members else ""
                rem = format_remaining_human(r.expires_at) if r.status == "active" else r.status
                bon = " 🎁" if r.review_bonus_granted else ""
                em = status_emoji.get(r.status, "•")
                lines.append(f"{em} <b>{html.escape(nick)}{k_tag}</b> · {html.escape(srv_name)} · <code>{rem}</code>{bon}")
                rows.append([
                    InlineKeyboardButton(
                        text=f"{em} {nick[:14]}{k_tag} ({rem})",
                        callback_data=f"vip:rview:{r.id}",
                    )
                ])
        if any(r.status in {"revoke_failed", "pending_manual"} for r in rentals):
            rows.append([InlineKeyboardButton(text="🧹 Освободить зависшие (кик + закрыть)", callback_data="vip:clear_stuck")])
        rows.append([
            InlineKeyboardButton(
                text="📜 Все (вкл. завершённые)" if mode != "all" else "🟢 Только активные",
                callback_data="vip:rentals:all" if mode != "all" else "vip:rentals:active",
            ),
            InlineKeyboardButton(text="⬅️ VIP-панель", callback_data="vip:home"),
        ])
        return "\n".join(lines)[:4000], InlineKeyboardMarkup(inline_keyboard=rows)

    def _render_vip_rental_detail(self, rental_id: int) -> tuple[str, InlineKeyboardMarkup]:
        r = self.assistant.store.get_vip_rental_by_id(rental_id)
        if r is None:
            return "❌ Аренда не найдена.", InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="⬅️ К списку", callback_data="vip:rentals:active")]]
            )
        srv = self.assistant.store.get_vip_server(r.server_id)
        srv_name = srv.name if srv else f"#{r.server_id}"
        rem = format_remaining_human(r.expires_at)
        members = self.assistant.store.list_vip_rental_members(r.id)
        friends_line = (
            f"\n👥 <b>Кенты ({len(members)}/3):</b> "
            + ", ".join(html.escape(m.roblox_username) for m in members)
            if members
            else ""
        )
        err_line = f"\n⚠️ <b>Ошибка:</b> {html.escape(r.last_error)}" if r.last_error else ""
        text = (
            f"👤 <b>Аренда #{r.id}</b> · Заказ <code>#{html.escape(r.order_id)}</code>\n\n"
            "<blockquote>"
            f"🖥 <b>Сервер:</b> {html.escape(srv_name)} ({r.access_mode})\n"
            f"🛒 <b>Покупатель FunPay:</b> {html.escape(r.buyer_name)}\n"
            f"🎮 <b>Roblox:</b> {html.escape(r.roblox_username or 'ждём ник')}{friends_line}\n"
            f"⏱ <b>Срок / Осталось:</b> {format_duration_human(r.duration_hours)} / <b>{rem}</b>\n"
            f"📊 <b>Статус:</b> <code>{r.status}</code> · Бонус за отзыв: {'✅' if r.review_bonus_granted else '—'}"
            f"{err_line}"
            "</blockquote>"
        )
        rows: list[list[InlineKeyboardButton]] = []
        if r.status in {"waiting_nick", "pending_manual"}:
            rows.append([InlineKeyboardButton(text="✅ Подтвердить выдачу и старт", callback_data=f"vip:confirm:{r.id}")])
        rows.append([
            InlineKeyboardButton(text="⏱ +1 час", callback_data=f"vip:ext:{r.id}:1"),
            InlineKeyboardButton(text="📅 +24 часа", callback_data=f"vip:ext:{r.id}:24"),
        ])
        rows.append([
            InlineKeyboardButton(text="⛔ Кикнуть / завершить", callback_data=f"vip:revoke:{r.id}"),
            InlineKeyboardButton(text="⬅️ К арендаторам", callback_data="vip:rentals:active"),
        ])
        if r.status in {"active", "waiting_nick", "queued", "pending_manual", "revoke_failed"}:
            rows.append([
                InlineKeyboardButton(text="🗑 Закрыть принудительно (освободить слот)", callback_data=f"vip:force_close:{r.id}"),
            ])
        return text, InlineKeyboardMarkup(inline_keyboard=rows)

    async def cmd_vip(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge or not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        text, kb = self._render_vip_home()
        await message.answer(text, reply_markup=kb, parse_mode=ParseMode.HTML)

    def _format_fp_text(self) -> str:
        assert self.bridge is not None
        auto_status = "⏸ НА ПАУЗЕ (только уведомления)" if self.bridge.paused else "✅ ВКЛЮЧЕНЫ"
        fp_conn = "🟢 Подключён" if self.bridge.fp_ready else "🔴 Не запущен"
        notify_status = "🔔 ВКЛ" if self.bridge.notify_enabled else "🔕 ВЫКЛ"
        raise_status = "🟢 В тайминг FunPay" if self.bridge.auto_raise_enabled else "⏹ ВЫКЛ"
        watch_status = "👀 Активна (каждые 15м)" if self.bridge.lots_watch_enabled else "⏹ ВЫКЛ"
        lots_count = self.assistant.store.get_setting("lots_catalog_count", "0") or "0"
        return (
            "🛒 <b>Пульт реального FunPay</b>\n\n"
            "<blockquote>"
            f"📡 <b>Аккаунт:</b> {fp_conn}\n"
            f"🤖 <b>Автоответы:</b> {auto_status}\n"
            f"📩 <b>Уведомления:</b> {notify_status}\n"
            f"📦 <b>Изучено лотов:</b> {lots_count}\n"
            f"🚀 <b>Поднятие:</b> {raise_status}\n"
            f"👀 <b>Слежка:</b> {watch_status}"
            "</blockquote>\n\n"
            "💡 <i>Ответить покупателю на FunPay вручную = Reply на его уведомление.</i>"
        )

    async def _safe_edit(
        self,
        callback: CallbackQuery,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        if not callback.message:
            return
        try:
            await callback.message.edit_text(
                text,
                reply_markup=reply_markup,
                parse_mode=ParseMode.HTML,
            )
        except TelegramBadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            await callback.message.answer(text, reply_markup=reply_markup, parse_mode=ParseMode.HTML)

    async def cmd_admin(self, message: Message, command: CommandObject) -> None:
        if not message.from_user or not self.bridge:
            return
        uid = message.from_user.id
        if self.bridge.is_admin(uid):
            await message.answer("✅ Вы уже привязаны как владелец FunPay. Откройте /fp для управления.")
            return
        secret = (command.args or "").strip()
        if not secret:
            await message.answer(
                f"Ваш Telegram ID: <code>{uid}</code>\n"
                "Чтобы привязать управление FunPay прямо сейчас, введите последние 6 символов вашего <code>FUNPAY_GOLDEN_KEY</code>:\n"
                "<code>/admin последние_символы</code>",
                parse_mode=ParseMode.HTML,
            )
            return
        if self.bridge.bind_admin(uid, secret):
            await message.answer(
                "✅ Права владельца FunPay выданы! Теперь вы будете получать уведомления и можете управлять ботом через /fp."
            )
        else:
            await message.answer("❌ Неверный код (нужны минимум последние 4 символа вашего golden_key).")

    async def cmd_fp(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge:
            await message.answer("FunPay-мост не подключён (запустите бот с FunPay, например `main.py`).")
            return
        if not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца. Привяжитесь командой /admin.")
            return
        await message.answer(
            self._format_fp_text(),
            reply_markup=self._build_fp_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_lots(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge or not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        await message.answer(
            self.bridge.format_learned_lots(),
            reply_markup=self._build_lots_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_raise(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge or not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        try:
            raised, skipped = await self.bridge.raise_lots()
            lines = ["🚀 <b>Поднятие лотов FunPay</b>"]
            lines.append(f"✅ Поднято: {', '.join(raised) if raised else 'пока ничего (на таймере)'}")
            if skipped:
                lines.append(f"⏳ Ожидание/лимит: {html.escape('; '.join(skipped[:5]))}")
            await message.answer("\n".join(lines), parse_mode=ParseMode.HTML)
        except Exception as exc:
            await message.answer(f"❌ Не удалось поднять лоты: {exc}")

    async def cmd_report(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self.bridge:
            await message.answer("Отчёты доступны при совместном запуске FunPay + Telegram.")
            return
        if not self.bridge.is_admin(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца. Привяжитесь командой /admin.")
            return
        await message.answer(
            self.bridge.format_daily_report(hours=24),
            reply_markup=self._build_report_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    def _can_teach(self, user_id: int) -> bool:
        return self.bridge is None or self.bridge.is_admin(user_id)

    def _save_owner_rule(self, rule_text: str):
        return self.assistant.store.add_memory(
            scope="global",
            buyer_key=None,
            fact_key=f"owner_rule_{int(time.time() * 1000)}",
            content=rule_text.strip(),
            tags=["правило", "обучение"],
            importance=5,
        )

    def _format_rules_text(self) -> str:
        rules = [
            m for m in self.assistant.store.list_memories(scope="global")
            if m.fact_key.startswith("owner_rule_")
        ]
        lines = ["📜 <b>Правила, которым вы обучили ИИ:</b>", ""]
        if not rules:
            lines.append("— пока правил нет.")
            lines.append("\nДобавьте первое правило командой:\n<code>/teach Не давай скидку больше 50 ₽</code>")
        else:
            lines.append("<blockquote>")
            for r in rules:
                lines.append(f"• <b>#{r.id}</b> — {html.escape(r.content)}")
            lines.append("</blockquote>")
            lines.append("\nНажмите кнопку ниже, чтобы удалить правило в один тап.")
        return "\n".join(lines)

    async def cmd_teach(self, message: Message, command: CommandObject) -> None:
        if not message.from_user:
            return
        if not self._can_teach(message.from_user.id):
            await message.answer("🔒 Обучать ИИ может только владелец (/admin).")
            return
        rule_text = (command.args or "").strip()
        if not rule_text:
            await message.answer(
                "🎓 <b>Обучение ИИ под ваш магазин</b> <code>[TEACH_PROMPT]</code>\n\n"
                "Отправьте правило командой:\n"
                "<code>/teach Если просят скидку — вежливо отказывай</code>\n\n"
                "Или просто сделайте <b>Reply (Ответить)</b> на это сообщение любым правилом — ИИ запомнит его навсегда (и для FunPay, и для симулятора).",
                parse_mode=ParseMode.HTML,
            )
            return
        rec = self._save_owner_rule(rule_text)
        await message.answer(
            f"✅ <b>Запомнил правило #{rec.id}!</b>\n<blockquote>{html.escape(rec.content)}</blockquote>",
            reply_markup=self._build_rules_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_rules(self, message: Message) -> None:
        if not message.from_user:
            return
        if not self._can_teach(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        await message.answer(
            self._format_rules_text(),
            reply_markup=self._build_rules_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_delrule(self, message: Message, command: CommandObject) -> None:
        if not message.from_user:
            return
        if not self._can_teach(message.from_user.id):
            await message.answer("🔒 Доступ только для владельца (/admin).")
            return
        raw_id = (command.args or "").strip().lstrip("#")
        if not raw_id.isdigit():
            await message.answer("Укажите ID правила: <code>/delrule 12</code>", parse_mode=ParseMode.HTML)
            return
        rec = self.assistant.store.get_memory(int(raw_id))
        if rec is None or not rec.fact_key.startswith("owner_rule_"):
            await message.answer("Правило с таким ID не найдено.")
            return
        self.assistant.store.delete_memory(rec.id)
        await message.answer(f"🗑 Правило #{rec.id} удалено.")

    async def cmd_mode(self, message: Message) -> None:
        if not message.from_user:
            return
        state = self._get_state(message.from_user.id)
        await message.answer(
            self._format_mode_text(message.from_user.id),
            reply_markup=self._build_mode_keyboard(state.mode, state.sim_delay_seconds, state.show_thinking),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_model(self, message: Message) -> None:
        if not message.from_user:
            return
        state = self._get_state(message.from_user.id)
        await message.answer(
            f"🧠 <b>Текущая модель:</b> {html.escape(_model_label(state.model))}\n\nВыбери модель:",
            reply_markup=self._build_model_keyboard(state.model),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_sysprompt(self, message: Message, command: CommandObject) -> None:
        if not message.from_user:
            return
        prompt_text = (command.args or "").strip()
        if not prompt_text:
            await message.answer("Использование: <code>/sysprompt Ты строгий технарь...</code>", parse_mode=ParseMode.HTML)
            return
        self.assistant.store.upsert_tg_state(
            message.from_user.id,
            mode="custom",
            custom_prompt=prompt_text,
            default_model=self.settings.ai_model,
            default_sim_delay=self.settings.telegram_sim_delay_seconds,
        )
        await message.answer(
            f"✅ Промпт сохранён, включён режим <b>✍️ Свой промпт</b>.\n\n<code>{html.escape(prompt_text[:500])}</code>",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_thinking(self, message: Message) -> None:
        if not message.from_user:
            return
        state = self._get_state(message.from_user.id)
        updated = self.assistant.store.upsert_tg_state(
            message.from_user.id,
            show_thinking=not state.show_thinking,
            default_model=self.settings.ai_model,
            default_sim_delay=self.settings.telegram_sim_delay_seconds,
        )
        status = "включён ✅" if updated.show_thinking else "выключен ❌"
        await message.answer(f"🧠 Показ мыслей и обновлений памяти теперь <b>{status}</b>.", parse_mode=ParseMode.HTML)

    def _format_status_text(self, user_id: int) -> str:
        state = self._get_state(user_id)
        buyer_key = f"tg_sim:{user_id}"
        buyer_mems = self.assistant.store.list_memories(scope="buyer", buyer_key=buyer_key)
        global_mems = self.assistant.store.list_memories(scope="global")
        custom_preview = state.custom_prompt[:120] + ("..." if len(state.custom_prompt) > 120 else "")
        db_kind = "PostgreSQL" if self.assistant.store.is_postgres else "SQLite"
        return (
            "⚙️ <b>Текущие настройки</b>\n\n"
            "<blockquote>"
            f"🎭 <b>Режим:</b> {html.escape(_mode_label(state.mode))}\n"
            f"🧠 <b>Модель:</b> {html.escape(_model_label(state.model))}\n"
            f"⏱ <b>Задержка FunPay-симулятора:</b> {int(state.sim_delay_seconds)}с\n"
            f"💭 <b>Показ мыслей и памяти:</b> {'ВКЛ' if state.show_thinking else 'ВЫКЛ'}\n"
            f"🗂 <b>Память симулятора:</b> {len(buyer_mems)} личных | {len(global_mems)} общих\n"
            f"🗄 <b>База данных:</b> {db_kind}\n"
            f"✍️ <b>Свой промпт:</b> {html.escape(custom_preview or 'не задан')}"
            "</blockquote>"
        )

    def _format_sim_memory_text(self, user_id: int) -> str:
        buyer_key = f"tg_sim:{user_id}"
        buyer_mems = self.assistant.store.list_memories(scope="buyer", buyer_key=buyer_key)
        global_mems = self.assistant.store.list_memories(scope="global")

        lines = ["🧠 <b>Умная память FunPay-симулятора</b>", ""]
        lines.append("<b>О вас (как о покупателе):</b>")
        if not buyer_mems:
            lines.append("— пока ничего не запомнено")
        else:
            for m in buyer_mems[:15]:
                lines.append(f"• <code>{html.escape(m.fact_key)}</code>: {html.escape(m.content)}")

        lines.append("")
        lines.append("<b>Общие фишки магазина:</b>")
        if not global_mems:
            lines.append("— пока пусто")
        else:
            for m in global_mems[:15]:
                lines.append(f"• <code>{html.escape(m.fact_key)}</code>: {html.escape(m.content)}")
        return "\n".join(lines)

    async def cmd_status(self, message: Message) -> None:
        if not message.from_user:
            return
        await message.answer(
            self._format_status_text(message.from_user.id),
            reply_markup=self._build_status_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_memory(self, message: Message) -> None:
        if not message.from_user:
            return
        await message.answer(
            self._format_sim_memory_text(message.from_user.id),
            reply_markup=self._build_memory_keyboard(True),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_reset(self, message: Message) -> None:
        if not message.from_user:
            return
        uid = message.from_user.id
        state = self._get_state(uid)
        chat_key = f"tg_sim:{uid}" if state.mode == "funpay" else f"tg_mode:{state.mode}:{uid}"
        deleted = self.assistant.store.clear_chat_messages(chat_key)
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="🧹 Стереть также умную память симулятора", callback_data="reset:memory")]
            ]
        )
        await message.answer(
            f"🗑 История диалога очищена (удалено сообщений: {deleted}).",
            reply_markup=kb if state.mode == "funpay" else None,
        )

    async def on_callback(self, callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data or not callback.message:
            return
        uid = callback.from_user.id
        data = callback.data

        try:
            await self._dispatch_callback(callback, uid, data)
        except Exception as exc:
            logger.exception("Callback error (%s): %s", data, exc)
            try:
                await callback.answer(f"Ошибка: {str(exc)[:140]}", show_alert=True)
            except Exception:
                pass

    async def _dispatch_callback(self, callback: CallbackQuery, uid: int, data: str) -> None:
        if data.startswith("nav:"):
            target = data.split(":", 1)[1]
            name = callback.from_user.first_name or callback.from_user.username or "друг"
            if target == "home":
                await self._safe_edit(callback, self._format_home_text(uid, name), self._build_home_keyboard())
                await callback.answer()
                return
            if target == "ai":
                await self._safe_edit(callback, self._format_ai_hub_text(uid), self._build_ai_hub_keyboard(uid))
                await callback.answer()
                return
            if target == "mode":
                state = self._get_state(uid)
                await self._safe_edit(
                    callback,
                    self._format_mode_text(uid),
                    self._build_mode_keyboard(state.mode, state.sim_delay_seconds, state.show_thinking),
                )
                await callback.answer()
                return
            if target == "model":
                state = self._get_state(uid)
                await self._safe_edit(
                    callback,
                    f"🧠 <b>Выбор модели нейросети</b>\n\n<blockquote><b>Текущая:</b> {html.escape(_model_label(state.model))}</blockquote>",
                    self._build_model_keyboard(state.model),
                )
                await callback.answer()
                return
            if target == "fp":
                if not self.bridge:
                    await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                    return
                if not self.bridge.is_admin(uid):
                    await callback.answer("Сначала привяжитесь: /admin код", show_alert=True)
                    return
                await self._safe_edit(callback, self._format_fp_text(), self._build_fp_keyboard())
                await callback.answer()
                return
            if target == "lots":
                if not self.bridge:
                    await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                    return
                if not self.bridge.is_admin(uid):
                    await callback.answer("Сначала привяжитесь: /admin код", show_alert=True)
                    return
                await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                await callback.answer()
                return
            if target == "rules":
                if not self._can_teach(uid):
                    await callback.answer("Только для владельца (/admin)", show_alert=True)
                    return
                await self._safe_edit(callback, self._format_rules_text(), self._build_rules_keyboard())
                await callback.answer()
                return
            if target == "teach":
                if not self._can_teach(uid):
                    await callback.answer("Только для владельца (/admin)", show_alert=True)
                    return
                await self._safe_edit(
                    callback,
                    "🎓 <b>Обучение ИИ под ваш магазин</b> <code>[TEACH_PROMPT]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение с любым правилом или напишите команду:\n"
                    "<code>/teach В наличии только сервер для первоходов</code></blockquote>",
                    self._build_teach_keyboard(),
                )
                await callback.answer()
                return
            if target == "report":
                if not self.bridge:
                    await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                    return
                if not self.bridge.is_admin(uid):
                    await callback.answer("Сначала привяжитесь: /admin код", show_alert=True)
                    return
                await self._safe_edit(callback, self.bridge.format_daily_report(hours=24), self._build_report_keyboard())
                await callback.answer("Отчёт обновлён")
                return
            if target == "memory":
                await self._safe_edit(callback, self._format_sim_memory_text(uid), self._build_memory_keyboard(True))
                await callback.answer()
                return
            if target == "status":
                await self._safe_edit(callback, self._format_status_text(uid), self._build_status_keyboard())
                await callback.answer()
                return

        if data.startswith("mode:"):
            new_mode = data.split(":", 1)[1]
            if new_mode not in MODE_INFO:
                await callback.answer("Неизвестный режим")
                return
            state = self.assistant.store.upsert_tg_state(
                uid,
                mode=new_mode,
                default_model=self.settings.ai_model,
                default_sim_delay=self.settings.telegram_sim_delay_seconds,
            )
            await self._safe_edit(
                callback,
                self._format_mode_text(uid),
                self._build_mode_keyboard(state.mode, state.sim_delay_seconds, state.show_thinking),
            )
            await callback.answer(f"Режим: {_mode_label(state.mode)}")
            return

        if data == "toggle:delay":
            state = self._get_state(uid)
            try:
                idx = DELAY_PRESETS.index(float(int(state.sim_delay_seconds)))
                next_delay = DELAY_PRESETS[(idx + 1) % len(DELAY_PRESETS)]
            except ValueError:
                next_delay = DELAY_PRESETS[0]
            state = self.assistant.store.upsert_tg_state(
                uid,
                sim_delay_seconds=next_delay,
                default_model=self.settings.ai_model,
                default_sim_delay=self.settings.telegram_sim_delay_seconds,
            )
            await self._safe_edit(
                callback,
                self._format_mode_text(uid),
                self._build_mode_keyboard(state.mode, state.sim_delay_seconds, state.show_thinking),
            )
            await callback.answer(f"Задержка: {int(state.sim_delay_seconds)}с")
            return

        if data == "toggle:thinking":
            state = self._get_state(uid)
            state = self.assistant.store.upsert_tg_state(
                uid,
                show_thinking=not state.show_thinking,
                default_model=self.settings.ai_model,
                default_sim_delay=self.settings.telegram_sim_delay_seconds,
            )
            await self._safe_edit(
                callback,
                self._format_mode_text(uid),
                self._build_mode_keyboard(state.mode, state.sim_delay_seconds, state.show_thinking),
            )
            await callback.answer("Мысли ВКЛ" if state.show_thinking else "Мысли ВЫКЛ")
            return

        if data.startswith("model:"):
            new_model = data.split(":", 1)[1]
            if new_model not in self.settings.model_chain:
                await callback.answer("Модель недоступна")
                return
            state = self.assistant.store.upsert_tg_state(
                uid,
                model=new_model,
                default_model=self.settings.ai_model,
                default_sim_delay=self.settings.telegram_sim_delay_seconds,
            )
            await self._safe_edit(
                callback,
                f"🧠 <b>Выбор модели нейросети</b>\n\n<blockquote><b>Текущая:</b> {html.escape(_model_label(state.model))}</blockquote>",
                self._build_model_keyboard(state.model),
            )
            await callback.answer(f"Выбрана: {_model_label(state.model)}")
            return

        if data == "reset:memory":
            cnt = self.assistant.store.clear_buyer_memories(f"tg_sim:{uid}")
            await callback.answer(f"Память симулятора очищена ({cnt})", show_alert=True)
            await self._safe_edit(callback, self._format_sim_memory_text(uid), self._build_memory_keyboard(True))
            return

        if data.startswith("rule_del:"):
            if not self._can_teach(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            raw_id = data.split(":", 1)[1]
            if not raw_id.isdigit():
                await callback.answer("Неверный ID правила")
                return
            rec = self.assistant.store.get_memory(int(raw_id))
            if rec is None or not rec.fact_key.startswith("owner_rule_"):
                await callback.answer("Правило уже удалено")
            else:
                self.assistant.store.delete_memory(rec.id)
                await callback.answer(f"🗑 Правило #{rec.id} удалено")
            await self._safe_edit(callback, self._format_rules_text(), self._build_rules_keyboard())
            return

        if data.startswith("fp:"):
            if not self.bridge:
                await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                return
            if not self.bridge.is_admin(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            action = data.split(":", 1)[1]
            if action == "toggle_pause":
                self.bridge.set_paused(not self.bridge.paused)
                await self._safe_edit(callback, self._format_fp_text(), self._build_fp_keyboard())
                await callback.answer("Пауза ВКЛ" if self.bridge.paused else "Автоответы ВКЛ")
                return
            if action == "toggle_notify":
                self.bridge.set_notify_enabled(not self.bridge.notify_enabled)
                await self._safe_edit(callback, self._format_fp_text(), self._build_fp_keyboard())
                await callback.answer("Уведомления обновлены")
                return
            if action == "toggle_raise":
                self.bridge.set_auto_raise_enabled(not self.bridge.auto_raise_enabled)
                if "Таймер категорий" in (callback.message.text or ""):
                    await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                else:
                    await self._safe_edit(callback, self._format_fp_text(), self._build_fp_keyboard())
                await callback.answer("Авто-поднятие ВКЛ" if self.bridge.auto_raise_enabled else "Авто-поднятие ВЫКЛ")
                return
            if action == "toggle_watch":
                self.bridge.set_lots_watch_enabled(not self.bridge.lots_watch_enabled)
                await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                await callback.answer("Слежка ВКЛ" if self.bridge.lots_watch_enabled else "Слежка ВЫКЛ")
                return
            if action == "auto_menu":
                await self._safe_edit(callback, self._format_auto_features_text(), self._build_auto_features_keyboard())
                await callback.answer()
                return
            if action == "toggle_greet":
                self.bridge.set_auto_greet_enabled(not self.bridge.auto_greet_enabled)
                await self._safe_edit(callback, self._format_auto_features_text(), self._build_auto_features_keyboard())
                await callback.answer("Авто-привет обновлен")
                return
            if action == "toggle_thank":
                self.bridge.set_auto_thank_enabled(not self.bridge.auto_thank_enabled)
                await self._safe_edit(callback, self._format_auto_features_text(), self._build_auto_features_keyboard())
                await callback.answer("Благодарность обновлена")
                return
            if action == "toggle_review_reply":
                self.bridge.set_auto_review_reply_enabled(not self.bridge.auto_review_reply_enabled)
                await self._safe_edit(callback, self._format_auto_features_text(), self._build_auto_features_keyboard())
                await callback.answer("Авто-ответ на отзывы обновлен")
                return
            if action == "micro_lots":
                pack_path = self.settings.shop_knowledge_path.parent / "micro_lots_pack.md"
                raw = pack_path.read_text(encoding="utf-8") if pack_path.exists() else "Шаблоны пока не найдены."
                back_kb = InlineKeyboardMarkup(
                    inline_keyboard=[[
                        InlineKeyboardButton(text="⬅️ К лотам", callback_data="nav:lots"),
                        InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                    ]]
                )
                await self._safe_edit(
                    callback,
                    f"💡 <b>Готовые микро-лоты с автовыдачей</b>\n\n<blockquote>{html.escape(raw[:3400])}</blockquote>",
                    back_kb,
                )
                await callback.answer()
                return
            if action == "lots":
                await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                await callback.answer()
                return
            if action == "raise_lots":
                raised, skipped = await self.bridge.raise_lots(due_only=False)
                if raised:
                    await callback.answer(f"🚀 Поднято: {', '.join(raised)[:140]}", show_alert=True)
                else:
                    msg = skipped[0] if skipped else "Таймер FunPay ещё не прошёл"
                    await callback.answer(f"⏳ Пока рано: {msg[:150]}", show_alert=True)
                await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                return
            if action == "report":
                await self._safe_edit(callback, self.bridge.format_daily_report(hours=24), self._build_report_keyboard())
                await callback.answer()
                return
            if action == "teach":
                await self._safe_edit(
                    callback,
                    "🎓 <b>Обучение ИИ под ваш магазин</b> <code>[TEACH_PROMPT]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение с любым правилом или напишите:\n"
                    "<code>/teach В наличии только сервер для первоходов</code></blockquote>",
                    self._build_teach_keyboard(),
                )
                await callback.answer()
                return
            if action == "rules":
                await self._safe_edit(callback, self._format_rules_text(), self._build_rules_keyboard())
                await callback.answer()
                return
            if action == "sync_lots":
                cnt, changes = await self.bridge.sync_lots()
                note = f"Изучено лотов: {cnt}" + (f" (изменений: {len(changes)})" if changes else "")
                await callback.answer(note, show_alert=True)
                await self._safe_edit(callback, self.bridge.format_learned_lots(), self._build_lots_keyboard())
                return
            if action == "memories":
                buyers = [
                    b for b in self.assistant.store.list_recent_buyers(10)
                    if b["buyer_key"].startswith("fp_")
                ]
                back_kb = InlineKeyboardMarkup(
                    inline_keyboard=[[
                        InlineKeyboardButton(text="⬅️ В пульт FunPay", callback_data="nav:fp"),
                        InlineKeyboardButton(text="🏠 Меню", callback_data="nav:home"),
                    ]]
                )
                if not buyers:
                    await self._safe_edit(
                        callback,
                        "👥 <b>Память покупателей FunPay</b>\n\n<i>Пока диалогов с покупателями на FunPay не сохранено.</i>",
                        back_kb,
                    )
                    await callback.answer()
                    return
                lines = ["👥 <b>Недавние покупатели FunPay и их память:</b>\n<blockquote>"]
                for b in buyers[:6]:
                    mems = self.assistant.store.list_memories(scope="buyer", buyer_key=b["buyer_key"])
                    uname = html.escape(b["username"] or b["buyer_key"])
                    if mems:
                        summary = "; ".join(f"{m.fact_key}: {m.content}" for m in mems[:4])
                        lines.append(f"• <b>{uname}</b>: {html.escape(summary)}")
                    else:
                        lines.append(f"• <b>{uname}</b>: (фактов пока нет)")
                lines.append("</blockquote>")
                await self._safe_edit(callback, "\n".join(lines)[:4000], back_kb)
                await callback.answer()
                return

        if data.startswith("chat_ai_off:") or data.startswith("chat_ai_on:"):
            if not self.bridge:
                await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                return
            if not self.bridge.is_admin(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            action_key, chat_id = data.split(":", 1)
            mute = action_key == "chat_ai_off"
            self.bridge.set_chat_takeover(chat_id, mute)
            next_rows = (
                [
                    [InlineKeyboardButton(text="🤖 Вернуть ИИ в этот чат", callback_data=f"chat_ai_on:{chat_id}")],
                    [InlineKeyboardButton(text="⚡ Быстрые шаблоны", callback_data=f"tpl_menu:{chat_id}")],
                ]
                if mute
                else [[
                    InlineKeyboardButton(text="🤫 Остановить ИИ тут", callback_data=f"chat_ai_off:{chat_id}"),
                    InlineKeyboardButton(text="⚡ Шаблоны", callback_data=f"tpl_menu:{chat_id}"),
                ]]
            )
            try:
                await callback.message.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=next_rows)
                )
            except TelegramBadRequest:
                pass
            await callback.answer(
                "🛑 ИИ остановлен в этом чате" if mute else "🤖 ИИ снова отвечает в этом чате"
            )
            return

        if data.startswith("tpl_menu:") or data.startswith("tpl_back:") or data.startswith("tpl_send:"):
            if not self.bridge:
                await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                return
            if not self.bridge.is_admin(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            parts = data.split(":")
            if parts[0] == "tpl_menu":
                chat_id = parts[1]
                tpl_rows = [
                    [InlineKeyboardButton(text=title, callback_data=f"tpl_send:{key}:{chat_id}")]
                    for key, (title, _) in QUICK_TEMPLATES.items()
                ]
                tpl_rows.append([InlineKeyboardButton(text="⬅️ Свернуть шаблоны", callback_data=f"tpl_back:{chat_id}")])
                try:
                    await callback.message.edit_reply_markup(
                        reply_markup=InlineKeyboardMarkup(inline_keyboard=tpl_rows)
                    )
                except TelegramBadRequest:
                    pass
                await callback.answer()
                return
            if parts[0] == "tpl_back":
                chat_id = parts[1]
                muted = self.bridge.get_chat_takeover_remaining(chat_id) > 0
                rows = (
                    [
                        [InlineKeyboardButton(text="🤖 Вернуть ИИ в этот чат", callback_data=f"chat_ai_on:{chat_id}")],
                        [InlineKeyboardButton(text="⚡ Быстрые шаблоны", callback_data=f"tpl_menu:{chat_id}")],
                    ]
                    if muted
                    else [[
                        InlineKeyboardButton(text="🤫 Остановить ИИ тут", callback_data=f"chat_ai_off:{chat_id}"),
                        InlineKeyboardButton(text="⚡ Шаблоны", callback_data=f"tpl_menu:{chat_id}"),
                    ]]
                )
                try:
                    await callback.message.edit_reply_markup(
                        reply_markup=InlineKeyboardMarkup(inline_keyboard=rows)
                    )
                except TelegramBadRequest:
                    pass
                await callback.answer()
                return
            if parts[0] == "tpl_send" and len(parts) >= 3:
                tpl_key, chat_id = parts[1], parts[2]
                tpl = QUICK_TEMPLATES.get(tpl_key)
                if not tpl:
                    await callback.answer("Шаблон не найден")
                    return
                sent_text = await self.bridge.send_manual_reply(chat_id, tpl[1])
                await callback.answer("✅ Отправлено в FunPay (ИИ остановлен в этом чате)", show_alert=True)
                resume_rows = [
                    [InlineKeyboardButton(text="🤖 Вернуть ИИ в этот чат", callback_data=f"chat_ai_on:{chat_id}")],
                    [InlineKeyboardButton(text="⚡ Быстрые шаблоны", callback_data=f"tpl_menu:{chat_id}")],
                ]
                try:
                    await callback.message.edit_reply_markup(
                        reply_markup=InlineKeyboardMarkup(inline_keyboard=resume_rows)
                    )
                except TelegramBadRequest:
                    pass
                logger.info("Sent quick template '%s' to FunPay chat %s: %s", tpl_key, chat_id, sent_text)
                return

        if data.startswith("stock"):
            if not self.bridge:
                await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                return
            if not self.bridge.is_admin(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            if data.startswith("stock:list:"):
                raw_p = data.split(":", 2)[2]
                page = int(raw_p) if raw_p.isdigit() else 0
                text, kb = self._render_stock_list(page)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data == "stock_check":
                low = await self.bridge.check_and_notify_low_stock(threshold=2)
                if not low:
                    await callback.answer("✅ Все автовыдачи заполнены (>2 шт. в каждом лоте)!", show_alert=True)
                else:
                    await callback.answer(f"⚠️ Найдено {len(low)} лот(ов) с низким остатком!", show_alert=True)
                return
            if data.startswith("stock_lot:"):
                _, sub_s, oid_s = data.split(":", 2)
                info = await self.bridge.get_offer_stock(int(sub_s), int(oid_s))
                text, kb = self._render_stock_lot_view(info)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("stock_tgl_ad:"):
                _, sub_s, oid_s = data.split(":", 2)
                info = await self.bridge.toggle_offer_autodelivery(int(sub_s), int(oid_s))
                text, kb = self._render_stock_lot_view(info)
                await self._safe_edit(callback, text, kb)
                await callback.answer("Автовыдача ВКЛ" if info.auto_delivery else "Автовыдача ВЫКЛ")
                return
            if data.startswith("stock_tgl_act:"):
                _, sub_s, oid_s = data.split(":", 2)
                info = await self.bridge.toggle_offer_active(int(sub_s), int(oid_s))
                text, kb = self._render_stock_lot_view(info)
                await self._safe_edit(callback, text, kb)
                await callback.answer("Лот показан" if info.active else "Лот скрыт")
                return
            if data.startswith("stock_tgl_inf:"):
                _, sub_s, oid_s = data.split(":", 2)
                oid, sub_i = int(oid_s), int(sub_s)
                enabled = self.bridge.set_infinite_stock(oid, not self.bridge.is_infinite_stock(oid))
                info = await self.bridge.auto_refill_offer_if_needed(sub_i, oid) if enabled else await self.bridge.get_offer_stock(sub_i, oid)
                if info is None:
                    info = await self.bridge.get_offer_stock(sub_i, oid)
                text, kb = self._render_stock_lot_view(info)
                await self._safe_edit(callback, text, kb)
                await callback.answer("♾ Бесконечный склад ВКЛ" if enabled else "♾ Бесконечный склад ВЫКЛ")
                return
            if data.startswith("stock_add:"):
                _, sub_s, oid_s = data.split(":", 2)
                back_kb = InlineKeyboardMarkup(
                    inline_keyboard=[[
                        InlineKeyboardButton(text="⬅️ Назад к лоту", callback_data=f"stock_lot:{sub_s}:{oid_s}")
                    ]]
                )
                await self._safe_edit(
                    callback,
                    f"➕ <b>Пополнение склада автовыдачи</b> <code>[STOCK_ADD#{sub_s}#{oid_s}]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение списком товаров.\n"
                    "Каждая строка = 1 штука товара (ключ, ссылка или <code>логин:пароль</code>).\n"
                    "Можно скинуть сразу пачку из 10–100 строк!</blockquote>",
                    back_kb,
                )
                await callback.answer()
                return
            if data.startswith("stock_msg:"):
                _, sub_s, oid_s = data.split(":", 2)
                current = self.bridge.get_lot_post_message(int(oid_s))
                cur_txt = html.escape(current[:300]) if current else "<i>(пока не задана)</i>"
                back_kb = InlineKeyboardMarkup(
                    inline_keyboard=[[
                        InlineKeyboardButton(text="⬅️ Назад к лоту", callback_data=f"stock_lot:{sub_s}:{oid_s}")
                    ]]
                )
                await self._safe_edit(
                    callback,
                    f"📝 <b>Авто-инструкция после покупки</b> <code>[LOT_POSTMSG#{oid_s}#{sub_s}]</code>\n\n"
                    f"<b>Сейчас:</b> {cur_txt}\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение текстом инструкции, "
                    "которую бот сам отправит покупателю сразу после оплаты этого лота.\n"
                    "Чтобы удалить инструкцию — ответьте словом <code>удалить</code>.</blockquote>",
                    back_kb,
                )
                await callback.answer()
                return

        if data.startswith("vip"):
            if not self.bridge:
                await callback.answer("FunPay-модуль сейчас не запущен", show_alert=True)
                return
            if not self.bridge.is_admin(uid):
                await callback.answer("Только для владельца (/admin)", show_alert=True)
                return
            vip = self.bridge.vip

            if data == "vip:noop":
                await callback.answer()
                return
            if data == "vip:home":
                cookie = vip.get_cookie()
                twin_line = None
                if cookie:
                    me = await vip.client.get_authenticated_user(cookie)
                    twin_line = f"🟢 @{html.escape(me.username)} (id={me.user_id})" if me else "🔴 Cookie устарел — обновите!"
                text, kb = self._render_vip_home(twin_line=twin_line)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data == "vip:toggle_bonus":
                cur = vip.get_review_bonus_hours()
                nxt = 2.0 if cur == 1.0 else (0.0 if cur >= 2.0 else 1.0)
                vip.set_review_bonus_hours(nxt)
                text, kb = self._render_vip_home()
                await self._safe_edit(callback, text, kb)
                await callback.answer(f"Бонус за отзыв: +{format_duration_human(nxt)}" if nxt > 0 else "Бонус за отзыв ВЫКЛ")
                return
            if data == "vip:toggle_rotate":
                new_val = not vip.get_auto_rotate_hourly_links()
                vip.set_auto_rotate_hourly_links(new_val)
                text, kb = self._render_vip_home()
                await self._safe_edit(callback, text, kb)
                await callback.answer("Авто-сброс часовых ссылок ВКЛ" if new_val else "Авто-сброс ссылок ВЫКЛ")
                return
            if data == "vip:test_prompt":
                back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:home")]])
                await self._safe_edit(
                    callback,
                    "🧪 <b>Проверка реальной выдачи Roblox</b> <code>[VIP_TEST_NICK]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение любым тестовым ником Roblox "
                    "(например, вашей основой), и бот прямо сейчас проверит поиск аккаунта и добавление в друзья!</blockquote>",
                    back_kb,
                )
                await callback.answer()
                return
            if data.startswith("vip:test_kick:"):
                tid = int(data.split(":", 2)[2])
                cookie = vip.get_cookie()
                res = await vip.client.revoke_friend(cookie, tid)
                await callback.answer(
                    f"{'✅ ' if res.ok else '⚠️ '}{res.detail[:150]}",
                    show_alert=True,
                )
                return
            if data == "vip:cookie_prompt":
                back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:home")]])
                await self._safe_edit(
                    callback,
                    "🍪 <b>Подключение Roblox (твинк-аккаунта)</b> <code>[VIP_COOKIE]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение вашим <code>.ROBLOSECURITY</code> cookie "
                    "(желательно от <b>отдельного твинка</b> под VIP-сервера).\n"
                    "Чтобы удалить cookie — ответьте словом <code>удалить</code>.</blockquote>\n"
                    "⚠️ Сообщение после сохранения лучше удалить из чата Telegram ради безопасности.",
                    back_kb,
                )
                await callback.answer()
                return
            if data == "vip:toggle_rotate":
                new_state = not vip.get_auto_rotate_hourly_links()
                vip.set_auto_rotate_hourly_links(new_state)
                text, kb = self._render_vip_home()
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    "🔄 Авто-регенерация ссылок после истечения: ВКЛ"
                    if new_state
                    else "⏹ Авто-регенерация ссылок: ВЫКЛ",
                    show_alert=True,
                )
                return
            if data == "vip:all_link":
                s_cnt, r_cnt = vip.migrate_all_to_link_mode(force=True)
                text, kb = self._render_vip_home()
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    f"🔗 Переведено на Ссылки: серверов={s_cnt}, лотов={r_cnt}!"
                    if (s_cnt or r_cnt)
                    else "✅ Все серверы и лоты уже работают по ссылкам!",
                    show_alert=True,
                )
                return
            if data == "vip:enable_friends_all":
                if not vip.get_cookie():
                    await callback.answer("Сначала подключите .ROBLOSECURITY cookie!", show_alert=True)
                    return
                await callback.answer("⏳ Включаю Friends Allowed на всех серверах...")
                stats = await vip.enable_friends_allowed_everywhere()
                if stats["total"] == 0:
                    msg_err = (
                        f"❌ Не нашёл активных VIP-серверов через API ({stats.get('diag') or 'пусто'}).\n\n"
                        "Если Roblox скрывает список с сервера в Германии — используй браузерный скрипт, который я дал в чате!"
                    )
                    await self._safe_edit(
                        callback,
                        msg_err,
                        InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:home")]]),
                    )
                    return
                err_txt = ("\n\n⚠️ Ошибки:\n• " + "\n• ".join(html.escape(e) for e in stats["errors"])) if stats["errors"] else ""
                cap_hint = (
                    "\n\n🛡 <i>Roblox попросил капчу на части запросов с IP сервера — добей остаток через браузерную консоль!</i>"
                    if stats["captcha"]
                    else ""
                )
                report = (
                    "👥 <b>Массовое включение Friends Allowed</b>\n\n"
                    f"🔎 Найдено серверов: <b>{stats['total']}</b>\n"
                    f"✅ Включено сейчас: <b>{stats['enabled']}</b>\n"
                    f"🟢 Уже было ВКЛ: <b>{stats['already']}</b>\n"
                    f"⚠️ Ошибок / капча: <b>{stats['failed']}</b>"
                    f"{err_txt}{cap_hint}"
                )
                await self._safe_edit(
                    callback,
                    report,
                    InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ К VIP-панели", callback_data="vip:home")]]),
                )
                return
            if data == "vip:discover":
                cookie = vip.get_cookie()
                if not cookie:
                    await callback.answer("Сначала подключите .ROBLOSECURITY cookie!", show_alert=True)
                    return
                found, diag = await vip.client.list_my_private_servers(cookie)
                if not found:
                    await callback.answer(
                        f"Roblox не вернул серверы ({diag[:70]}). Жмите «⚡ Создать из VIP-лотов FunPay» в Серверах!",
                        show_alert=True,
                    )
                    return
                imported = 0
                existing_by_name = {s.name.strip().lower(): s for s in self.assistant.store.list_vip_servers()}
                for item in found:
                    existing = (
                        self.assistant.store.get_vip_server_by_roblox_id(item.vip_server_id)
                        or existing_by_name.get(item.name.strip().lower())
                    )
                    if existing is None:
                        self.assistant.store.create_or_update_vip_server(
                            name=item.name,
                            invite_link=item.invite_link,
                            vip_server_id=item.vip_server_id,
                            universe_id=item.universe_id,
                            access_mode="link",
                            notes=item.game_name,
                        )
                        imported += 1
                    else:
                        new_name = item.name if (item.name and item.name.lower() not in {"vip", "vip server", "private server"}) else existing.name
                        self.assistant.store.create_or_update_vip_server(
                            server_id=existing.id,
                            name=new_name,
                            invite_link=item.invite_link or existing.invite_link,
                            vip_server_id=item.vip_server_id,
                            universe_id=item.universe_id or existing.universe_id,
                            access_mode=existing.access_mode or "link",
                            notes=item.game_name or existing.notes,
                        )
                text, kb = self._render_vip_servers()
                await self._safe_edit(callback, text, kb)
                await callback.answer(f"Найдено: {len(found)}, добавлено новых: {imported}", show_alert=True)
                return
            if data == "vip:sync_from_lots":
                lots_idx = load_lots_index(self.assistant.store)
                created_cnt, bound_cnt = vip.sync_servers_from_lots_index(lots_idx)
                text, kb = self._render_vip_rules()
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    f"⚡ Создано серверов: {created_cnt}, привязано лотов: {bound_cnt}!"
                    if (created_cnt or bound_cnt)
                    else "Сначала нажмите «🛒 Магазин FunPay → 📦 Лоты → 🔄 Переизучить»!",
                    show_alert=True,
                )
                return
            if data == "vip:servers":
                text, kb = self._render_vip_servers()
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data == "vip:add_srv_prompt":
                back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ К серверам", callback_data="vip:servers")]])
                await self._safe_edit(
                    callback,
                    "➕ <b>Добавление VIP-сервера Roblox</b> <code>[VIP_ADD_SERVER]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение в формате:\n"
                    "<code>Название | https://www.roblox.com/share?code=...</code>\n\n"
                    "Можно также дописать режим и Roblox VIP Server ID:\n"
                    "<code>Blox Fruits | https://www.roblox.com/share?code=... | friend | 12345678</code></blockquote>",
                    back_kb,
                )
                await callback.answer()
                return
            if data.startswith("vip:srv:"):
                sid = int(data.split(":", 2)[2])
                text, kb = self._render_vip_server_detail(sid)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:srv_mode:"):
                _, _, sid_s, new_mode = data.split(":", 3)
                sid = int(sid_s)
                srv = self.assistant.store.get_vip_server(sid)
                if srv is not None:
                    self.assistant.store.create_or_update_vip_server(
                        server_id=srv.id,
                        name=srv.name,
                        invite_link=srv.invite_link,
                        vip_server_id=srv.vip_server_id,
                        universe_id=srv.universe_id,
                        access_mode=new_mode,
                        max_slots=srv.max_slots,
                        notes=srv.notes,
                    )
                text, kb = self._render_vip_server_detail(sid)
                await self._safe_edit(callback, text, kb)
                await callback.answer(f"Режим изменён на {new_mode}")
                return
            if data.startswith("vip:edit_link:"):
                sid = int(data.split(":", 2)[2])
                back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data=f"vip:srv:{sid}")]])
                await self._safe_edit(
                    callback,
                    f"🔗 <b>Обновить ссылку / ID сервера</b> <code>[VIP_EDIT_LINK#{sid}]</code>\n\n"
                    "<blockquote>Сделайте <b>Reply (Ответить)</b> на это сообщение новой VIP-ссылкой "
                    "(или <code>ссылка | vip_server_id</code>).</blockquote>",
                    back_kb,
                )
                await callback.answer()
                return
            if data.startswith("vip:del_srv:"):
                sid = int(data.split(":", 2)[2])
                self.assistant.store.delete_vip_server(sid)
                text, kb = self._render_vip_servers()
                await self._safe_edit(callback, text, kb)
                await callback.answer("Сервер удалён")
                return
            if data == "vip:rules":
                text, kb = self._render_vip_rules()
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data == "vip:autobind":
                lots_idx = load_lots_index(self.assistant.store)
                cnt = vip.auto_bind_offers_from_index(lots_idx)
                text, kb = self._render_vip_rules()
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    f"⚡ Авто-привязано лотов: {cnt}!" if cnt else "Подходящих VIP-лотов пока не найдено (сначала создайте лоты и нажмите «🔄 Изучить сейчас»).",
                    show_alert=True,
                )
                return
            if data.startswith("vip:rule_del:"):
                oid = int(data.split(":", 2)[2])
                self.assistant.store.delete_vip_offer_rule(oid)
                text, kb = self._render_vip_rules()
                await self._safe_edit(callback, text, kb)
                await callback.answer("Привязка удалена")
                return
            if data.startswith("vip:bind_list:"):
                page = int(data.split(":", 2)[2])
                text, kb = self._render_vip_bind_list(page)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:pick_offer:"):
                oid = int(data.split(":", 2)[2])
                text, kb = self._render_vip_pick_server(oid)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:pick_srv:"):
                _, _, oid_s, sid_s = data.split(":", 3)
                text, kb = self._render_vip_pick_duration(int(oid_s), int(sid_s))
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:pick_dur:"):
                _, _, oid_s, sid_s, hrs_s = data.split(":", 4)
                text, kb = self._render_vip_pick_mode(int(oid_s), int(sid_s), hrs_s)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:bind_save:"):
                _, _, oid_s, sid_s, hrs_s, mode = data.split(":", 5)
                oid, sid, hrs = int(oid_s), int(sid_s), float(hrs_s)
                offer_title = ""
                for it in load_lots_index(self.assistant.store):
                    if int(it.get("offer_id", 0)) == oid:
                        offer_title = str(it.get("title") or "")
                        break
                self.assistant.store.set_vip_offer_rule(
                    oid,
                    server_id=sid,
                    duration_hours=hrs,
                    offer_title=offer_title,
                    access_mode=mode,
                )
                text, kb = self._render_vip_rules()
                await self._safe_edit(callback, text, kb)
                await callback.answer("✅ Лот привязан к VIP-серверу!", show_alert=True)
                return
            if data.startswith("vip:rentals:"):
                flt = data.split(":", 2)[2]
                text, kb = self._render_vip_rentals(flt)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:rview:"):
                rid = int(data.split(":", 2)[2])
                text, kb = self._render_vip_rental_detail(rid)
                await self._safe_edit(callback, text, kb)
                await callback.answer()
                return
            if data.startswith("vip:confirm:"):
                rid = int(data.split(":", 2)[2])
                updated, sent = await self.bridge.confirm_vip_rental(rid)
                if updated is None:
                    await callback.answer("Аренда не найдена", show_alert=True)
                    return
                text, kb = self._render_vip_rental_detail(rid)
                await self._safe_edit(callback, text, kb)
                await callback.answer("✅ Таймер запущен" + (" и отправлен клиенту!" if sent else "!"))
                return
            if data.startswith("vip:ext:"):
                _, _, rid_s, hrs_s = data.split(":", 3)
                rid, hrs = int(rid_s), float(hrs_s)
                updated = await self.bridge.extend_vip_rental_admin(rid, hrs)
                if updated is None:
                    await callback.answer("Аренда не найдена", show_alert=True)
                    return
                text, kb = self._render_vip_rental_detail(rid)
                await self._safe_edit(callback, text, kb)
                await callback.answer(f"Продлено на +{format_duration_human(hrs)}")
                return
            if data.startswith("vip:revoke:"):
                rid = int(data.split(":", 2)[2])
                updated, ok, detail = await self.bridge.revoke_vip_rental_admin(rid)
                if updated is None:
                    await callback.answer("Аренда не найдена", show_alert=True)
                    return
                text, kb = self._render_vip_rental_detail(rid)
                await self._safe_edit(callback, text, kb)
                await callback.answer(f"{'✅ ' if ok else '⚠️ '}{detail[:150]}", show_alert=True)
                return
            if data.startswith("vip:mark_exp:"):
                rid = int(data.split(":", 2)[2])
                self.assistant.store.update_vip_rental(rid, status="expired", last_error="")
                text, kb = self._render_vip_rental_detail(rid)
                await self._safe_edit(callback, text, kb)
                await callback.answer("Отмечено как завершённое")
                return
            if data.startswith("vip:force_close:"):
                rid = int(data.split(":", 2)[2])
                updated, ok, detail = await self.bridge.force_close_vip_rental(rid)
                if updated is None:
                    await callback.answer("Аренда не найдена", show_alert=True)
                    return
                text, kb = self._render_vip_rentals("active")
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    f"✅ Слот освобождён! ({'кик OK' if ok else detail[:100]})",
                    show_alert=True,
                )
                return
            if data == "vip:clear_stuck":
                closed, kicked = await self.bridge.clear_stuck_vip_rentals()
                text, kb = self._render_vip_rentals("active")
                await self._safe_edit(callback, text, kb)
                await callback.answer(
                    f"🧹 Освобождено зависших: {closed} (кик в Roblox: {kicked})",
                    show_alert=True,
                )
                return
            if data == "vip:remind_confirm":
                await callback.answer("⏳ Проверяю неподтверждённые VIP-заказы...")
                await self._safe_edit(
                    callback,
                    "⏳ <b>Рассылка напоминаний о подтверждении</b>\n\n"
                    "<i>Проверяю заказы на FunPay, где время VIP уже закончилось, но покупатель ещё не нажал «Подтвердить»...</i>",
                    InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="vip:home")]]),
                )
                try:
                    stats = await self.bridge.broadcast_confirm_reminders()
                except Exception as exc:
                    await self._safe_edit(
                        callback,
                        f"❌ Не удалось сделать рассылку: {html.escape(str(exc))}",
                        InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="⬅️ К VIP-панели", callback_data="vip:home")]]),
                    )
                    return
                sent_list = stats["sent"]
                failed_list = stats["failed"]
                sent_txt = (
                    "\n• " + "\n• ".join(html.escape(x) for x in sent_list[:20])
                    if sent_list
                    else "\n<i>Подходящих неподтверждённых заказов пока нет.</i>"
                )
                fail_txt = (
                    "\n\n⚠️ Ошибки отправки:\n• " + "\n• ".join(html.escape(x) for x in failed_list[:10])
                    if failed_list
                    else ""
                )
                report = (
                    "✅ <b>Рассылка просьб подтвердить заказ завершена!</b>\n\n"
                    f"📨 Отправлено: <b>{len(sent_list)}</b>\n"
                    f"⏳ Пропущено (ещё играют / в очереди): <b>{stats['skipped_busy']}</b>\n"
                    f"🔁 Уже напоминали (&lt;12ч): <b>{stats['skipped_reminded']}</b>\n\n"
                    f"<b>Кому написали:</b>{sent_txt}{fail_txt}"
                )
                await self._safe_edit(
                    callback,
                    report,
                    InlineKeyboardMarkup(
                        inline_keyboard=[
                            [InlineKeyboardButton(text="🎮 К VIP-панели", callback_data="vip:home")],
                            [InlineKeyboardButton(text="🛒 Пульт FunPay", callback_data="nav:fp")],
                        ]
                    ),
                )
                return

        await callback.answer()

    async def _send_reply(self, bot: Bot, chat_id: int, text: str) -> None:
        for chunk in _split_telegram_text(text):
            await bot.send_message(chat_id=chat_id, text=chunk, parse_mode=ParseMode.HTML)

    async def _flush_sim_batch(self, bot: Bot, user_id: int) -> None:
        state = self._get_state(user_id)
        delay = state.sim_delay_seconds
        if delay > 0:
            # Show typing indicator periodically while simulating FunPay delay
            elapsed = 0.0
            while elapsed < delay:
                try:
                    await bot.send_chat_action(chat_id=self._sim_batches[user_id].chat_id, action=ChatAction.TYPING)
                except Exception:
                    pass
                step = min(4.0, delay - elapsed)
                await asyncio.sleep(step)
                elapsed += step

        batch = self._sim_batches.pop(user_id, None)
        if not batch or (not batch.messages and not batch.image_urls):
            return

        async with self._get_lock(user_id):
            combined = "\n".join(m for m in batch.messages if m).strip()
            if not combined and not batch.image_urls:
                return

            state = self._get_state(user_id)
            try:
                await bot.send_chat_action(chat_id=batch.chat_id, action=ChatAction.TYPING)
                outcome = await self.assistant.handle_buyer_message(
                    buyer_key=f"tg_sim:{user_id}",
                    chat_id=str(batch.chat_id),
                    buyer_name=batch.username,
                    user_text=combined,
                    buyer_user_id=user_id,
                    model_override=state.model,
                    image_data_urls=batch.image_urls[:3] or None,
                )
            except Exception as exc:
                logger.exception("Telegram FunPay-sim error for user %s: %s", user_id, exc)
                await bot.send_message(batch.chat_id, f"⚠️ Ошибка модели: {exc}")
                return

            parts = [f"🤖 <b>[AI-ассистент]</b>\n{html.escape(outcome.reply_text)}"]
            if state.show_thinking:
                if outcome.reasoning:
                    short_thought = outcome.reasoning[:450] + ("..." if len(outcome.reasoning) > 450 else "")
                    parts.append(f"💭 <i>Мысли: {html.escape(short_thought)}</i>")
                if outcome.memory_updates:
                    mem_txt = "\n".join(f"• {html.escape(u)}" for u in outcome.memory_updates)
                    parts.append(f"🧠 <b>Память обновилась:</b>\n{mem_txt}")

            await self._send_reply(bot, batch.chat_id, "\n\n".join(parts))

    async def _handle_free_mode(
        self,
        message: Message,
        bot: Bot,
        user_id: int,
        text: str,
        image_data_urls: list[str] | None = None,
    ) -> None:
        state = self._get_state(user_id)
        chat_key = f"tg_mode:{state.mode}:{user_id}"
        effective_text = text.strip() or "Разбери изображение/скриншот и помоги по делу."

        async with self._get_lock(user_id):
            await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
            self.assistant.store.add_message(
                buyer_key=chat_key,
                chat_id=str(message.chat.id),
                role="user",
                text=f"[Скриншот] {effective_text}" if image_data_urls else effective_text,
                sender_name=message.from_user.first_name if message.from_user else "",
            )
            history = self.assistant.store.get_recent_messages(
                chat_key,
                limit=self.settings.short_term_history_limit,
            )

            sys_prompt = MODE_INFO.get(state.mode, MODE_INFO["gpt"])[1]
            if state.mode == "custom" and state.custom_prompt.strip():
                sys_prompt = state.custom_prompt.strip()

            messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
            history_items = history[:-1] if (image_data_urls and history) else history
            for item in history_items:
                messages.append({"role": item.role, "content": item.text})
            if image_data_urls:
                parts: list[dict[str, Any]] = [{"type": "text", "text": effective_text}]
                for url in image_data_urls[:3]:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                messages.append({"role": "user", "content": parts})

            model_chain = tuple(dict.fromkeys((state.model, *self.settings.model_chain)))
            try:
                resp = await self.assistant.ai.complete(messages, models=model_chain)
            except Exception as exc:
                await message.answer(f"⚠️ Ошибка нейросети: {exc}")
                return

            self.assistant.store.add_message(
                buyer_key=chat_key,
                chat_id=str(message.chat.id),
                role="assistant",
                text=resp.text,
                sender_name="AI",
            )

            body = html.escape(resp.text)
            if state.show_thinking and resp.reasoning:
                short_thought = resp.reasoning[:450] + ("..." if len(resp.reasoning) > 450 else "")
                body += f"\n\n💭 <i>Мысли: {html.escape(short_thought)}</i>"
            await self._send_reply(bot, message.chat.id, body)

    async def _try_forward_admin_reply(self, message: Message) -> bool:
        """Handle admin Reply to `[TEACH_PROMPT]` (save rule) or `[FP#<chat_id>]` (reply on FunPay)."""
        reply_msg = getattr(message, "reply_to_message", None)
        if not message.from_user or not reply_msg or not message.text:
            return False
        source_text = reply_msg.text or reply_msg.caption or ""
        if "[TEACH_PROMPT]" in source_text and self._can_teach(message.from_user.id):
            rec = self._save_owner_rule(message.text)
            await message.answer(
                f"✅ <b>Обучил! Сохранено правило #{rec.id}:</b>\n{html.escape(rec.content)}",
                parse_mode=ParseMode.HTML,
            )
            return True

        if not self.bridge or not self.bridge.is_admin(message.from_user.id):
            return False

        stock_match = _STOCK_ADD_TAG_RE.search(source_text)
        if stock_match:
            sub_id, offer_id = int(stock_match.group(1)), int(stock_match.group(2))
            try:
                added_cnt, info = await self.bridge.add_offer_stock(sub_id, offer_id, message.text)
                text, kb = self._render_stock_lot_view(info)
                await message.answer(
                    f"✅ <b>Загрузил +{added_cnt} шт. в автовыдачу!</b>\n\n{text}",
                    reply_markup=kb,
                    parse_mode=ParseMode.HTML,
                )
            except Exception as exc:
                await message.answer(f"❌ Не удалось пополнить склад лота #{offer_id}: {exc}")
            return True

        post_match = _LOT_POSTMSG_TAG_RE.search(source_text)
        if post_match:
            offer_id, sub_id = int(post_match.group(1)), int(post_match.group(2))
            val = "" if message.text.strip().lower() in {"удалить", "очистить", "del", "clear"} else message.text.strip()
            self.bridge.set_lot_post_message(offer_id, val)
            back_kb = InlineKeyboardMarkup(
                inline_keyboard=[[
                    InlineKeyboardButton(text="📦 Открыть лот", callback_data=f"stock_lot:{sub_id}:{offer_id}")
                ]]
            )
            status_line = "🗑 Инструкция очищена." if not val else f"✅ <b>Сохранил авто-инструкцию для лота #{offer_id}!</b>"
            await message.answer(status_line, reply_markup=back_kb, parse_mode=ParseMode.HTML)
            return True

        if _VIP_TEST_NICK_TAG_RE.search(source_text):
            cookie = self.bridge.vip.get_cookie()
            back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="🎮 Панель VIP", callback_data="vip:home")]])
            if not cookie:
                await message.answer("⚠️ Сначала подключите Roblox Cookie в /vip!", reply_markup=back_kb)
                return True
            user = await self.bridge.vip.client.resolve_from_message(message.text)
            if user is None:
                await message.answer(
                    f"❌ Игрок <code>{html.escape(message.text.strip())}</code> не найден в Roblox.",
                    reply_markup=back_kb,
                    parse_mode=ParseMode.HTML,
                )
                return True
            res = await self.bridge.vip.client.grant_friend(cookie, user.user_id)
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="⛔ Проверить кик (block+unfriend)", callback_data=f"vip:test_kick:{user.user_id}")],
                    [InlineKeyboardButton(text="🎮 Панель VIP", callback_data="vip:home")],
                ]
            )
            status_badge = "✅ УСПЕХ" if res.ok else ("🚨 КАПЧА / РУЧНОЕ" if res.captcha_required else "⚠️ НУЖНО ВРУЧНУЮ")
            await message.answer(
                f"🧪 <b>Результат живой проверки выдачи:</b> {status_badge}\n"
                f"Игрок: <b>{html.escape(user.username)}</b> (<code>{user.user_id}</code>)\n"
                f"Ответ Roblox: {html.escape(res.detail)}",
                reply_markup=kb,
                parse_mode=ParseMode.HTML,
            )
            return True

        if _VIP_COOKIE_TAG_RE.search(source_text):
            raw_ck = message.text.strip()
            back_kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="🎮 Панель VIP", callback_data="vip:home")]])
            if raw_ck.lower() in {"удалить", "очистить", "del", "clear"}:
                self.bridge.vip.set_cookie("")
                await message.answer("🗑 Roblox cookie удалён.", reply_markup=back_kb)
                return True
            me = await self.bridge.vip.client.get_authenticated_user(raw_ck)
            if me is None:
                await message.answer(
                    "❌ Не удалось войти по этому cookie в Roblox. Проверьте, что скопировали значение <code>.ROBLOSECURITY</code> целиком.",
                    reply_markup=back_kb,
                    parse_mode=ParseMode.HTML,
                )
                return True
            self.bridge.vip.set_cookie(raw_ck)
            await message.answer(
                f"✅ <b>Подключён Roblox-аккаунт @{html.escape(me.username)}</b> (<code>{me.user_id}</code>)!\n"
                f"<i>Совет: удалите ваше прошлое сообщение с cookie из чата ради безопасности.</i>",
                reply_markup=back_kb,
                parse_mode=ParseMode.HTML,
            )
            return True

        if _VIP_ADD_SERVER_TAG_RE.search(source_text):
            lines_raw = [ln.strip() for ln in message.text.splitlines() if ln.strip()]
            created = []
            for line in lines_raw:
                parts = [p.strip() for p in line.split("|")]
                name = ""
                link = ""
                mode = "link"
                vip_srv_id: int | None = None
                if len(parts) >= 2:
                    name = parts[0]
                    link = parts[1]
                    if len(parts) >= 3 and parts[2].lower() in {"link", "friend", "whitelist"}:
                        mode = parts[2].lower()
                    if len(parts) >= 4 and parts[3].isdigit():
                        vip_srv_id = int(parts[3])
                else:
                    url_m = re.search(r"https?://\S+", line)
                    if url_m:
                        link = url_m.group(0).strip()
                        name = line.replace(link, "").strip() or "VIP Сервер"
                    else:
                        name = line
                srv = self.assistant.store.create_or_update_vip_server(
                    name=name or "VIP Сервер",
                    invite_link=link,
                    vip_server_id=vip_srv_id,
                    access_mode=mode,
                )
                created.append(srv)

            if len(created) == 1:
                text, kb = self._render_vip_server_detail(created[0].id)
                await message.answer(f"✅ <b>VIP-сервер добавлен!</b>\n\n{text}", reply_markup=kb, parse_mode=ParseMode.HTML)
            else:
                text, kb = self._render_vip_servers()
                await message.answer(
                    f"✅ <b>Массово добавлено серверов: {len(created)} шт.!</b>\n\n{text}",
                    reply_markup=kb,
                    parse_mode=ParseMode.HTML,
                )
            return True

        edit_link_match = _VIP_EDIT_LINK_TAG_RE.search(source_text)
        if edit_link_match:
            sid = int(edit_link_match.group(1))
            srv = self.assistant.store.get_vip_server(sid)
            if srv is None:
                await message.answer("❌ Сервер не найден.")
                return True
            parts = [p.strip() for p in message.text.strip().split("|")]
            new_link = parts[0] if parts else srv.invite_link
            new_vid = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else srv.vip_server_id
            self.assistant.store.create_or_update_vip_server(
                server_id=srv.id,
                name=srv.name,
                invite_link=new_link,
                vip_server_id=new_vid,
                universe_id=srv.universe_id,
                access_mode=srv.access_mode,
                max_slots=srv.max_slots,
                notes=srv.notes,
            )
            text, kb = self._render_vip_server_detail(srv.id)
            await message.answer(f"✅ <b>Обновлено!</b>\n\n{text}", reply_markup=kb, parse_mode=ParseMode.HTML)
            return True

        match = _FP_CHAT_TAG_RE.search(source_text)
        if not match:
            return False

        fp_chat_id = match.group(1)
        try:
            sent_text = await self.bridge.send_manual_reply(fp_chat_id, message.text)
            resume_kb = InlineKeyboardMarkup(
                inline_keyboard=[[
                    InlineKeyboardButton(
                        text="🤖 Вернуть ИИ в этот чат",
                        callback_data=f"chat_ai_on:{fp_chat_id}",
                    )
                ]]
            )
            await message.answer(
                f"✅ Отправлено в FunPay чат <code>#{html.escape(fp_chat_id)}</code> "
                f"(🛑 ИИ остановлен в этом чате):\n{html.escape(sent_text)}",
                reply_markup=resume_kb,
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            await message.answer(f"❌ Не удалось отправить в FunPay: {exc}")
        return True

    async def _try_handle_quick_button(self, message: Message) -> bool:
        """Dispatch persistent bottom reply-keyboard buttons without sending them to the AI."""
        text = (message.text or "").strip()
        if text == "🏠 Меню" and message.from_user:
            name = message.from_user.first_name or message.from_user.username or "друг"
            await message.answer(
                self._format_home_text(message.from_user.id, name),
                reply_markup=self._build_home_keyboard(),
                parse_mode=ParseMode.HTML,
            )
            return True
        if text == "🛒 Пульт FunPay":
            await self.cmd_fp(message)
            return True
        if text == "🎮 VIP Roblox":
            await self.cmd_vip(message)
            return True
        if text == "🤖 ИИ и правила":
            await message.answer(
                self._format_ai_hub_text(message.from_user.id),  # type: ignore[union-attr]
                reply_markup=self._build_ai_hub_keyboard(message.from_user.id),  # type: ignore[union-attr]
                parse_mode=ParseMode.HTML,
            )
            return True
        if text == "📦 Лоты и таймер":
            await self.cmd_lots(message)
            return True
        if text == "🎭 Режимы ИИ":
            await self.cmd_mode(message)
            return True
        if text == "🎓 Обучить ИИ":
            await self.cmd_teach(message, CommandObject(prefix="/", command="teach", args=""))
            return True
        if text == "📜 Правила":
            await self.cmd_rules(message)
            return True
        if text == "📊 Отчёт 24ч":
            await self.cmd_report(message)
            return True
        if text in ("⚙️ Статус", "⚙️ Статус и модель"):
            await self.cmd_status(message)
            return True
        return False

    def _enqueue_sim(self, message: Message, bot: Bot, uid: int, text: str, image_url: str | None = None) -> None:
        username = message.from_user.first_name or message.from_user.username or f"TG_{uid}"  # type: ignore[union-attr]
        batch = self._sim_batches.get(uid)
        if batch is None:
            batch = _SimBatch(chat_id=message.chat.id, user_id=uid, username=username)
            self._sim_batches[uid] = batch
        elif batch.timer_task and not batch.timer_task.done():
            batch.timer_task.cancel()

        if text:
            batch.messages.append(text)
        if image_url:
            batch.image_urls.append(image_url)
        batch.timer_task = asyncio.create_task(self._flush_sim_batch(bot, uid))

    async def on_text_message(self, message: Message, bot: Bot) -> None:
        if not message.from_user or not message.text:
            return
        text = message.text.strip()
        if not text:
            return

        if await self._try_forward_admin_reply(message):
            return

        if await self._try_handle_quick_button(message):
            return

        uid = message.from_user.id
        state = self._get_state(uid)
        if state.mode != "funpay":
            await self._handle_free_mode(message, bot, uid, text)
            return

        self._enqueue_sim(message, bot, uid, text)

    async def on_photo_message(self, message: Message, bot: Bot) -> None:
        if not message.from_user or not message.photo:
            return
        uid = message.from_user.id
        caption = (message.caption or "").strip()

        largest = message.photo[-1]
        buf = io.BytesIO()
        await bot.download(largest, destination=buf)
        data_url, _ = bytes_to_data_url(buf.getvalue(), "image/jpeg")

        state = self._get_state(uid)
        if state.mode != "funpay":
            await self._handle_free_mode(message, bot, uid, caption, image_data_urls=[data_url])
            return

        self._enqueue_sim(message, bot, uid, caption, image_url=data_url)

    def build_dispatcher(self) -> Dispatcher:
        router = Router(name="tg_assistant_router")
        router.message.register(self.cmd_start, Command("start"))
        router.message.register(self.cmd_mode, Command("mode"))
        router.message.register(self.cmd_model, Command("model"))
        router.message.register(self.cmd_sysprompt, Command("sysprompt"))
        router.message.register(self.cmd_thinking, Command("thinking"))
        router.message.register(self.cmd_status, Command("status"))
        router.message.register(self.cmd_memory, Command("memory"))
        router.message.register(self.cmd_reset, Command("reset"))
        router.message.register(self.cmd_admin, Command("admin"))
        router.message.register(self.cmd_fp, Command("fp"))
        router.message.register(self.cmd_stock, Command("stock"))
        router.message.register(self.cmd_vip, Command("vip"))
        router.message.register(self.cmd_lots, Command("lots"))
        router.message.register(self.cmd_raise, Command("raise"))
        router.message.register(self.cmd_report, Command("report"))
        router.message.register(self.cmd_teach, Command("teach"))
        router.message.register(self.cmd_rules, Command("rules"))
        router.message.register(self.cmd_delrule, Command("delrule"))
        router.callback_query.register(self.on_callback)
        router.message.register(self.on_photo_message, F.photo)
        router.message.register(self.on_text_message, F.text)

        dp = Dispatcher()
        dp.include_router(router)
        return dp

    async def run(self) -> None:
        if not self.settings.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")
        bot = Bot(token=self.settings.telegram_bot_token)
        dp = self.build_dispatcher()
        try:
            me = await bot.get_me()
            await bot.delete_webhook(drop_pending_updates=False)
            await bot.set_my_commands([
                BotCommand(command="start", description="🏠 Главное меню"),
                BotCommand(command="fp", description="🛒 Магазин FunPay"),
                BotCommand(command="vip", description="🎮 VIP-серверы Roblox"),
                BotCommand(command="stock", description="📦 Склад автовыдачи"),
                BotCommand(command="teach", description="🎓 Обучить ИИ правилу"),
                BotCommand(command="report", description="📊 Сводка за 24 часа"),
            ])
        except Exception as exc:
            logger.warning("Telegram бот не запущен (проверьте токен BotFather): %s", exc)
            await bot.session.close()
            return
        if self.bridge:
            self.bridge.attach_telegram_bot(bot)
        logger.info("Telegram бот запущен: @%s (id=%s)", me.username, me.id)
        try:
            await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
        finally:
            for batch in list(self._sim_batches.values()):
                if batch.timer_task and not batch.timer_task.done():
                    batch.timer_task.cancel()
            await bot.session.close()
