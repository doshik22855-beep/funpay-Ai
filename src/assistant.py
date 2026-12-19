"""Main FunPay AI Assistant orchestrator combining knowledge, history, and smart memory."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ai_client import AIClient
from src.config import Settings
from src.memory_engine import SmartMemoryEngine
from src.memory_store import MemoryStore
from src.prompts import SELLER_SYSTEM_PROMPT
from src.roblox_vip import format_vip_occupancy_summary, format_duration_human, format_expiry_msk
from src.shop_sync import LOTS_CATALOG_SETTING_KEY
from src.text_sanitizer import sanitize_for_funpay

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplyOutcome:
    """Result of processing a buyer message batch."""

    reply_text: str
    model_used: str
    memory_updates: tuple[str, ...]
    recalled_buyer_count: int
    recalled_global_count: int
    reasoning: str = ""
    needs_human: bool = False


_HUMAN_ATTN_RE = (
    "скидк",
    "торг",
    "дешев",
    "возврат",
    "верни",
    "верните",
    "манибек",
    "манибэк",
    "отмен",
    "не хочу ждать",
    "жалоб",
    "арбитраж",
    "поддержк",
    "техподдерж",
    "скам",
    "мошенн",
    "обман",
    "кинул",
    "1 звезд",
    "1★",
    "шантаж",
    "позови продав",
    "живого продав",
    "позови админ",
    "передал продав",
    "передам продав",
    "передам тикет",
    "передам ваш запрос",
)


def _detect_needs_human(user_text: str, reply_text: str) -> bool:
    combined = f"{user_text}\n{reply_text}".lower()
    return any(marker in combined for marker in _HUMAN_ATTN_RE)


_VIP_COMPACT_RE = re.compile(
    r"^-\s*(?:\[#\d+\]\s*)?🎮\s*VIP\s+([^|]+?)\s*\|\s*⏱\s*([^|]+?)\s*\|.*?—\s*([0-9.,]+\s*₽)",
    re.IGNORECASE,
)


def _compact_lots_for_prompt(lots_text: str) -> str:
    """Group repetitive 100-line VIP offer rows per game to slash prompt tokens and latency."""
    lines = lots_text.splitlines()
    vip_groups: dict[str, list[str]] = {}
    other_lines: list[str] = []
    for line in lines:
        s = line.strip()
        m = _VIP_COMPACT_RE.match(s)
        if m:
            game = m.group(1).strip()
            tier = re.sub(r"\s*\([^)]*\)", "", m.group(2)).strip()
            price = m.group(3).strip()
            vip_groups.setdefault(game, []).append(f"{tier}: {price}")
        else:
            other_lines.append(line)

    out_parts: list[str] = []
    if vip_groups:
        vip_summary = ["### VIP-серверы Roblox (АВТОВЫДАЧА 24/7 +1ч за отзыв 5★):"]
        for game, tiers in vip_groups.items():
            vip_summary.append(f"- VIP {game}: " + " | ".join(tiers))
        out_parts.append("\n".join(vip_summary))
    cleaned_other = "\n".join(other_lines).strip()
    if cleaned_other:
        out_parts.append(cleaned_other)
    return "\n\n".join(out_parts)


def _load_shop_knowledge(path: Path, store: MemoryStore | None = None) -> str:
    chunks: list[str] = []
    for candidate in (path, path.parent / "funpay_playbook.md"):
        if candidate.exists():
            try:
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    chunks.append(text)
            except Exception as exc:
                logger.warning("Failed to read shop knowledge %s: %s", candidate, exc)

    lots_path = path.parent / "lots_catalog.md"
    lots_text = ""
    if lots_path.exists():
        try:
            lots_text = lots_path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            logger.warning("Failed to read lots catalog %s: %s", lots_path, exc)
    if not lots_text and store is not None:
        lots_text = store.get_setting(LOTS_CATALOG_SETTING_KEY, "").strip()
    if lots_text:
        chunks.append(_compact_lots_for_prompt(lots_text))

    return "\n\n".join(chunks)[:32000]


class FunPayAIAssistant:
    """Coordinates buyer conversation history, smart memory, and reply generation."""

    def __init__(
        self,
        settings: Settings,
        store: MemoryStore,
        ai_client: AIClient,
        memory_engine: SmartMemoryEngine | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.ai = ai_client
        self.memory = memory_engine or SmartMemoryEngine(store, ai_client)

    def _build_chat_vip_context(self, chat_id: str, buyer_name: str = "") -> str:
        lines: list[str] = []
        seen_orders: set[str] = set()
        if chat_id:
            rentals = self.store.list_vip_rentals_by_chat(chat_id)
            if rentals:
                servers = {s.id: s for s in self.store.list_vip_servers()}
                # Keep active/queued/pending first + most recent finished ones (up to 6 total)
                ordered = sorted(
                    rentals,
                    key=lambda r: (
                        0 if r.status in {"active", "queued", "waiting_nick", "pending_manual"} else 1,
                        -r.id,
                    ),
                )[:6]
                for r in ordered:
                    seen_orders.add(r.order_id)
                    srv = servers.get(r.server_id)
                    sname = srv.name if srv else f"#{r.server_id}"
                    members = self.store.list_vip_rental_members(r.id)
                    nicks = [n for n in [r.roblox_username, *(m.roblox_username for m in members)] if n]
                    nick_s = ", ".join(nicks) if nicks else "по ссылке"
                    dur = format_duration_human(r.duration_hours)
                    if r.status == "active":
                        mode_lbl = "по VIP-ссылке" if r.access_mode == "link" else f"ник: {nick_s}"
                        lines.append(f"- Заказ #{r.order_id} (ОПЛАЧЕН, АКТИВЕН до {format_expiry_msk(r.expires_at)}): VIP {sname} ({dur}), {mode_lbl}")
                    elif r.status == "queued":
                        lines.append(f"- Заказ #{r.order_id} (ОПЛАЧЕН, ДОСТУП ЕЩЁ НЕ ВЫДАН — В ОЧЕРЕДИ, таймер НЕ тикает): VIP {sname} ({dur}), выдача будет по VIP-ссылке; при желании доступен автовозврат")
                    elif r.status == "waiting_nick":
                        lines.append(f"- Заказ #{r.order_id} (ОПЛАЧЕН, ДОСТУП ЕЩЁ НЕ ВЫДАН — ЖДЁТ ВЫДАЧИ): VIP {sname} ({dur})")
                    elif r.status == "pending_manual":
                        lines.append(f"- Заказ #{r.order_id} (ОПЛАЧЕН, ДОСТУП ЕЩЁ НЕ ВЫДАН — ГОТОВИТСЯ): VIP {sname} ({dur})")
                    elif r.status == "refunded":
                        lines.append(f"- Заказ #{r.order_id} (ВОЗВРАЩЁН): VIP {sname} ({dur})")
                    else:
                        lines.append(f"- Заказ #{r.order_id} (ОПЛАЧЕН, ЗАВЕРШЁН {format_expiry_msk(r.expires_at)}): VIP {sname} ({dur})")

        if buyer_name:
            for s in self.store.list_recent_sales_for_buyer(buyer_name, limit=6):
                oid = str(s.get("order_id") or "")
                if not oid or oid in seen_orders:
                    continue
                seen_orders.add(oid)
                stitle = str(s.get("title") or "Заказ")
                lines.append(f"- Заказ #{oid} (ОПЛАЧЕН НА FUNPAY): {stitle}")
        return "\n".join(lines)

    def _build_system_prompt(
        self,
        *,
        buyer_key: str = "",
        chat_id: str = "",
        buyer_name: str,
        memory_block: str,
        lot_context: str | None,
    ) -> str:
        parts = [SELLER_SYSTEM_PROMPT]

        knowledge = _load_shop_knowledge(self.settings.shop_knowledge_path, store=self.store)
        if knowledge:
            parts.append(f"=== База знаний магазина ===\n{knowledge}")

        vip_occupancy = format_vip_occupancy_summary(self.store)
        if vip_occupancy:
            parts.append(f"=== Текущая занятость VIP-серверов прямо сейчас ===\n{vip_occupancy}")

        chat_orders = self._build_chat_vip_context(chat_id, buyer_name=buyer_name)
        if chat_orders:
            parts.append(f"=== Заказы и VIP-аренды этого покупателя в текущем чате ===\n{chat_orders}")

        if buyer_name:
            parts.append(f"Имя/ник покупателя на FunPay: {buyer_name}")

        if buyer_key or buyer_name:
            orders_cnt, last_title = self.store.get_buyer_loyalty_summary(buyer_key, buyer_name)
            if orders_cnt >= 1:
                last_note = f", последнее: «{last_title}»" if last_title else ""
                parts.append(
                    f"=== Постоянный покупатель ===\n"
                    f"Покупатель {buyer_name or 'клиент'} уже покупал у нас раньше (заказов: {orders_cnt}{last_note}). "
                    f"Поприветствуй по-свойски как постоянного клиента (можно коротко спросить: «На ту же игру или другую?»)."
                )

        if lot_context:
            parts.append(f"Контекст товара/заказа: {lot_context}")

        if memory_block:
            parts.append(f"=== Умная память (используй только уместно) ===\n{memory_block}")

        return "\n\n".join(parts)

    async def handle_buyer_message(
        self,
        *,
        buyer_key: str,
        chat_id: str,
        buyer_name: str,
        user_text: str,
        buyer_user_id: int | None = None,
        funpay_msg_ids: list[int] | None = None,
        lot_context: str | None = None,
        persist_user_message: bool = True,
        model_override: str | None = None,
        image_data_urls: list[str] | None = None,
        extract_memory: bool = True,
    ) -> ReplyOutcome:
        """Process incoming buyer message(s) with optional screenshots, generate reply, and update memory."""
        effective_text = (user_text or "").strip()
        if not effective_text and image_data_urls:
            effective_text = "Покупатель прислал скриншот без текста. Разбери, что на изображении, и помоги по делу."

        self.store.upsert_buyer(
            buyer_key,
            username=buyer_name,
            user_id=buyer_user_id,
            chat_id=chat_id,
        )

        if persist_user_message:
            first_msg_id = funpay_msg_ids[0] if funpay_msg_ids else None
            stored_text = (
                f"[Скриншот] {effective_text}" if image_data_urls and "[Скриншот]" not in effective_text else effective_text
            )
            self.store.add_message(
                buyer_key=buyer_key,
                chat_id=chat_id,
                role="user",
                text=stored_text,
                sender_name=buyer_name,
                funpay_msg_id=first_msg_id,
            )

        history = self.store.get_recent_messages(
            buyer_key,
            limit=self.settings.short_term_history_limit,
        )

        # Combine recent user turns with current message for better memory retrieval
        retrieval_query = " ".join(
            [m.text for m in history[-3:] if m.role == "user"] + [effective_text]
        )
        retrieved = self.memory.retrieve(
            buyer_key=buyer_key,
            query_text=retrieval_query,
            max_buyer=self.settings.max_buyer_memories_in_context,
            max_global=self.settings.max_global_memories_in_context,
        )

        system_prompt = self._build_system_prompt(
            buyer_key=buyer_key,
            chat_id=chat_id,
            buyer_name=buyer_name,
            memory_block=retrieved.format_for_prompt(),
            lot_context=lot_context,
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        history_for_prompt = history[:-1] if (image_data_urls and history and history[-1].role == "user") else history
        for item in history_for_prompt:
            messages.append({"role": item.role, "content": item.text})

        if image_data_urls:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": effective_text}]
            for url in image_data_urls[:3]:
                content_parts.append({"type": "image_url", "image_url": {"url": url}})
            messages.append({"role": "user", "content": content_parts})
        elif not history or history[-1].role != "user" or history[-1].text != effective_text:
            messages.append({"role": "user", "content": effective_text})

        model_chain: tuple[str, ...] | None = None
        if model_override:
            model_chain = tuple(dict.fromkeys((model_override, *self.settings.model_chain)))

        ai_reply = await self.ai.complete(messages, models=model_chain)
        reply_text = sanitize_for_funpay(ai_reply.text)
        if not reply_text:
            reply_text = "Здравствуйте! Уточните, пожалуйста, ваш вопрос чуть подробнее — с радостью помогу."

        self.store.add_message(
            buyer_key=buyer_key,
            chat_id=chat_id,
            role="assistant",
            text=reply_text,
            sender_name="AI",
        )

        updates: list[str] = []
        if extract_memory:
            updates = await self.memory.extract_and_apply(
                buyer_key=buyer_key,
                recent_messages=history,
                latest_user_text=effective_text,
                latest_assistant_text=reply_text,
            )

        return ReplyOutcome(
            reply_text=reply_text,
            model_used=ai_reply.model,
            memory_updates=tuple(updates),
            recalled_buyer_count=len(retrieved.buyer_memories),
            recalled_global_count=len(retrieved.global_memories),
            reasoning=ai_reply.reasoning,
            needs_human=_detect_needs_human(effective_text, reply_text),
        )

    async def extract_memories_background(
        self,
        *,
        buyer_key: str,
        latest_user_text: str,
        latest_assistant_text: str,
    ) -> list[str]:
        """Run memory curation asynchronously after the buyer reply was already delivered."""
        clean = (latest_user_text or "").strip().lower()
        if len(clean) < 8 or clean in {"ок", "да", "нет", "спс", "спасибо", "привет", "ку", "/время", "!время"}:
            return []
        try:
            history = self.store.get_recent_messages(buyer_key, limit=self.settings.short_term_history_limit)
            return await self.memory.extract_and_apply(
                buyer_key=buyer_key,
                recent_messages=history[:-2] if len(history) >= 2 else history,
                latest_user_text=latest_user_text,
                latest_assistant_text=latest_assistant_text,
            )
        except Exception as exc:
            logger.debug("Background memory extraction failed: %s", exc)
            return []
