"""ChatGPT-like smart memory retrieval and autonomous memory curation."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from src.ai_client import AIClient
from src.memory_store import ChatMessageRecord, MemoryRecord, MemoryScope, MemoryStore
from src.prompts import MEMORY_CURATOR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "ли", "если", "уже", "или",
    "привет", "здравствуйте", "спасибо", "пожалуйста", "подскажите", "можно", "есть",
    "для", "через", "хочу", "лучше", "нужен", "нужна", "нужно", "очень", "просто",
}

# Generic FunPay/store stems that appear in almost every dialog and shouldn't trigger unrelated tips alone
_GENERIC_STEMS = {
    "аккау", "товар", "заказ", "покуп", "оплат", "помощ", "работ", "быстр",
}

_FORBIDDEN_GLOBAL_MEMORY_MARKERS = (
    "через друзей",
    "в друзья",
    "заявку в друзья",
    "servers -> private servers",
    "private servers",
    "рабочее время",
    "13:10",
    "сервер общий",
    "простенький скрипт",
    "скрипт на python",
    "скрипт на пайтон",
)


def _stem_token(word: str) -> str:
    """Lightweight Russian/Latin prefix normalization for fuzzy keyword matching."""
    w = word.lower().strip()
    if len(w) <= 4:
        return w
    # Keep first 5 chars for Russian inflected forms ("турецкого" -> "турец", "турция" -> "турци")
    return w[:5]


def _tokenize(text: str) -> set[str]:
    raw_words = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]+", (text or "").lower())
    tokens: set[str] = set()
    for w in raw_words:
        if len(w) < 2 or w in _STOPWORDS:
            continue
        stem = _stem_token(w)
        if stem not in _GENERIC_STEMS:
            tokens.add(stem)
    return tokens


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON safely even if a model wraps it in markdown fences or extra text."""
    text = (raw or "").strip()
    # Strip ```json ... ``` wrappers if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Memory JSON root must be an object")
    return parsed


@dataclass(frozen=True)
class RetrievedMemories:
    """Selected buyer and global memories formatted for prompt injection."""

    buyer_memories: tuple[MemoryRecord, ...]
    global_memories: tuple[MemoryRecord, ...]

    def format_for_prompt(self) -> str:
        sections: list[str] = []
        if self.buyer_memories:
            lines = [f"- [{m.fact_key}] {m.content}" for m in self.buyer_memories]
            sections.append("Память о покупателе:\n" + "\n".join(lines))
        if self.global_memories:
            lines = [f"- [{m.fact_key}] {m.content}" for m in self.global_memories]
            sections.append("Запомненные фишки и опыт магазина:\n" + "\n".join(lines))
        return "\n\n".join(sections)


class SmartMemoryEngine:
    """Selects context-relevant memories and updates long-term memory intelligently."""

    def __init__(self, store: MemoryStore, ai_client: AIClient) -> None:
        self._store = store
        self._ai = ai_client

    @staticmethod
    def _score_memory(
        memory: MemoryRecord,
        query_tokens: set[str],
        *,
        is_global: bool,
        now: float,
    ) -> float:
        mem_tokens = _tokenize(f"{memory.fact_key} {memory.content}")
        tag_tokens = _tokenize(" ".join(memory.tags))

        overlap = len(query_tokens & mem_tokens)
        tag_overlap = len(query_tokens & tag_tokens)

        # For global tips, require at least some topical relevance unless importance == 5
        if is_global and overlap == 0 and tag_overlap == 0 and memory.importance < 5:
            return -1.0

        # Recency bonus decays gently over days
        age_days = max(0.0, (now - memory.updated_at) / 86400.0)
        recency_bonus = max(0.0, 1.0 - age_days / 30.0)

        # Slight anti-spam dampening if recalled very recently in a tight loop
        recent_recall_penalty = 0.0
        if memory.last_recalled_at and (now - memory.last_recalled_at) < 30 and memory.importance < 4:
            recent_recall_penalty = 0.7

        return (
            memory.importance * 1.4
            + overlap * 3.5
            + tag_overlap * 4.0
            + recency_bonus
            - recent_recall_penalty
        )

    def retrieve(
        self,
        *,
        buyer_key: str,
        query_text: str,
        max_buyer: int = 8,
        max_global: int = 5,
    ) -> RetrievedMemories:
        """Select the most relevant buyer profile facts and global shop tips."""
        now = time.time()
        query_tokens = _tokenize(query_text)

        buyer_all = self._store.list_memories(scope="buyer", buyer_key=buyer_key)
        scored_buyer = sorted(
            buyer_all,
            key=lambda m: self._score_memory(m, query_tokens, is_global=False, now=now),
            reverse=True,
        )[:max_buyer]

        global_all = self._store.list_memories(scope="global")
        scored_global_pairs = [
            (self._score_memory(m, query_tokens, is_global=True, now=now), m)
            for m in global_all
        ]
        scored_global = [
            m
            for score, m in sorted(scored_global_pairs, key=lambda pair: pair[0], reverse=True)
            if score > 0
        ][:max_global]

        recalled_ids = [m.id for m in (*scored_buyer, *scored_global)]
        self._store.mark_recalled(recalled_ids)

        return RetrievedMemories(
            buyer_memories=tuple(scored_buyer),
            global_memories=tuple(scored_global),
        )

    async def extract_and_apply(
        self,
        *,
        buyer_key: str,
        recent_messages: list[ChatMessageRecord],
        latest_user_text: str,
        latest_assistant_text: str,
    ) -> list[str]:
        """Ask the LLM curator what to add/update/delete in memory and apply cleanly."""
        existing_buyer = self._store.list_memories(scope="buyer", buyer_key=buyer_key)
        existing_global = self._store.list_memories(scope="global")

        buyer_dump = [
            {
                "id": m.id,
                "fact_key": m.fact_key,
                "content": m.content,
                "tags": list(m.tags),
                "importance": m.importance,
            }
            for m in existing_buyer[:25]
        ]
        global_dump = [
            {
                "id": m.id,
                "fact_key": m.fact_key,
                "content": m.content,
                "tags": list(m.tags),
                "importance": m.importance,
            }
            for m in existing_global[:25]
        ]

        history_lines = [
            f"{'Покупатель' if msg.role == 'user' else 'Продавец'}: {msg.text}"
            for msg in recent_messages[-6:]
        ]

        user_prompt = (
            f"Существующая память о покупателе (scope='buyer'):\n"
            f"{json.dumps(buyer_dump, ensure_ascii=False)}\n\n"
            f"Существующие общие фишки магазина (scope='global'):\n"
            f"{json.dumps(global_dump, ensure_ascii=False)}\n\n"
            f"Недавний контекст диалога:\n" + "\n".join(history_lines) + "\n\n"
            f"Последняя реплика покупателя:\n{latest_user_text}\n\n"
            f"Ответ ассистента:\n{latest_assistant_text}"
        )

        try:
            resp = await self._ai.complete(
                messages=[
                    {"role": "system", "content": MEMORY_CURATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            data = _extract_json_object(resp.text)
        except Exception as exc:
            logger.warning("Memory extraction skipped due to parse/API error: %s", exc)
            return []

        operations = data.get("operations") or []
        if not isinstance(operations, list):
            return []

        applied: list[str] = []
        for op in operations:
            if not isinstance(op, dict):
                continue
            action = str(op.get("action", "")).strip().lower()
            scope_raw = str(op.get("scope", "buyer")).strip().lower()
            scope: MemoryScope = "global" if scope_raw == "global" else "buyer"
            target_id = op.get("target_id")
            fact_key = str(op.get("fact_key", "")).strip()[:80]
            content = str(op.get("content", "")).strip()[:400]
            raw_tags = op.get("tags") or []
            tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()][:8]
            try:
                importance = max(1, min(5, int(op.get("importance", 3))))
            except (TypeError, ValueError):
                importance = 3

            if action == "delete" and isinstance(target_id, int):
                rec = self._store.get_memory(target_id)
                if rec and rec.fact_key.startswith("owner_rule_"):
                    continue
                if rec and (rec.scope == "global" or rec.buyer_key == buyer_key):
                    if self._store.delete_memory(target_id):
                        applied.append(f"DELETE #{target_id} ({rec.fact_key})")
                continue

            if not fact_key or not content:
                continue
            if scope == "global":
                low_mem = f"{fact_key} {content}".lower()
                if any(marker in low_mem for marker in _FORBIDDEN_GLOBAL_MEMORY_MARKERS):
                    continue

            if action == "update" and isinstance(target_id, int):
                rec = self._store.get_memory(target_id)
                if rec and rec.fact_key.startswith("owner_rule_"):
                    continue
                if rec and (rec.scope == "global" or rec.buyer_key == buyer_key):
                    updated = self._store.update_memory(
                        target_id,
                        fact_key=fact_key,
                        content=content,
                        tags=tags,
                        importance=importance,
                    )
                    if updated:
                        applied.append(f"UPDATE #{updated.id} [{updated.scope}:{updated.fact_key}]={updated.content}")
                    continue

            if action in {"add", "update"}:
                # Deduplicate by fact_key in the same scope
                dup = self._store.find_by_fact_key(
                    scope=scope,
                    buyer_key=buyer_key if scope == "buyer" else None,
                    fact_key=fact_key,
                )
                if dup:
                    if dup.content != content:
                        updated = self._store.update_memory(
                            dup.id,
                            content=content,
                            tags=tags or list(dup.tags),
                            importance=max(dup.importance, importance),
                        )
                        if updated:
                            applied.append(f"UPSERT #{updated.id} [{scope}:{fact_key}]={content}")
                else:
                    created = self._store.add_memory(
                        scope=scope,
                        buyer_key=buyer_key if scope == "buyer" else None,
                        fact_key=fact_key,
                        content=content,
                        tags=tags,
                        importance=importance,
                    )
                    applied.append(f"ADD #{created.id} [{scope}:{fact_key}]={content}")

        if applied:
            logger.info("Smart memory updated (%s): %s", buyer_key, "; ".join(applied))
        return applied
