"""Sync seller's active FunPay profile offers (with full fields/descriptions) and raise offers."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from funpaybotengine import Bot

if TYPE_CHECKING:
    from src.memory_store import MemoryStore

logger = logging.getLogger(__name__)

LOTS_CATALOG_SETTING_KEY = "lots_catalog_md"
LOTS_COUNT_SETTING_KEY = "lots_catalog_count"
RAISE_TARGETS_SETTING_KEY = "fp_raise_targets"

_SKIP_FIELD_KEYS = {
    "csrf_token",
    "offer_id",
    "node_id",
    "secrets",
    "fields[secrets]",
}


def _has_auto_delivery(offer: object, page: object | None = None) -> bool:
    if page is not None and getattr(page, "auto_delivery", False):
        return True
    if getattr(offer, "auto_delivery", False):
        return True
    price = getattr(offer, "price", None)
    raw = getattr(price, "raw_source", "") if price is not None else ""
    return "auto-dlv-icon" in (raw or "")


def format_offer_fields(fields: dict[str, str] | None, *, max_desc_chars: int = 320) -> list[str]:
    """Extract readable attributes (server, options, description) from FunPay OfferPage.fields."""
    if not fields:
        return []
    result: list[str] = []
    for raw_k, raw_v in fields.items():
        key = str(raw_k or "").strip()
        val = " ".join(str(raw_v or "").split()).strip()
        if not key or not val:
            continue
        lower_k = key.lower()
        if lower_k in _SKIP_FIELD_KEYS or "secret" in lower_k:
            continue
        if len(val) > max_desc_chars:
            val = val[: max_desc_chars - 1].rstrip() + "…"
        result.append(f"{key}: {val}")
    return result


async def fetch_offer_details_summary(bot: Bot, offer_id: int | str) -> list[str]:
    """Fetch public offer page and return clean attribute/description lines."""
    try:
        page = await bot.get_offer_page(offer_id)
    except Exception as exc:
        logger.debug("Could not fetch offer page %s: %s", offer_id, exc)
        return []
    fields = getattr(page, "fields", None)
    return format_offer_fields(fields if isinstance(fields, dict) else None)


async def sync_profile_lots(
    bot: Bot,
    output_path: Path,
    store: MemoryStore | None = None,
    *,
    fetch_details: bool = True,
    max_detail_offers: int = 40,
) -> int:
    """Fetch active lots + full offer descriptions/servers from profile and persist to file + DB."""
    if not bot.initialized:
        await bot.update()

    # Build (subcategory_type, subcategory_id) -> (category_id, Category.name) lookup
    sub_to_cat: dict[tuple[object, int], tuple[int | None, str]] = {}
    for cat in await bot.storage.get_categories():
        cat_id = getattr(cat, "id", None)
        cat_name = getattr(cat, "name", "") or ""
        for sub in getattr(cat, "subcategories", ()) or ():
            sub_to_cat[(getattr(sub, "type", None), getattr(sub, "id", 0))] = (cat_id, cat_name)

    profile = await bot.get_profile_page(bot.userid)
    lines: list[str] = [
        f"# Активные лоты профиля {bot.username} (ID: {bot.userid})",
        "",
        "ВАЖНО: ниже ПОЛНЫЙ и АКТУАЛЬНЫЙ список всех твоих лотов, серверов, опций и описаний на FunPay. "
        "Если какого-то сервера, тарифа или привилегии нет ниже — значит этого товара НЕТ в продаже!",
        "Если цена около 1-2 ₽ в услугах разработки — это договорная цена (оценка по ТЗ покупателя).",
        "",
    ]

    total_count = 0
    detailed_fetched = 0
    raise_targets: list[dict[str, Any]] = []
    seen_categories: set[int] = set()

    for otype, sub_dict in (profile.offers or {}).items():
        if not sub_dict:
            continue
        for sub_id, items in sub_dict.items():
            if not items:
                continue
            sub = await bot.storage.get_subcategory(otype, sub_id)
            sub_name = getattr(sub, "name", f"Категория #{sub_id}") if sub is not None else f"Категория #{sub_id}"
            cat_id, cat_name = sub_to_cat.get((otype, sub_id), (None, ""))
            if cat_id is not None and int(cat_id) not in seen_categories:
                seen_categories.add(int(cat_id))
                raise_targets.append({"category_id": int(cat_id), "category_name": cat_name or sub_name})

            header = f"{cat_name} / {sub_name}" if cat_name else sub_name
            lines.append(f"## {header}")

            for offer in items:
                total_count += 1
                price_obj = getattr(offer, "price", None)
                val = getattr(price_obj, "value", None)
                char = getattr(price_obj, "character", "₽") or "₽"
                price_str = f"{val:.2f} {char}" if isinstance(val, (int, float)) else "договорная"

                page_obj = None
                detail_lines: list[str] = []
                offer_id = getattr(offer, "id", None)
                if fetch_details and offer_id is not None and detailed_fetched < max_detail_offers:
                    try:
                        page_obj = await bot.get_offer_page(offer_id)
                        fields = getattr(page_obj, "fields", None)
                        detail_lines = format_offer_fields(fields if isinstance(fields, dict) else None)
                        detailed_fetched += 1
                    except Exception as exc:
                        logger.debug("Offer %s page fetch failed: %s", offer_id, exc)
                    await asyncio.sleep(0.15)

                auto_tag = " [АВТОВЫДАЧА]" if _has_auto_delivery(offer, page_obj) else ""
                title = getattr(offer, "title", "") or f"Лот #{offer_id}"
                lines.append(f"- [#{offer_id}] {title} — {price_str}{auto_tag}")
                for dline in detail_lines:
                    lines.append(f"  • {dline}")

            lines.append("")

    catalog_text = "\n".join(lines).strip() + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(catalog_text, encoding="utf-8")

    if store is not None:
        store.set_setting(LOTS_CATALOG_SETTING_KEY, catalog_text)
        store.set_setting(LOTS_COUNT_SETTING_KEY, str(total_count))
        store.set_setting(RAISE_TARGETS_SETTING_KEY, json.dumps(raise_targets, ensure_ascii=False))

    return total_count


async def raise_profile_categories(bot: Bot, store: MemoryStore) -> tuple[list[str], list[str]]:
    """Try raising all cached seller categories on FunPay. Returns `(raised_names, cooldown_or_error_names)`."""
    if not bot.initialized:
        await bot.update()

    raw_targets = store.get_setting(RAISE_TARGETS_SETTING_KEY, "")
    targets: list[dict[str, Any]] = []
    if raw_targets:
        try:
            loaded = json.loads(raw_targets)
            if isinstance(loaded, list):
                targets = [item for item in loaded if isinstance(item, dict) and item.get("category_id")]
        except Exception:
            targets = []

    if not targets:
        # Discover from profile offers directly if cache is empty
        profile = await bot.get_profile_page(bot.userid)
        sub_to_cat: dict[tuple[object, int], tuple[int | None, str]] = {}
        for cat in await bot.storage.get_categories():
            cid = getattr(cat, "id", None)
            cname = getattr(cat, "name", "") or ""
            for sub in getattr(cat, "subcategories", ()) or ():
                sub_to_cat[(getattr(sub, "type", None), getattr(sub, "id", 0))] = (cid, cname)
        seen: set[int] = set()
        for otype, sub_dict in (profile.offers or {}).items():
            for sub_id, items in (sub_dict or {}).items():
                if not items:
                    continue
                cid, cname = sub_to_cat.get((otype, sub_id), (None, ""))
                if cid is not None and int(cid) not in seen:
                    seen.add(int(cid))
                    targets.append({"category_id": int(cid), "category_name": cname or f"Раздел #{cid}"})
        store.set_setting(RAISE_TARGETS_SETTING_KEY, json.dumps(targets, ensure_ascii=False))

    raised: list[str] = []
    skipped: list[str] = []
    for item in targets:
        cat_id = int(item["category_id"])
        cat_name = str(item.get("category_name") or f"Категория #{cat_id}")
        try:
            await bot.raise_offers(cat_id)
            raised.append(cat_name)
        except Exception as exc:
            skipped.append(f"{cat_name} ({exc})")
        await asyncio.sleep(0.35)
    return raised, skipped
