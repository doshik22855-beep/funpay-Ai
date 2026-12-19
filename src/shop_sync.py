"""Sync seller's active FunPay offers, watch for catalog changes, and raise lots right on schedule."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from funpaybotengine import Bot
from funpaybotengine.types.enums import SubcategoryType

if TYPE_CHECKING:
    from src.memory_store import MemoryStore

logger = logging.getLogger(__name__)

LOTS_CATALOG_SETTING_KEY = "lots_catalog_md"
LOTS_COUNT_SETTING_KEY = "lots_catalog_count"
LOTS_INDEX_SETTING_KEY = "lots_index_json"
LOTS_LAST_WATCH_SETTING_KEY = "lots_last_watch_ts"
RAISE_TARGETS_SETTING_KEY = "fp_raise_targets"
RAISE_SCHEDULE_SETTING_KEY = "fp_raise_schedule"


@dataclass(frozen=True)
class OfferStockInfo:
    """Live stock and auto-delivery state of a single FunPay offer."""

    offer_id: int
    sub_id: int
    title: str
    price: str
    auto_delivery: bool
    active: bool
    amount: int
    secret_lines: tuple[str, ...]
    payment_msg: str = ""

_SKIP_FIELD_KEYS = {
    "csrf_token",
    "offer_id",
    "node_id",
    "secrets",
    "fields[secrets]",
}

_LOT_LINE_RE = re.compile(r"^- \[#(?P<id>[^\]]+)\]\s+(?P<rest>.+)$")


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
        if ("вход через друзей" in val.lower() or "запросит ваш точный @username" in val.lower()) and "vip" in val.lower():
            val = "Приватный (VIP) сервер: моментальная автовыдача персональной VIP-ссылкой 24/7 сразу после оплаты (+1ч за отзыв 5★)."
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


def parse_lots_snapshot(catalog_text: str) -> dict[str, str]:
    """Parse markdown catalog into `{lot_id: full_block_signature}` for change tracking."""
    lots: dict[str, str] = {}
    current_id: str | None = None
    current_parts: list[str] = []

    for raw_line in (catalog_text or "").splitlines():
        line = raw_line.strip()
        m = _LOT_LINE_RE.match(line)
        if m:
            if current_id is not None:
                lots[current_id] = " | ".join(current_parts)
            current_id = m.group("id").strip()
            current_parts = [m.group("rest").strip()]
        elif current_id is not None and line.startswith("• "):
            current_parts.append(line[2:].strip())
        elif current_id is not None and (not line or line.startswith("## ")):
            lots[current_id] = " | ".join(current_parts)
            current_id = None
            current_parts = []

    if current_id is not None:
        lots[current_id] = " | ".join(current_parts)
    return lots


def diff_lots_snapshots(old_map: dict[str, str], new_map: dict[str, str]) -> list[str]:
    """Compare previous and latest lot snapshots and return human-readable deltas."""
    if not old_map:
        return []
    changes: list[str] = []
    for lot_id, summary in new_map.items():
        if lot_id not in old_map:
            title_head = summary.split(" | ", 1)[0]
            changes.append(f"➕ Новый лот [#{lot_id}]: {title_head}")
        elif old_map[lot_id] != summary:
            title_head = summary.split(" | ", 1)[0]
            changes.append(f"✏️ Обновлён лот [#{lot_id}]: {title_head}")
    for lot_id, summary in old_map.items():
        if lot_id not in new_map:
            title_head = summary.split(" | ", 1)[0]
            changes.append(f"🗑 Снят/продался [#{lot_id}]: {title_head}")
    return changes


async def sync_profile_lots(
    bot: Bot,
    output_path: Path,
    store: MemoryStore | None = None,
    *,
    fetch_details: bool = True,
    max_detail_offers: int = 80,
) -> int:
    """Fetch active lots + full offer descriptions/servers from profile and persist to file + DB."""
    if not bot.initialized:
        await bot.update()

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
    lots_index: list[dict[str, Any]] = []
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

                is_auto = _has_auto_delivery(offer, page_obj)
                auto_tag = " [АВТОВЫДАЧА]" if is_auto else ""
                title = getattr(offer, "title", "") or f"Лот #{offer_id}"
                if offer_id is not None:
                    lots_index.append({
                        "offer_id": int(offer_id),
                        "sub_id": int(sub_id),
                        "category": header,
                        "title": title,
                        "price": price_str,
                        "auto_delivery": bool(is_auto),
                    })
                lines.append(f"- [#{offer_id}] {title} — {price_str}{auto_tag}")
                for dline in detail_lines:
                    lines.append(f"  • {dline}")

            lines.append("")

    catalog_text = "\n".join(lines).strip() + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(catalog_text, encoding="utf-8")

    if store is not None:
        lots_index.sort(key=lambda item: (not item.get("auto_delivery", False), item.get("category", ""), item.get("offer_id", 0)))
        store.set_setting(LOTS_CATALOG_SETTING_KEY, catalog_text)
        store.set_setting(LOTS_COUNT_SETTING_KEY, str(total_count))
        store.set_setting(LOTS_INDEX_SETTING_KEY, json.dumps(lots_index, ensure_ascii=False))
        store.set_setting(LOTS_LAST_WATCH_SETTING_KEY, str(int(time.time())))
        store.set_setting(RAISE_TARGETS_SETTING_KEY, json.dumps(raise_targets, ensure_ascii=False))

    return total_count


async def sync_and_watch_lots(
    bot: Bot,
    output_path: Path,
    store: MemoryStore,
) -> tuple[int, list[str]]:
    """Sync lots + compare against previous DB snapshot, returning `(total_count, changes)`."""
    old_text = store.get_setting(LOTS_CATALOG_SETTING_KEY, "")
    if not old_text and output_path.exists():
        try:
            old_text = output_path.read_text(encoding="utf-8")
        except Exception:
            old_text = ""
    old_map = parse_lots_snapshot(old_text)

    count = await sync_profile_lots(bot, output_path, store=store)
    new_text = store.get_setting(LOTS_CATALOG_SETTING_KEY, "")
    new_map = parse_lots_snapshot(new_text)
    changes = diff_lots_snapshots(old_map, new_map)
    return count, changes


def _extract_wait_seconds_from_text(msg: str) -> int:
    """Parse FunPay cooldown text like `через 2 часа` / `15 минут` / `40 сек` into seconds."""
    low = (msg or "").lower()
    total = 0
    for num_str, unit in re.findall(r"(\d+)\s*(час\w*|h|мин\w*|m|сек\w*|s)", low):
        n = int(num_str)
        if unit.startswith(("час", "h")):
            total += n * 3600
        elif unit.startswith(("мин", "m")):
            total += n * 60
        elif unit.startswith(("сек", "s")):
            total += n
    if total > 0:
        return total
    return 1800 if "подожд" in low or "wait" in low or "позже" in low else 600


def _compute_next_wait(resp: object, now: float) -> tuple[bool, int, str]:
    """Return `(succeeded, wait_seconds, status_message)` from RaiseOffersResponse or object."""
    is_error = bool(getattr(resp, "error", False))
    msg = str(getattr(resp, "msg", "") or "").strip()
    wait_raw = getattr(resp, "wait", 0)
    wait_sec = int(wait_raw) if isinstance(wait_raw, (int, float)) and wait_raw > 0 else 0

    if wait_sec <= 0:
        unlock_raw = getattr(resp, "unlock_at", None)
        if isinstance(unlock_raw, str) and unlock_raw.strip():
            try:
                unlock_dt = dt.datetime.fromisoformat(unlock_raw.strip())
                if unlock_dt.tzinfo is None:
                    diff = (unlock_dt - dt.datetime.now()).total_seconds()
                else:
                    diff = (unlock_dt - dt.datetime.now(unlock_dt.tzinfo)).total_seconds()
                if diff > 0:
                    wait_sec = int(diff)
            except Exception:
                pass

    if wait_sec <= 0 and msg:
        wait_sec = _extract_wait_seconds_from_text(msg)

    if wait_sec <= 0:
        wait_sec = 4 * 3600 if not is_error else 600

    return (not is_error), max(30, wait_sec), msg


def _load_raise_targets(store: MemoryStore) -> list[dict[str, Any]]:
    raw = store.get_setting(RAISE_TARGETS_SETTING_KEY, "")
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict) and item.get("category_id")]
    except Exception:
        pass
    return []


def _load_raise_schedule(store: MemoryStore) -> dict[str, dict[str, Any]]:
    raw = store.get_setting(RAISE_SCHEDULE_SETTING_KEY, "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


async def raise_profile_categories(
    bot: Bot,
    store: MemoryStore,
    *,
    due_only: bool = False,
) -> tuple[list[str], list[str]]:
    """Raise categories right on their FunPay cooldown timer. Returns `(raised_names, waiting_notes)`."""
    if not bot.initialized:
        await bot.update()

    targets = _load_raise_targets(store)
    if not targets:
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

    schedule = _load_raise_schedule(store)
    now = time.time()
    raised: list[str] = []
    skipped: list[str] = []

    for item in targets:
        cat_id = int(item["category_id"])
        cat_key = str(cat_id)
        cat_name = str(item.get("category_name") or f"Категория #{cat_id}")
        entry = schedule.get(cat_key, {})
        next_at = float(entry.get("next_raise_at") or 0.0)

        if due_only and next_at > now:
            rem_min = max(1, int((next_at - now) // 60))
            skipped.append(f"{cat_name} (через {rem_min} мин)")
            continue

        try:
            resp = await bot.raise_offers(cat_id)
            ok, wait_sec, msg = _compute_next_wait(resp, now)
            schedule[cat_key] = {
                "category_name": cat_name,
                "next_raise_at": now + wait_sec + 3,
                "last_raised_at": now if ok else float(entry.get("last_raised_at") or 0.0),
                "last_msg": msg or ("Поднято" if ok else "На таймере"),
            }
            if ok:
                raised.append(cat_name)
            else:
                skipped.append(f"{cat_name}: {msg or f'ждём {wait_sec // 60} мин'}")
        except Exception as exc:
            wait_sec = _extract_wait_seconds_from_text(str(exc))
            schedule[cat_key] = {
                "category_name": cat_name,
                "next_raise_at": now + wait_sec,
                "last_raised_at": float(entry.get("last_raised_at") or 0.0),
                "last_msg": str(exc)[:120],
            }
            skipped.append(f"{cat_name} ({exc})")
        await asyncio.sleep(0.35)

    store.set_setting(RAISE_SCHEDULE_SETTING_KEY, json.dumps(schedule, ensure_ascii=False))
    return raised, skipped


def format_raise_schedule_lines(store: MemoryStore, *, now: float | None = None) -> list[str]:
    """Format per-category cooldown timers for Telegram display."""
    targets = _load_raise_targets(store)
    schedule = _load_raise_schedule(store)
    ts = time.time() if now is None else now
    if not targets and not schedule:
        return ["• Категории ещё не загружены (нажмите «🔄 Изучить лоты»)."]

    lines: list[str] = []
    items = targets or [{"category_id": k, "category_name": v.get("category_name", f"#{k}")} for k, v in schedule.items()]
    for item in items[:10]:
        ck = str(item["category_id"])
        cname = str(item.get("category_name") or f"Раздел #{ck}")
        entry = schedule.get(ck, {})
        next_at = float(entry.get("next_raise_at") or 0.0)
        if next_at <= ts:
            status = "🟢 можно поднять прямо сейчас"
        else:
            rem = int(next_at - ts)
            hours, rem_m = divmod(rem // 60, 60)
            status = f"⏳ через {hours}ч {rem_m}м" if hours else f"⏳ через {max(1, rem_m)} мин"
        lines.append(f"• <b>{cname}</b>: {status}")
    return lines


def load_lots_index(store: MemoryStore) -> list[dict[str, Any]]:
    """Load cached list of profile lots with sub_id, offer_id, title, price, and auto_delivery."""
    raw = store.get_setting(LOTS_INDEX_SETTING_KEY, "")
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict) and x.get("offer_id") and x.get("sub_id")]
    except Exception:
        pass
    return []


def _fields_to_stock_info(sub_id: int, offer_id: int, fields: object) -> OfferStockInfo:
    fd = getattr(fields, "fields_dict", {}) or {}
    raw_secrets = str(fd.get("secrets") or fd.get("fields[secrets]") or "")
    lines = tuple(line.strip() for line in raw_secrets.splitlines() if line.strip())
    raw_amt = str(fd.get("amount") or "").strip()
    amt = int(raw_amt) if raw_amt.isdigit() else len(lines)
    title = str(fd.get("fields[summary][ru]") or fd.get("fields[summary][en]") or f"Лот #{offer_id}").strip()
    price = str(fd.get("price") or "—").strip()
    pay_msg = str(fd.get("fields[payment_msg][ru]") or fd.get("fields[payment_msg][en]") or "").strip()
    return OfferStockInfo(
        offer_id=int(offer_id),
        sub_id=int(sub_id),
        title=title,
        price=f"{price} ₽" if price and price[0].isdigit() else price,
        auto_delivery=fd.get("auto_delivery") == "on",
        active=fd.get("active") == "on",
        amount=amt,
        secret_lines=lines,
        payment_msg=pay_msg,
    )


async def get_offer_stock_info(bot: Bot, sub_id: int, offer_id: int) -> OfferStockInfo:
    """Fetch live warehouse/auto-delivery state of an offer from FunPay."""
    fields = await bot.get_offer_fields(SubcategoryType.OFFERS, int(sub_id), offer_id=int(offer_id))
    return _fields_to_stock_info(sub_id, offer_id, fields)


async def append_offer_secrets(
    bot: Bot,
    sub_id: int,
    offer_id: int,
    new_items: list[str],
    store: MemoryStore | None = None,
) -> OfferStockInfo:
    """Append stock lines to FunPay offer auto-delivery, enable auto_delivery, and save."""
    cleaned = [line.strip() for line in new_items if line and line.strip()]
    if not cleaned:
        raise ValueError("Список товаров пуст — отправьте хотя бы одну строку.")

    fields = await bot.get_offer_fields(SubcategoryType.OFFERS, int(sub_id), offer_id=int(offer_id))
    fd = getattr(fields, "fields_dict", {}) or {}
    existing = [line.strip() for line in str(fd.get("secrets") or "").splitlines() if line.strip()]
    merged = existing + cleaned
    fields.set_field("auto_delivery", "on")
    fields.set_field("active", "on")
    fields.set_field("secrets", "\n".join(merged))
    fields.set_field("amount", str(len(merged)))
    await bot.save_offer_fields(fields)

    if store is not None:
        idx = load_lots_index(store)
        for entry in idx:
            if int(entry.get("offer_id", 0)) == int(offer_id):
                entry["auto_delivery"] = True
        idx.sort(key=lambda item: (not item.get("auto_delivery", False), item.get("category", ""), item.get("offer_id", 0)))
        store.set_setting(LOTS_INDEX_SETTING_KEY, json.dumps(idx, ensure_ascii=False))

    return _fields_to_stock_info(sub_id, offer_id, fields)


async def toggle_offer_auto_delivery(
    bot: Bot,
    sub_id: int,
    offer_id: int,
    store: MemoryStore | None = None,
) -> OfferStockInfo:
    """Toggle `auto_delivery` flag on a FunPay offer."""
    fields = await bot.get_offer_fields(SubcategoryType.OFFERS, int(sub_id), offer_id=int(offer_id))
    fd = getattr(fields, "fields_dict", {}) or {}
    new_state = "" if fd.get("auto_delivery") == "on" else "on"
    fields.set_field("auto_delivery", new_state)
    await bot.save_offer_fields(fields)

    if store is not None:
        idx = load_lots_index(store)
        for entry in idx:
            if int(entry.get("offer_id", 0)) == int(offer_id):
                entry["auto_delivery"] = (new_state == "on")
        idx.sort(key=lambda item: (not item.get("auto_delivery", False), item.get("category", ""), item.get("offer_id", 0)))
        store.set_setting(LOTS_INDEX_SETTING_KEY, json.dumps(idx, ensure_ascii=False))

    return _fields_to_stock_info(sub_id, offer_id, fields)


async def toggle_offer_active(bot: Bot, sub_id: int, offer_id: int) -> OfferStockInfo:
    """Toggle `active` visibility on a FunPay offer."""
    fields = await bot.get_offer_fields(SubcategoryType.OFFERS, int(sub_id), offer_id=int(offer_id))
    fd = getattr(fields, "fields_dict", {}) or {}
    new_state = "" if fd.get("active") == "on" else "on"
    fields.set_field("active", new_state)
    await bot.save_offer_fields(fields)
    return _fields_to_stock_info(sub_id, offer_id, fields)


async def find_low_stock_offers(
    bot: Bot,
    store: MemoryStore,
    *,
    threshold: int = 2,
    max_checks: int = 25,
) -> list[OfferStockInfo]:
    """Check auto-delivery offers and return those with `<= threshold` items remaining."""
    low: list[OfferStockInfo] = []
    auto_lots = [item for item in load_lots_index(store) if item.get("auto_delivery")]
    for item in auto_lots[:max_checks]:
        try:
            info = await get_offer_stock_info(bot, int(item["sub_id"]), int(item["offer_id"]))
            if info.auto_delivery and info.active and len(info.secret_lines) <= threshold:
                low.append(info)
        except Exception as exc:
            logger.debug("Low stock check skipped for %s: %s", item.get("offer_id"), exc)
        await asyncio.sleep(0.2)
    return low
