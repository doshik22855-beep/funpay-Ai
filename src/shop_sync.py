"""Sync seller's active FunPay profile offers into a Markdown knowledge file."""

from __future__ import annotations

from pathlib import Path
from funpaybotengine import Bot


def _has_auto_delivery(offer: object) -> bool:
    if getattr(offer, "auto_delivery", False):
        return True
    price = getattr(offer, "price", None)
    raw = getattr(price, "raw_source", "") if price is not None else ""
    return "auto-dlv-icon" in (raw or "")


async def sync_profile_lots(bot: Bot, output_path: Path) -> int:
    """Fetch all active lots from the authenticated profile and save them as Markdown."""
    if not bot.initialized:
        await bot.update()

    # Build (subcategory_type, subcategory_id) -> Category.name lookup
    sub_to_cat: dict[tuple[object, int], str] = {}
    for cat in await bot.storage.get_categories():
        cat_name = getattr(cat, "name", "") or ""
        for sub in getattr(cat, "subcategories", ()) or ():
            sub_to_cat[(getattr(sub, "type", None), getattr(sub, "id", 0))] = cat_name

    profile = await bot.get_profile_page(bot.userid)
    lines: list[str] = [
        f"# Активные лоты профиля {bot.username} (ID: {bot.userid})",
        "",
        "Список синхронизирован автоматически с FunPay. Если цена около 1-2 ₽ в услугах разработки — это договорная цена (оценка по ТЗ покупателя).",
        "",
    ]

    total_count = 0
    for otype, sub_dict in (profile.offers or {}).items():
        if not sub_dict:
            continue
        for sub_id, items in sub_dict.items():
            if not items:
                continue
            sub = await bot.storage.get_subcategory(otype, sub_id)
            sub_name = getattr(sub, "name", f"Категория #{sub_id}") if sub is not None else f"Категория #{sub_id}"
            cat_name = sub_to_cat.get((otype, sub_id), "")
            header = f"{cat_name} / {sub_name}" if cat_name else sub_name

            lines.append(f"## {header}")
            for offer in items:
                total_count += 1
                price_obj = getattr(offer, "price", None)
                val = getattr(price_obj, "value", None)
                char = getattr(price_obj, "character", "₽") or "₽"
                price_str = f"{val:.2f} {char}" if isinstance(val, (int, float)) else "договорная"
                auto_tag = " [АВТОВЫДАЧА]" if _has_auto_delivery(offer) else ""
                title = getattr(offer, "title", "") or f"Лот #{getattr(offer, 'id', '')}"
                lines.append(f"- [#{offer.id}] {title} — {price_str}{auto_tag}")
            lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return total_count
