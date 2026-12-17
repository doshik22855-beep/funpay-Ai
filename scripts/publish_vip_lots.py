"""Ready-to-run FunPay hourly VIP lot publisher (dry-run by default until --publish is passed)."""

from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from funpaybotengine import Bot
from funpaybotengine.types.enums import SubcategoryType
from selectolax.parser import HTMLParser


@dataclass(frozen=True)
class VipGamePricing:
    name: str
    sub_id: int
    tiers: tuple[tuple[int, float], ...]  # ((hours, price_rub), ...)
    other_game_name: str = ""  # used only when sub_id == 402 (Прочие игры)


VIP_GAME_CATALOG: dict[str, VipGamePricing] = {
    "Fisch": VipGamePricing("Fisch", 2932, ((1, 2.50), (3, 5.50), (12, 11.00), (24, 17.00))),
    "King Legacy": VipGamePricing("King Legacy", 1157, ((1, 2.50), (3, 5.00), (12, 9.50), (24, 14.00))),
    "Bee Swarm Simulator": VipGamePricing("Bee Swarm Simulator", 2635, ((1, 3.00), (3, 6.00), (12, 11.00), (24, 17.00))),
    "Pet Simulator 99": VipGamePricing("Pet Simulator 99", 2027, ((1, 2.00), (3, 4.50), (12, 10.00), (24, 16.00))),
    "Blox Fruits": VipGamePricing("Blox Fruits", 1155, ((1, 1.00), (3, 2.80), (12, 7.50), (24, 12.00))),
    "YBA": VipGamePricing("YBA", 921, ((1, 1.00), (3, 3.00), (12, 7.50), (24, 12.00))),
    "War Tycoon": VipGamePricing("War Tycoon", 3306, ((1, 1.00), (3, 2.70), (12, 6.50), (24, 11.00))),
    "The Forge": VipGamePricing("The Forge", 3946, ((1, 1.00), (3, 2.70), (12, 6.50), (24, 11.00))),
    "Jailbreak": VipGamePricing("Jailbreak", 1154, ((1, 1.00), (3, 2.70), (12, 6.50), (24, 11.00))),
    "Steal a Brainrot": VipGamePricing("Steal a Brainrot", 3503, ((1, 0.65), (3, 1.80), (12, 5.00), (24, 8.50))),
    "Escape Tsunami for Brainrots": VipGamePricing("Escape Tsunami for Brainrots", 3994, ((1, 0.65), (3, 1.80), (12, 5.00), (24, 8.50))),
    "Creatures of Sonaria": VipGamePricing("Creatures of Sonaria", 2641, ((1, 2.50), (3, 5.50), (12, 11.00), (24, 16.00))),
    "Garden Tower Defense": VipGamePricing("Garden Tower Defense", 3634, ((1, 2.00), (3, 4.50), (12, 9.00), (24, 14.00))),
    "Five Nights TD": VipGamePricing("Five Nights TD", 2640, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00))),
    "Da Hood": VipGamePricing("Da Hood", 1970, ((1, 1.50), (3, 3.50), (12, 8.00), (24, 13.00))),
    "Bizarre Lineage": VipGamePricing("Bizarre Lineage", 4127, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Sailor Piece": VipGamePricing("Sailor Piece", 4164, ((1, 1.00), (3, 2.50), (12, 6.00), (24, 10.00))),
    "Blue Lock Rivals": VipGamePricing("Blue Lock Rivals", 3049, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Rivals": VipGamePricing("Rivals", 2644, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Untitled Boxing Game": VipGamePricing("Untitled Boxing Game", 2643, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Tower Defense Simulator": VipGamePricing("Tower Defense Simulator", 1971, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Evade": VipGamePricing("Evade", 4726, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Murder Mystery 2": VipGamePricing("Murder Mystery 2", 925, ((1, 1.00), (3, 2.50), (12, 5.50), (24, 9.00))),
    "Brookhaven": VipGamePricing("Brookhaven", 402, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00)), other_game_name="Brookhaven"),
    "Dress to Impress": VipGamePricing("Dress to Impress", 874, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00))),
    "Arsenal": VipGamePricing("Arsenal", 874, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "BedWars": VipGamePricing("BedWars", 874, ((1, 1.20), (3, 3.00), (12, 7.00), (24, 11.00))),
    "Build a Boat for Treasure": VipGamePricing("Build a Boat for Treasure", 402, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00)), other_game_name="Build a Boat for Treasure"),
    "Driving Empire": VipGamePricing("Driving Empire", 402, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00)), other_game_name="Driving Empire"),
    "Royale High": VipGamePricing("Royale High", 402, ((1, 1.50), (3, 3.50), (12, 7.50), (24, 12.00)), other_game_name="Royale High"),
}


def _dur_label(hours: int) -> str:
    if hours == 1:
        return "1 ЧАС"
    if hours == 3:
        return "3 ЧАСА"
    if hours == 12:
        return "12 ЧАСОВ"
    if hours == 24:
        return "24 ЧАСА (1 ДЕНЬ)"
    return f"{hours} ЧАСОВ"


def _dur_label_en(hours: int) -> str:
    if hours == 1:
        return "1 HOUR"
    if hours == 24:
        return "24 HOURS (1 DAY)"
    return f"{hours} HOURS"


def _build_copy(game: str, hours: int) -> tuple[str, str, str, str]:
    dl = _dur_label(hours)
    dl_en = _dur_label_en(hours)
    summary = f"🎮 VIP {game} | ⏱ {dl} | ⚡ АВТО +1Ч ЗА ОТЗЫВ"
    if len(summary) > 100:
        summary = f"🎮 VIP {game} | ⏱ {dl} | ⚡ АВТО +1Ч"
    desc = (
        f"🎮 Приватный (VIP) сервер {game} — аренда на {dl} (можно купить несколько штук = больше часов!).\n\n"
        f"⚡ ПОЛНАЯ АВТОВЫДАЧА 24/7 ЧЕРЕЗ НАШЕГО БОТА:\n"
        f"1️⃣ Оплачиваете заказ (можно сразу взять 2–5 шт., часы суммируются).\n"
        f"2️⃣ Бот мгновенно в чате запросит ваш точный @username в Roblox.\n"
        f"3️⃣ Вы кидаете или принимаете заявку в друзья — бот открывает сервер и запускает таймер!\n"
        f"4️⃣ Подходит ЛЮБОЙ возраст аккаунта Roblox (даже <13 лет), потому что вход через друзей!\n\n"
        f"🎁 БОНУС ЗА ОТЗЫВ: оставьте честный отзыв к заказу — бот автоматически продлит вашу аренду ещё на +1 ЧАС!\n\n"
        f"❗️ Важно:\n"
        f"— Таймер запускается только после добавления вашего ника.\n"
        f"— По окончании времени бот автоматически завершает аренду и кикает с сервера.\n"
        f"— Возврат невозможен после выдачи доступа к рабочему серверу."
    )
    en_summary = f"VIP SERVER {game} | {dl_en} | 24/7 BOT AUTO-DELIVERY"
    en_desc = (
        f"Private (VIP) server in {game} — rental for {dl_en} (you can buy multiple units to stack hours).\n\n"
        f"How automated 24/7 delivery works:\n"
        f"1. Pay for the order.\n"
        f"2. Our bot immediately asks for your exact Roblox @username in order chat.\n"
        f"3. Accept or send a friend request — our bot opens access and starts the countdown timer.\n"
        f"4. Works for any Roblox account age since joining is via Friends.\n\n"
        f"Bonus: leave an honest review after getting access and our bot automatically adds +1 extra hour."
    )
    return summary[:100], desc, en_summary[:100], en_desc


def _select_options(raw_html: str, field_name: str) -> list[str]:
    t = HTMLParser(raw_html)
    opts: list[str] = []
    for opt in t.css(f"select[name='{field_name}'] option"):
        val = (opt.attributes.get("value") or "").strip()
        if val:
            opts.append(val)
    return opts


def _pick_type_option(raw_html: str) -> str:
    opts = _select_options(raw_html, "fields[type]")
    for preferred in ("VIP-сервер", "Услуги", "Прочее"):
        if preferred in opts:
            return preferred
    return opts[0] if opts else "Услуги"


def _pick_method_option(raw_html: str) -> str:
    opts = _select_options(raw_html, "fields[method]")
    for preferred in ("Прочее", "Другое", "С передачей"):
        if preferred in opts:
            return preferred
    return opts[0] if opts else ""


def _pick_game_option(raw_html: str, wanted: str) -> str:
    opts = _select_options(raw_html, "fields[game]")
    for opt in opts:
        if opt.lower() == wanted.lower():
            return opt
    for opt in opts:
        if wanted.lower() in opt.lower() or opt.lower() in wanted.lower():
            return opt
    return wanted


async def publish_lots(games: list[str], *, dry_run: bool) -> None:
    load_dotenv(".env")
    golden_key = os.getenv("FUNPAY_GOLDEN_KEY", "").strip()
    if not golden_key and not dry_run:
        raise RuntimeError("FUNPAY_GOLDEN_KEY не найден в .env")

    selected: list[VipGamePricing] = []
    for g in games:
        hit = next((v for k, v in VIP_GAME_CATALOG.items() if k.lower() == g.strip().lower()), None)
        if hit is None:
            print(f"[SKIP] Неизвестная игра: {g}")
            continue
        selected.append(hit)

    if dry_run:
        total = sum(len(x.tiers) for x in selected)
        print(f"[DRY_RUN] Игр: {len(selected)}, лотов к публикации: {total}")
        for item in selected:
            for hrs, price in item.tiers:
                summary, _, _, _ = _build_copy(item.name, hrs)
                print(f"  - sub={item.sub_id} | {price:.2f} ₽ | {summary}")
        return

    bot = Bot(golden_key=golden_key)
    await bot.update()
    prof = await bot.get_profile_page(bot.userid)
    existing_titles: set[str] = set()
    for sub_map in (getattr(prof, "offers", None) or {}).values():
        if not isinstance(sub_map, dict):
            continue
        for offers in sub_map.values():
            for off in offers:
                t = (getattr(off, "title", None) or "").strip().lower()
                if t:
                    existing_titles.add(t)

    created = 0
    skipped = 0
    for item in selected:
        for hrs, price in item.tiers:
            summary, desc, en_summary, en_desc = _build_copy(item.name, hrs)
            if summary.strip().lower() in existing_titles:
                skipped += 1
                continue
            await asyncio.sleep(0.85)
            fields = await bot.get_offer_fields(SubcategoryType.OFFERS, item.sub_id)
            fields.fields_dict["active"] = "on"
            fields.fields_dict["price"] = f"{price:.2f}"
            fields.fields_dict["amount"] = "10000"
            fields.fields_dict["fields[type]"] = _pick_type_option(fields.raw_source)
            if "fields[method]" in fields.fields_dict:
                fields.fields_dict["fields[method]"] = _pick_method_option(fields.raw_source)
            if item.other_game_name and "fields[game]" in fields.fields_dict:
                fields.fields_dict["fields[game]"] = _pick_game_option(fields.raw_source, item.other_game_name)
            if "fields[name][ru]" in fields.fields_dict:
                fields.fields_dict["fields[name][ru]"] = f"VIP {item.name}"
            if "fields[name][en]" in fields.fields_dict:
                fields.fields_dict["fields[name][en]"] = f"VIP {item.name}"
            fields.fields_dict["fields[summary][ru]"] = summary
            fields.fields_dict["fields[summary][en]"] = en_summary
            fields.fields_dict["fields[desc][ru]"] = desc
            fields.fields_dict["fields[desc][en]"] = en_desc
            for k, val in list(fields.fields_dict.items()):
                if k.startswith("fields[") and not val and k not in {"fields[payment_msg][ru]", "fields[payment_msg][en]"}:
                    opts = _select_options(fields.raw_source, k)
                    if opts:
                        fields.fields_dict[k] = opts[0]
            try:
                await bot.save_offer_fields(fields)
                existing_titles.add(summary.strip().lower())
                created += 1
                print(f"[OK #{created}] {item.name} ({hrs}ч @ {price:.2f} ₽)")
            except Exception as exc:
                print(f"[ERR] {item.name} ({hrs}ч): {exc} | {getattr(exc, 'fields', {})}")
    print(f"DONE: опубликовано {created} лотов, пропущено дублей: {skipped}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", required=True, help="CSV список игр из VIP_GAME_CATALOG или 'ALL'")
    parser.add_argument("--publish", action="store_true", help="Реально выставить лоты на FunPay")
    args = parser.parse_args()
    games = list(VIP_GAME_CATALOG.keys()) if args.games.strip().upper() == "ALL" else args.games.split(",")
    asyncio.run(publish_lots(games, dry_run=not args.publish))


if __name__ == "__main__":
    main()
