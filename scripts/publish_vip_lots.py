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


def _build_copy(game: str, hours: int) -> tuple[str, str, str]:
    dl = _dur_label(hours)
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
    en_summary = f"VIP {game} | {dl} | 24/7 AUTO +1H FOR REVIEW"
    return summary[:100], desc, en_summary[:100]


def _pick_type_option(raw_html: str) -> str:
    t = HTMLParser(raw_html)
    opts = []
    for sel in t.css("select[name='fields[type]'] option"):
        val = sel.attributes.get("value") or sel.text(strip=True)
        if val:
            opts.append(val)
    for preferred in ("VIP-сервер", "Услуги", "Прочее"):
        if preferred in opts:
            return preferred
    return opts[0] if opts else "Услуги"


def _pick_method_option(raw_html: str) -> str:
    t = HTMLParser(raw_html)
    for sel in t.css("select[name='fields[method]'] option"):
        val = sel.attributes.get("value") or sel.text(strip=True)
        if val:
            return val
    return "Прочее"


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
                summary, _, _ = _build_copy(item.name, hrs)
                print(f"  - sub={item.sub_id} | {price:.2f} ₽ | {summary}")
        return

    bot = Bot(golden_key=golden_key)
    await bot.update()
    created = 0
    for item in selected:
        for hrs, price in item.tiers:
            await asyncio.sleep(1.0)
            fields = await bot.get_offer_fields(SubcategoryType.OFFERS, item.sub_id)
            summary, desc, en_summary = _build_copy(item.name, hrs)
            fields.fields_dict["active"] = "on"
            fields.fields_dict["price"] = f"{price:.2f}"
            fields.fields_dict["amount"] = "100"
            fields.fields_dict["fields[type]"] = _pick_type_option(fields.raw_source)
            if "fields[method]" in fields.fields_dict:
                fields.fields_dict["fields[method]"] = _pick_method_option(fields.raw_source)
            if item.other_game_name and "fields[game]" in fields.fields_dict:
                fields.fields_dict["fields[game]"] = item.other_game_name
            if "fields[name][ru]" in fields.fields_dict:
                fields.fields_dict["fields[name][ru]"] = f"VIP {item.name}"
            if "fields[name][en]" in fields.fields_dict:
                fields.fields_dict["fields[name][en]"] = f"VIP {item.name}"
            fields.fields_dict["fields[summary][ru]"] = summary
            fields.fields_dict["fields[summary][en]"] = en_summary
            fields.fields_dict["fields[desc][ru]"] = desc
            fields.fields_dict["fields[desc][en]"] = desc
            await bot.save_offer_fields(fields)
            created += 1
            print(f"[OK #{created}] {item.name} ({hrs}ч @ {price:.2f} ₽)")
    print(f"DONE: опубликовано {created} лотов.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", required=True, help="CSV список игр из VIP_GAME_CATALOG или 'ALL'")
    parser.add_argument("--publish", action="store_true", help="Реально выставить лоты на FunPay")
    args = parser.parse_args()
    games = list(VIP_GAME_CATALOG.keys()) if args.games.strip().upper() == "ALL" else args.games.split(",")
    asyncio.run(publish_lots(games, dry_run=not args.publish))


if __name__ == "__main__":
    main()
