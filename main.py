"""Entrypoint for FunPay AI Assistant, Telegram simulator bot, and CLI."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path


def _ensure_dependencies() -> None:
    """Install requirements automatically if container skipped pip install."""
    required_modules = ("openai", "funpaybotengine", "aiogram", "dotenv", "psycopg2")
    missing = [m for m in required_modules if importlib.util.find_spec(m) is None]
    if not missing:
        return
    req_file = Path(__file__).resolve().parent / "requirements.txt"
    if not req_file.exists():
        return

    import shutil
    import site

    print(f"[bootstrap] Installing missing dependencies ({', '.join(missing)})...", flush=True)

    # 1. Try uv if preinstalled in container (common for /opt/venv images)
    uv_bin = shutil.which("uv")
    if uv_bin:
        try:
            subprocess.check_call([uv_bin, "pip", "install", "--python", sys.executable, "-r", str(req_file)])
            return
        except subprocess.CalledProcessError as exc:
            print(f"[bootstrap] uv install failed: {exc}", flush=True)

    # 2. Bootstrap pip inside venv via stdlib ensurepip if pip is missing
    if importlib.util.find_spec("pip") is None:
        try:
            subprocess.check_call([sys.executable, "-m", "ensurepip", "--default-pip"])
        except subprocess.CalledProcessError as exc:
            print(f"[bootstrap] ensurepip failed: {exc}", flush=True)

    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", str(req_file)]
        try:
            subprocess.check_call(cmd)
            return
        except subprocess.CalledProcessError:
            subprocess.check_call([*cmd, "--user"])
            return

    # 3. Fallback: use system pip/python3 into current venv site-packages
    target_dir = site.getsitepackages()[0]
    for candidate in (
        [shutil.which("pip3") or "", "install", "--no-cache-dir", "--target", target_dir, "-r", str(req_file)],
        [shutil.which("pip") or "", "install", "--no-cache-dir", "--target", target_dir, "-r", str(req_file)],
        ["/usr/local/bin/python", "-m", "pip", "install", "--no-cache-dir", "--target", target_dir, "-r", str(req_file)],
    ):
        if candidate[0] and Path(candidate[0]).exists():
            try:
                subprocess.check_call(candidate)
                return
            except subprocess.CalledProcessError as exc:
                print(f"[bootstrap] fallback pip failed: {exc}", flush=True)

    raise RuntimeError("Could not install requirements automatically inside container")


_ensure_dependencies()

from src.ai_client import AIClient
from src.assistant import FunPayAIAssistant
from src.bridge import FunPayTelegramBridge
from src.config import Settings
from src.funpay_runner import FunPayBotRunner
from src.memory_store import MemoryStore
from src.shop_sync import sync_profile_lots
from src.telegram_bot import TelegramAssistantBot


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_memory_summary(store: MemoryStore, buyer_key: str) -> None:
    buyer_mems = store.list_memories(scope="buyer", buyer_key=buyer_key)
    global_mems = store.list_memories(scope="global")
    print(f"\n--- Память о покупателе ({buyer_key}) ---")
    if not buyer_mems:
        print("  (пока пусто)")
    for m in buyer_mems:
        print(f"  #{m.id} [imp={m.importance}, recalls={m.recall_count}] {m.fact_key}: {m.content} (tags={list(m.tags)})")
    print("\n--- Общие фишки магазина (global) ---")
    if not global_mems:
        print("  (пока пусто)")
    for m in global_mems:
        print(f"  #{m.id} [imp={m.importance}, recalls={m.recall_count}] {m.fact_key}: {m.content} (tags={list(m.tags)})")
    print()


async def run_cli(settings: Settings) -> None:
    """Interactive terminal simulator to test AI responses and ChatGPT-like smart memory."""
    store = MemoryStore(settings.memory_db_path, database_url=settings.database_url)
    ai = AIClient(settings)
    assistant = FunPayAIAssistant(settings, store, ai)

    current_buyer = "demo_artem"
    current_name = "Артём"
    print("=== FunPay AI Assistant — Локальный тест-режим ===")
    print(f"Модель: {settings.ai_model} (резерв: {', '.join(settings.ai_fallback_models) or 'нет'})")
    print("Команды:")
    print("  /buyer <имя>     — переключиться на другого покупателя (проверить изоляцию памяти)")
    print("  /memory          — показать сохранённую память текущего покупателя и фишки магазина")
    print("  /tip <текст>     — вручную добавить общую фишку магазина в global-память")
    print("  /del <id>        — удалить запись памяти по ID")
    print("  /forget          — очистить память текущего покупателя")
    print("  /exit            — выход\n")

    try:
        while True:
            try:
                user_text = await asyncio.to_thread(input, f"[{current_name}] > ")
            except EOFError:
                break
            text = user_text.strip()
            if not text:
                continue

            if text in {"/exit", "/quit"}:
                break
            if text.startswith("/buyer "):
                name = text[7:].strip()
                if name:
                    current_name = name
                    current_buyer = f"cli_{name.lower()}"
                    print(f"Переключено на покупателя: {current_name} (key={current_buyer})\n")
                continue
            if text == "/memory":
                _print_memory_summary(store, current_buyer)
                continue
            if text.startswith("/tip "):
                tip = text[5:].strip()
                if tip:
                    rec = store.add_memory(
                        scope="global",
                        buyer_key=None,
                        fact_key=f"manual_tip_{int(asyncio.get_running_loop().time())}",
                        content=tip,
                        tags=[],
                        importance=4,
                    )
                    print(f"Добавлена общая фишка #{rec.id}: {rec.content}\n")
                continue
            if text.startswith("/del "):
                try:
                    mem_id = int(text[5:].strip())
                    ok = store.delete_memory(mem_id)
                    print("Удалено.\n" if ok else "Запись не найдена.\n")
                except ValueError:
                    print("Укажите числовой ID: /del 3\n")
                continue
            if text == "/forget":
                cnt = store.clear_buyer_memories(current_buyer)
                print(f"Удалено записей о покупателе {current_name}: {cnt}\n")
                continue

            outcome = await assistant.handle_buyer_message(
                buyer_key=current_buyer,
                chat_id=current_buyer,
                buyer_name=current_name,
                user_text=text,
            )
            print(f"\n[Бот | {outcome.model_used} | вспомнил: buyer={outcome.recalled_buyer_count}, global={outcome.recalled_global_count}]")
            print(outcome.reply_text)
            if outcome.memory_updates:
                print("  [Умная память обновилась]: " + " | ".join(outcome.memory_updates))
            print()
    finally:
        await ai.close()
        store.close()


async def run_sync(settings: Settings) -> None:
    if not settings.funpay_golden_key:
        raise ValueError("FUNPAY_GOLDEN_KEY не задан в .env")
    from funpaybotengine import Bot

    bot = Bot(golden_key=settings.funpay_golden_key, proxy=settings.funpay_proxy)
    async with bot.session:
        await bot.update()
        catalog_path = settings.shop_knowledge_path.parent / "lots_catalog.md"
        count = await sync_profile_lots(bot, catalog_path)
        print(f"Профиль: {bot.username} (ID={bot.userid})")
        print(f"Синхронизировано лотов в {catalog_path}: {count}")


async def run_services(settings: Settings, *, funpay: bool, telegram: bool) -> None:
    store = MemoryStore(settings.memory_db_path, database_url=settings.database_url)
    ai = AIClient(settings)
    assistant = FunPayAIAssistant(settings, store, ai)
    bridge = FunPayTelegramBridge(settings, store) if (funpay and telegram) else None
    tasks: list[asyncio.Task[None]] = []
    if funpay:
        tasks.append(asyncio.create_task(FunPayBotRunner(settings, assistant, bridge=bridge).run()))
    if telegram:
        tasks.append(asyncio.create_task(TelegramAssistantBot(settings, assistant, bridge=bridge).run()))
    if bridge is not None:
        tasks.append(asyncio.create_task(bridge.daily_report_loop()))
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await ai.close()
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="FunPay AI Assistant + Telegram Simulator")
    parser.add_argument("--cli", action="store_true", help="Интерактивный чат в консоли без FunPay")
    parser.add_argument("--sync", action="store_true", help="Обновить список активных лотов с FunPay")
    parser.add_argument("--tg", action="store_true", help="Запустить только Telegram-бота (режимы + FunPay-симулятор)")
    parser.add_argument("--all", action="store_true", help="Запустить одновременно FunPay-бота и Telegram-бота")
    args = parser.parse_args()

    settings = Settings.from_env()
    _configure_logging(settings.log_level)

    try:
        if args.sync:
            asyncio.run(run_sync(settings))
        elif args.cli:
            asyncio.run(run_cli(settings))
        elif args.tg:
            asyncio.run(run_services(settings, funpay=False, telegram=True))
        elif args.all:
            asyncio.run(run_services(settings, funpay=True, telegram=True))
        else:
            has_tg = bool(settings.telegram_bot_token)
            asyncio.run(run_services(settings, funpay=True, telegram=has_tg))
        return 0
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        return 0
    except Exception as exc:
        logging.getLogger(__name__).error("Критическая ошибка: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
