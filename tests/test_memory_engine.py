import asyncio
from pathlib import Path

from src.ai_client import AIResponse
from src.memory_engine import SmartMemoryEngine
from src.memory_store import MemoryStore


class _FakeAIClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def complete(self, messages, **kwargs):
        return AIResponse(text=self._responses.pop(0), model="fake-model")


def test_smart_retrieval_picks_relevant_global_tips_and_buyer_facts(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem.db")
    try:
        store.add_memory(
            scope="buyer",
            buyer_key="b1",
            fact_key="region",
            content="Регион PSN — Турция",
            tags=["psn", "турция"],
            importance=5,
        )
        store.add_memory(
            scope="global",
            buyer_key=None,
            fact_key="psn_turkey_tip",
            content="Для турецкого PSN пополнение через подарочную карту работает быстрее.",
            tags=["psn", "турция", "пополнение"],
            importance=4,
        )
        store.add_memory(
            scope="global",
            buyer_key=None,
            fact_key="minecraft_tip",
            content="Для Minecraft нужен вход через Microsoft аккаунт.",
            tags=["minecraft", "microsoft"],
            importance=3,
        )

        engine = SmartMemoryEngine(store, _FakeAIClient([]))
        retrieved = engine.retrieve(
            buyer_key="b1",
            query_text="Хочу пополнить турецкий PSN аккаунт, как лучше?",
        )
        assert len(retrieved.buyer_memories) == 1
        assert [m.fact_key for m in retrieved.global_memories] == ["psn_turkey_tip"]
    finally:
        store.close()


def test_extract_and_apply_handles_add_update_delete_and_fences(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem.db")
    try:
        old = store.add_memory(
            scope="buyer",
            buyer_key="b1",
            fact_key="region",
            content="Регион Украина",
            tags=["украина"],
            importance=4,
        )
        temp = store.add_memory(
            scope="buyer",
            buyer_key="b1",
            fact_key="old_issue",
            content="Не приходил код",
            tags=["код"],
            importance=2,
        )

        llm_json = f"""```json
        {{
          "operations": [
            {{"action": "update", "scope": "buyer", "target_id": {old.id}, "fact_key": "region", "content": "Регион Турция", "tags": ["турция"], "importance": 5}},
            {{"action": "delete", "scope": "buyer", "target_id": {temp.id}}},
            {{"action": "add", "scope": "global", "target_id": null, "fact_key": "activation_tip", "content": "Если код не проходит сразу — подождать 2 минуты и перезайти", "tags": ["активация", "код"], "importance": 4}}
          ]
        }}
        ```"""
        engine = SmartMemoryEngine(store, _FakeAIClient([llm_json]))
        applied = asyncio.run(
            engine.extract_and_apply(
                buyer_key="b1",
                recent_messages=[],
                latest_user_text="Я перешёл на турецкий регион, а старая проблема с кодом уже решена.",
                latest_assistant_text="Отлично, учту!",
            )
        )
        assert len(applied) == 3
        updated_old = store.get_memory(old.id)
        assert updated_old is not None and updated_old.content == "Регион Турция"
        assert store.get_memory(temp.id) is None
        assert len(store.list_memories(scope="global")) == 1
    finally:
        store.close()
