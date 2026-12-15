from pathlib import Path

from src.memory_store import MemoryStore


def test_buyer_and_global_memory_crud(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem.db")
    try:
        store.upsert_buyer("u1", username="Artem", user_id=101, chat_id="555")
        m1 = store.add_memory(
            scope="buyer",
            buyer_key="u1",
            fact_key="platform",
            content="Играет на PS5",
            tags=["ps5", "консоль"],
            importance=5,
        )
        m2 = store.add_memory(
            scope="global",
            buyer_key=None,
            fact_key="steam_kz_tip",
            content="При ошибке региона КЗ помогает перезаход в клиент Steam.",
            tags=["steam", "казахстан"],
            importance=4,
        )

        assert len(store.list_memories(scope="buyer", buyer_key="u1")) == 1
        assert len(store.list_memories(scope="buyer", buyer_key="u2")) == 0
        assert len(store.list_memories(scope="global")) == 1

        updated = store.update_memory(m1.id, content="Играет на PS5 Pro")
        assert updated is not None and updated.content == "Играет на PS5 Pro"

        store.mark_recalled([m1.id, m2.id])
        reloaded = store.get_memory(m1.id)
        assert reloaded is not None and reloaded.recall_count == 1

        assert store.delete_memory(m2.id) is True
        assert store.list_memories(scope="global") == []
    finally:
        store.close()


def test_dedup_funpay_message_ids(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem.db")
    try:
        assert store.add_message(
            buyer_key="u1", chat_id="c1", role="user", text="Привет", funpay_msg_id=999
        )
        assert not store.add_message(
            buyer_key="u1", chat_id="c1", role="user", text="Привет", funpay_msg_id=999
        )
        assert store.has_funpay_message(999)
    finally:
        store.close()
