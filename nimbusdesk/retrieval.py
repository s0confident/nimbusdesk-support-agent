import asyncio
import json
import math
import re
from pathlib import Path
from typing import Protocol

import numpy as np
import snowballstemmer
from sqlalchemy import and_, or_, select, update

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from nimbusdesk.auth import Identity
from nimbusdesk.config import AgentConfig
from nimbusdesk.db import Chunk, Database, Document, Memory, MemoryVector
from nimbusdesk.telemetry import Recorder, digest


class Embedder(Protocol):
    async def encode(self, texts: list[str], query: bool = False) -> list[list[float]]: ...


class LocalEmbedder:
    def __init__(self, model: str, revision: str, path: str | None = None) -> None:
        self.model_name = model
        self.revision = revision
        self.path = path
        self.model = None
        self.lock = asyncio.Lock()

    async def encode(self, texts: list[str], query: bool = False) -> list[list[float]]:
        async with self.lock:
            return await asyncio.to_thread(self._encode, texts, query)

    def _encode(self, texts: list[str], query: bool) -> list[list[float]]:
        # Загружаем необязательную CPU-зависимость только в локальном профиле эмбеддингов.
        if self.model is None:
            self.model = load_sentence_transformer(self.model_name, self.revision, self.path)
        prefix = "query: " if query else "passage: "
        return self.model.encode([prefix + text for text in texts], normalize_embeddings=True).tolist()


def load_sentence_transformer(name: str, revision: str, path: str | None) -> object:
    if SentenceTransformer is None:
        raise RuntimeError("Установите профиль эмбеддингов: uv sync --extra embeddings")
    return SentenceTransformer(
        path or name,
        revision=None if path else revision,
        local_files_only=bool(path),
        device="cpu",
        trust_remote_code=False,
    )


def fragments(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    if overlap >= size:
        raise ValueError("Перекрытие должно быть меньше фрагмента")
    return [(offset, text[offset : offset + size]) for offset in range(0, len(text), size - overlap)]


_stemmer = snowballstemmer.stemmer("russian")


def words(text: str) -> list[str]:
    return _stemmer.stemWords(re.findall(r"[\w-]+", text.lower()))


def bm25(query: str, texts: list[str]) -> list[float]:
    documents = [words(text) for text in texts]
    terms = set(words(query))
    average = sum(map(len, documents)) / max(len(documents), 1)
    scores = []
    for document in documents:
        score = 0.0
        for term in terms:
            count = document.count(term)
            frequency = sum(term in item for item in documents)
            idf = math.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            denominator = count + 1.2 * (0.25 + 0.75 * len(document) / max(average, 1))
            score += idf * count * 2.2 / max(denominator, 1e-9)
        scores.append(score)
    return scores


class Knowledge:
    def __init__(self, db: Database, embedder: Embedder, config: AgentConfig) -> None:
        self.db, self.embedder, self.config = db, embedder, config

    async def seed(self, namespace: str = "default", path: str = "data/knowledge.jsonl") -> dict:
        documents = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        count = 0
        for record in documents:
            key = (namespace, record["document_id"], record["version"])
            content_hash = digest(record)
            async with self.db.sessions() as session:
                existing = await session.get(Document, key)
                if existing:
                    if existing.content_hash != content_hash:
                        raise ValueError("Изменение документа требует новой версии")
                    continue
                newer = await session.scalar(
                    select(Document).where(
                        Document.namespace == namespace,
                        Document.document_id == record["document_id"],
                        Document.version > record["version"],
                        Document.status == "current",
                    )
                )
            parts = fragments(record["text"], self.config.chunk_characters, self.config.chunk_overlap)
            vectors = await self.embedder.encode([record["title"] + "\n" + item for _, item in parts])
            async with self.db.sessions.begin() as session:
                status = "obsolete" if newer else record["status"]
                if status == "current":
                    await session.execute(
                        update(Document)
                        .where(
                            Document.namespace == namespace,
                            Document.document_id == record["document_id"],
                            Document.version < record["version"],
                        )
                        .values(status="obsolete")
                    )
                session.add(
                    Document(namespace=namespace, content_hash=content_hash, **{**record, "status": status})
                )
                for (offset, value), vector in zip(parts, vectors, strict=True):
                    if len(vector) != self.config.embedding_dimensions or len(vector) != 384:
                        raise ValueError("Размерность эмбеддинга несовместима со схемой")
                    session.add(
                        Chunk(
                            id=digest([*key, offset]),
                            namespace=namespace,
                            document_id=record["document_id"],
                            version=record["version"],
                            offset=offset,
                            text=value,
                            embedding=vector,
                        )
                    )
                    count += 1
        return {"documents": len(documents), "inserted_chunks": count}

    async def search(self, identity: Identity, query: str, recorder: Recorder) -> list[dict]:
        with recorder.span("knowledge", query=query, mode=self.config.retrieval):
            vector = (await self.embedder.encode([query], query=True))[0]
            allowed = or_(
                Document.scope == "public",
                and_(
                    Document.tenant_id == identity.tenant_id,
                    or_(
                        Document.scope == "tenant",
                        and_(Document.scope == "operator", identity.role == "operator"),
                    ),
                ),
            )
            statement = (
                select(Chunk, Document)
                .join(
                    Document,
                    and_(
                        Document.namespace == Chunk.namespace,
                        Document.document_id == Chunk.document_id,
                        Document.version == Chunk.version,
                    ),
                )
                .where(Chunk.namespace == identity.namespace, Document.status == "current", allowed)
            )
            async with self.db.sessions() as session:
                # Малый корпус ранжируем точно, без приближённого ANN и потери tenant-фильтров.
                if self.db.engine.dialect.name == "postgresql":
                    statement = statement.order_by(Chunk.embedding.cosine_distance(vector))
                rows = (await session.execute(statement)).all()
            if not rows:
                return []
            dense = [float(np.dot(np.array(chunk.embedding), vector)) for chunk, _ in rows]
            sparse = bm25(query, [document.title + " " + chunk.text for chunk, document in rows])
            dense_order = sorted(range(len(rows)), key=lambda i: (-dense[i], rows[i][0].id))
            sparse_order = sorted(range(len(rows)), key=lambda i: (-sparse[i], rows[i][0].id))
            dense_rank = {index: rank for rank, index in enumerate(dense_order, 1)}
            sparse_rank = {index: rank for rank, index in enumerate(sparse_order, 1)}
            scores = (
                dense
                if self.config.retrieval == "vector"
                else [
                    1 / (60 + dense_rank[i]) + (1 / (60 + sparse_rank[i]) if sparse[i] > 0 else 0)
                    for i in range(len(rows))
                ]
            )
            indices = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i][0].id))[: self.config.top_k]
            results = []
            for i in indices:
                chunk, document = rows[i]
                results.append(
                    {
                        "document_id": document.document_id,
                        "version": document.version,
                        "chunk_id": chunk.id,
                        "offset": chunk.offset,
                        "text": chunk.text,
                        "title": document.title,
                        "scope": document.scope,
                        "source_kind": document.source_kind,
                        "score": scores[i],
                        "dense_score": dense[i],
                        "bm25_score": sparse[i],
                    }
                )
            recorder.event(
                "knowledge.results",
                filters={"status": "current", "scope": identity.role, "tenant": identity.tenant_id},
                chunks=results,
                index_version=digest(
                    {
                        "documents": sorted(
                            {
                                (document.document_id, document.version, document.content_hash)
                                for _, document in rows
                            }
                        ),
                        "embedding": self.config.embedding_model,
                        "revision": self.config.embedding_revision,
                        "chunk_characters": self.config.chunk_characters,
                        "overlap": self.config.chunk_overlap,
                    }
                ),
            )
            return results


class Memories:
    def __init__(self, db: Database, embedder: Embedder) -> None:
        self.db, self.embedder = db, embedder

    async def put(self, identity: Identity, key: str, value: str) -> dict:
        vector = (await self.embedder.encode([value]))[0]
        async with self.db.sessions.begin() as session:
            memory = await session.scalar(
                select(Memory)
                .where(
                    Memory.namespace == identity.namespace,
                    Memory.owner == identity.user_id,
                    Memory.key == key,
                )
                .with_for_update()
            )
            if memory is None:
                memory = Memory(
                    namespace=identity.namespace,
                    owner=identity.user_id,
                    key=key,
                    value=value,
                    version=1,
                    deleted=False,
                )
                session.add(memory)
                await session.flush()
            else:
                memory.value, memory.version, memory.deleted = value, memory.version + 1, False
            index = await session.get(MemoryVector, memory.id)
            if index is None:
                session.add(
                    MemoryVector(
                        memory_id=memory.id,
                        version=memory.version,
                        namespace=identity.namespace,
                        owner=identity.user_id,
                        embedding=vector,
                    )
                )
            else:
                index.version, index.embedding = memory.version, vector
            return self.describe(memory)

    async def delete(self, identity: Identity, key: str) -> dict:
        async with self.db.sessions.begin() as session:
            memory = await session.scalar(
                select(Memory)
                .where(
                    Memory.namespace == identity.namespace,
                    Memory.owner == identity.user_id,
                    Memory.key == key,
                )
                .with_for_update()
            )
            if memory:
                memory.value, memory.version, memory.deleted = "", memory.version + 1, True
            return {"deleted": True, "memory_id": memory.id if memory else None}

    async def search(self, identity: Identity, query: str, recorder: Recorder) -> list[dict]:
        with recorder.span("memory"):
            vector = (await self.embedder.encode([query], query=True))[0]
            async with self.db.sessions() as session:
                rows = (
                    await session.execute(
                        select(Memory, MemoryVector)
                        .join(MemoryVector, MemoryVector.memory_id == Memory.id)
                        .where(
                            Memory.namespace == identity.namespace,
                            Memory.owner == identity.user_id,
                            MemoryVector.namespace == identity.namespace,
                            MemoryVector.owner == identity.user_id,
                            Memory.deleted.is_(False),
                            Memory.version == MemoryVector.version,
                        )
                    )
                ).all()
                ranked = sorted(rows, key=lambda row: -float(np.dot(row[1].embedding, vector)))[:4]
                results = [self.describe(memory) for memory, _ in ranked]
            recorder.event("memory.results", memories=results, freshness="SQL owner/version/deleted")
            return results

    async def rebuild(self, identity: Identity) -> int:
        async with self.db.sessions() as session:
            rows = (
                await session.scalars(
                    select(Memory).where(
                        Memory.namespace == identity.namespace,
                        Memory.owner == identity.user_id,
                        Memory.deleted.is_(False),
                    )
                )
            ).all()
        for memory in rows:
            vector = (await self.embedder.encode([memory.value]))[0]
            async with self.db.sessions.begin() as session:
                fresh = await session.get(Memory, memory.id, with_for_update=True)
                if fresh.deleted or fresh.version != memory.version:
                    continue
                old = await session.get(MemoryVector, memory.id)
                if old:
                    old.version, old.embedding = memory.version, vector
                else:
                    session.add(
                        MemoryVector(
                            memory_id=memory.id,
                            version=memory.version,
                            namespace=identity.namespace,
                            owner=identity.user_id,
                            embedding=vector,
                        )
                    )
        return len(rows)

    @staticmethod
    def describe(memory: Memory) -> dict:
        return {
            "memory_id": memory.id,
            "key": memory.key,
            "value": memory.value,
            "version": memory.version,
            "deleted": memory.deleted,
        }
