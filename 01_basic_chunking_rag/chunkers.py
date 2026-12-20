"""Chunking strategies compared side-by-side in RAG interviews.

1. FixedSizeChunker: predictable token/char windows with overlap (fast, can split sentences)
2. RecursiveCharacterChunker: respects paragraph -> sentence -> line -> word boundaries
3. SemanticChunker: groups sentences while embedding similarity stays above a breakpoint
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from shared.math_utils import cosine_similarity, split_sentences
from shared.providers import BaseEmbedder, HashDenseEmbedder
from shared.schemas import Chunk, Document


class BaseChunker(ABC):
    """Contract for document chunkers."""

    name: str

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Split a single Document into ordered Chunk instances."""

    def chunk_many(self, documents: Sequence[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk(doc))
        return chunks


class FixedSizeChunker(BaseChunker):
    """Sliding character-window chunker with overlap."""

    name = "fixed_size"

    def __init__(self, chunk_size: int = 280, overlap: int = 60) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content.strip()
        if not text:
            return []
        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"c{idx:02d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        text=piece,
                        start_char=start,
                        end_char=end,
                        metadata={**document.metadata, "chunker": self.name},
                        chunk_index=idx,
                    )
                )
                idx += 1
            if end == len(text):
                break
            start += step
        return chunks


class RecursiveCharacterChunker(BaseChunker):
    """Boundary-aware chunker (paragraphs -> sentences -> spaces -> chars)."""

    name = "recursive"

    def __init__(
        self,
        chunk_size: int = 320,
        overlap_sentences: int = 1,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.chunk_size = chunk_size
        self.overlap_sentences = overlap_sentences

    def _split_long_unit(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        parts: list[str] = []
        words = text.split()
        current: list[str] = []
        length = 0
        for word in words:
            extra = len(word) + (1 if current else 0)
            if current and length + extra > self.chunk_size:
                parts.append(" ".join(current))
                current = [word]
                length = len(word)
            else:
                current.append(word)
                length += extra
        if current:
            parts.append(" ".join(current))
        return parts

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content.strip()
        if not text:
            return []

        units: list[str] = []
        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            for sent in split_sentences(para):
                units.extend(self._split_long_unit(sent))

        chunks: list[Chunk] = []
        buf: list[str] = []
        buf_len = 0
        idx = 0
        cursor = 0

        for unit in units:
            extra = len(unit) + (1 if buf else 0)
            if buf and buf_len + extra > self.chunk_size:
                chunk_text = " ".join(buf)
                start = text.find(buf[0], cursor)
                if start == -1:
                    start = cursor
                end = min(len(text), start + len(chunk_text))
                chunks.append(
                    Chunk(
                        chunk_id=f"c{idx:02d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                        metadata={**document.metadata, "chunker": self.name},
                        chunk_index=idx,
                    )
                )
                idx += 1
                overlap = buf[-self.overlap_sentences :] if self.overlap_sentences > 0 else []
                buf = list(overlap)
                buf_len = sum(len(s) for s in buf) + max(0, len(buf) - 1)
                cursor = max(cursor, start)

            buf.append(unit)
            buf_len += len(unit) + (1 if len(buf) > 1 else 0)

        if buf:
            chunk_text = " ".join(buf)
            start = text.find(buf[0], cursor)
            if start == -1:
                start = cursor
            end = min(len(text), start + len(chunk_text))
            chunks.append(
                Chunk(
                    chunk_id=f"c{idx:02d}",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata={**document.metadata, "chunker": self.name},
                    chunk_index=idx,
                )
            )
        return chunks


class SemanticChunker(BaseChunker):
    """Groups adjacent sentences until cosine similarity drops below threshold.

    Interview note: avoids splitting a single topic across chunks while keeping
    each chunk below `max_chunk_chars`. Costlier at ingestion time because each
    sentence must be embedded once.
    """

    name = "semantic"

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        similarity_threshold: float = 0.22,
        max_chunk_chars: int = 420,
    ) -> None:
        self.embedder = embedder or HashDenseEmbedder()
        self.similarity_threshold = similarity_threshold
        self.max_chunk_chars = max_chunk_chars

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content.strip()
        if not text:
            return []

        sentences = split_sentences(text)
        if len(sentences) <= 1:
            return [
                Chunk(
                    chunk_id="c00",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=text,
                    start_char=0,
                    end_char=len(text),
                    metadata={**document.metadata, "chunker": self.name},
                    chunk_index=0,
                )
            ]

        embeddings = self.embedder.embed_texts(sentences)
        chunks: list[Chunk] = []
        group: list[str] = [sentences[0]]
        group_len = len(sentences[0])
        idx = 0
        cursor = 0

        for i in range(1, len(sentences)):
            sim = cosine_similarity(embeddings[i - 1], embeddings[i])
            next_sent = sentences[i]
            exceeds_size = group_len + 1 + len(next_sent) > self.max_chunk_chars
            topic_shift = sim < self.similarity_threshold

            if exceeds_size or topic_shift:
                chunk_text = " ".join(group)
                start = text.find(group[0], cursor)
                if start == -1:
                    start = cursor
                end = min(len(text), start + len(chunk_text))
                chunks.append(
                    Chunk(
                        chunk_id=f"c{idx:02d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                        metadata={
                            **document.metadata,
                            "chunker": self.name,
                            "boundary_reason": "max_size" if exceeds_size else "topic_shift",
                            "boundary_sim": round(sim, 3),
                        },
                        chunk_index=idx,
                    )
                )
                idx += 1
                group = [next_sent]
                group_len = len(next_sent)
                cursor = max(cursor, start)
            else:
                group.append(next_sent)
                group_len += 1 + len(next_sent)

        if group:
            chunk_text = " ".join(group)
            start = text.find(group[0], cursor)
            if start == -1:
                start = cursor
            end = min(len(text), start + len(chunk_text))
            chunks.append(
                Chunk(
                    chunk_id=f"c{idx:02d}",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata={**document.metadata, "chunker": self.name},
                    chunk_index=idx,
                )
            )
        return chunks
