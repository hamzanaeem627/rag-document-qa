"""rag_document_qa: a small, dependency-light Retrieval-Augmented Generation engine.

Pipeline:
  1. Chunk documents into overlapping passages.
  2. Index passages with TF-IDF.
  3. Retrieve the top-k passages for a question (cosine similarity).
  4. Generate an answer with a pluggable LLM. The default LLM is an *extractive*
     local fallback (no API key, fully offline). Swap in any real LLM by passing
     an object with a `.complete(prompt) -> str` method.

This mirrors how production RAG systems work (retriever + generator) while staying
runnable anywhere with just scikit-learn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, chunk_size: int = 60, overlap: int = 15) -> list[str]:
    """Split text into overlapping word-window chunks."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


# --------------------------------------------------------------------------- #
# LLM interface (pluggable)
# --------------------------------------------------------------------------- #
class LLM(Protocol):
    def complete(self, prompt: str) -> str: ...


class ExtractiveLLM:
    """Offline fallback 'generator': returns the most relevant sentences from the
    retrieved context. Not a real language model, but gives grounded answers with
    zero dependencies so the whole pipeline runs anywhere."""

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def complete(self, prompt: str) -> str:
        # The prompt embeds CONTEXT and QUESTION; pull them back out.
        context = _between(prompt, "CONTEXT:", "QUESTION:")
        question = _between(prompt, "QUESTION:", None)
        sentences = re.split(r"(?<=[.!?])\s+", context.strip())
        if not sentences:
            return "I don't have enough information to answer that."
        q_terms = set(re.findall(r"[a-z]+", question.lower()))
        scored = []
        for s in sentences:
            s_terms = set(re.findall(r"[a-z]+", s.lower()))
            overlap = len(q_terms & s_terms)
            scored.append((overlap, s))
        scored.sort(key=lambda x: -x[0])
        best = [s for score, s in scored[:self.max_sentences] if score > 0]
        if not best:
            return "I couldn't find that in the provided documents."
        return " ".join(best)


def _between(text: str, start: str, end: str | None) -> str:
    i = text.find(start)
    if i < 0:
        return text
    i += len(start)
    j = text.find(end, i) if end else len(text)
    if j < 0:
        j = len(text)
    return text[i:j].strip()


PROMPT_TEMPLATE = (
    "Answer the question using only the context below.\n\n"
    "CONTEXT:\n{context}\n\n"
    "QUESTION: {question}\n\nANSWER:"
)


# --------------------------------------------------------------------------- #
# RAG engine
# --------------------------------------------------------------------------- #
@dataclass
class RagEngine:
    chunk_size: int = 60
    overlap: int = 15
    top_k: int = 3
    llm: LLM = field(default_factory=ExtractiveLLM)
    _chunks: list[str] = field(default_factory=list, init=False)
    _vectorizer: TfidfVectorizer | None = field(default=None, init=False)
    _matrix: object = field(default=None, init=False)

    def index(self, documents: list[str]) -> "RagEngine":
        self._chunks = []
        for doc in documents:
            self._chunks.extend(chunk_text(doc, self.chunk_size, self.overlap))
        if not self._chunks:
            raise ValueError("No text to index.")
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._chunks)
        return self

    def num_chunks(self) -> int:
        return len(self._chunks)

    def retrieve(self, question: str, top_k: int | None = None) -> list[tuple[str, float]]:
        if self._vectorizer is None:
            raise RuntimeError("Call index() before retrieve().")
        k = top_k or self.top_k
        q_vec = self._vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [(self._chunks[i], float(sims[i])) for i in order if sims[i] > 0]

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question)
        context = "\n".join(chunk for chunk, _ in hits)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        response = self.llm.complete(prompt)
        return {
            "question": question,
            "answer": response,
            "sources": hits,
            "num_chunks_indexed": len(self._chunks),
        }
