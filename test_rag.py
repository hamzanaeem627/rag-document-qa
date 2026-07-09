"""Tests for the RAG engine (run with: pytest)."""
from rag import RagEngine, ExtractiveLLM, chunk_text


DOC = (
    "Retrieval augmented generation combines a retriever and a generator. "
    "The retriever finds relevant passages. The generator writes the answer. "
    "Chunking splits long documents into overlapping passages."
)


def test_chunking_overlaps():
    chunks = chunk_text("one two three four five six", chunk_size=3, overlap=1)
    assert chunks[0] == "one two three"
    assert len(chunks) >= 2


def test_chunking_empty():
    assert chunk_text("") == []


def test_index_and_retrieve():
    engine = RagEngine(chunk_size=8, overlap=2, top_k=2).index([DOC])
    hits = engine.retrieve("what does the retriever do")
    assert hits, "expected at least one retrieved chunk"
    assert hits[0][1] > 0  # positive similarity


def test_answer_is_grounded():
    engine = RagEngine(chunk_size=8, overlap=2, top_k=2).index([DOC])
    result = engine.answer("what does the retriever do")
    assert "retriever" in result["answer"].lower() or "passages" in result["answer"].lower()
    assert result["sources"]


def test_extractive_llm_handles_no_match():
    llm = ExtractiveLLM()
    out = llm.complete("CONTEXT:\nCats are animals.\n\nQUESTION: quantum chromodynamics")
    assert isinstance(out, str) and out


def test_index_requires_text():
    try:
        RagEngine().index([""])
        assert False, "should have raised"
    except ValueError:
        pass
