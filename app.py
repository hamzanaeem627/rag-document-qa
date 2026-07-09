"""CLI for the RAG document Q&A engine.

Usage:
  python app.py --docs docs/           # index a folder of .txt files
  python app.py --docs docs/ --ask "What is retrieval-augmented generation?"
  python app.py --docs docs/           # then type questions interactively
"""
import argparse
import glob
import os

from rag import RagEngine


def load_docs(path: str) -> list[str]:
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.txt"))
        return [open(f, encoding="utf-8").read() for f in sorted(files)]
    return [open(path, encoding="utf-8").read()]


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG document Q&A")
    ap.add_argument("--docs", default="docs", help="File or folder of .txt documents")
    ap.add_argument("--ask", default="", help="Ask a single question and exit")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    docs = load_docs(args.docs)
    engine = RagEngine(top_k=args.top_k).index(docs)
    print(f"Indexed {engine.num_chunks() if hasattr(engine, 'num_chunks') else len(engine._chunks)} chunks "
          f"from {len(docs)} document(s).\n")

    def show(q: str) -> None:
        result = engine.answer(q)
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}")
        if result["sources"]:
            top_score = result["sources"][0][1]
            print(f"   (top source relevance: {top_score:.2f})")
        print()

    if args.ask:
        show(args.ask)
        return

    print("Ask questions about your documents (blank line or Ctrl-C to quit).")
    try:
        while True:
            q = input("> ").strip()
            if not q:
                break
            show(q)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
