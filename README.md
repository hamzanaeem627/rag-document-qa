# 📚 RAG Document Q&A

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> A lightweight **Retrieval-Augmented Generation** engine that answers questions from your own documents — grounded, source-cited, and fully runnable offline (no API keys).

Part of [Hamza Naeem's AI portfolio](https://hamzanaeem627.com).

## ✨ Features

- **Real RAG pipeline** — chunking → TF-IDF retrieval → answer generation, the same
  architecture used in production systems.
- **Pluggable LLM** — ships with an offline extractive generator so it runs anywhere;
  drop in any real LLM by passing an object with a `.complete(prompt)` method.
- **Source-grounded answers** — every answer reports the relevance of its top source.
- **Tested** — a `pytest` suite covers chunking, retrieval, and answering.

## 🚀 Quick start

```bash
git clone https://github.com/hamzanaeem627/rag-document-qa.git
cd rag-document-qa
pip install -r requirements.txt

# Ask a one-off question about the sample docs:
python app.py --docs docs/ --ask "What are the two main components of a RAG pipeline?"

# Or start an interactive session over your own .txt files:
python app.py --docs path/to/your/docs/
```

## 💡 Example

```
Q: What are the two main components of a RAG pipeline?
A: A typical RAG pipeline has two main components... the retriever finds relevant
   passages and the generator produces a natural language answer.
   (top source relevance: 0.33)
```

## 🔌 Using a real LLM

```python
from rag import RagEngine

class MyLLM:
    def complete(self, prompt: str) -> str:
        ...  # call OpenAI / Anthropic / a local model here

engine = RagEngine(llm=MyLLM()).index(my_documents)
print(engine.answer("your question")["answer"])
```

## 🧪 Tests

```bash
pytest
```

## 🗂️ Structure

```
rag.py          # RAG engine: chunking, retrieval, pluggable LLM
app.py          # CLI (index a folder, ask questions)
docs/           # sample documents
test_rag.py     # pytest suite
```

## 👤 About

Built by **Hamza Naeem** — AI Engineer.
[Portfolio](https://hamzanaeem627.com) · [LinkedIn](https://www.linkedin.com/in/hamzanaeem627/) · [GitHub](https://github.com/hamzanaeem627)

## 📄 License

MIT
