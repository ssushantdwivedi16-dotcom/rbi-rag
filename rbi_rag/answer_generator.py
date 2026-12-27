"""Answer a question using only the retrieved RBI chunks, with citations."""

import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from rbi_rag.retriever import retrieve

load_dotenv()
MODEL = os.getenv("RBI_RAG_MODEL", "claude-haiku-5-5")

SYSTEM_PROMPT = """You answer questions about RBI Directions for commercial banks in India.
Rules:
- Use ONLY the numbered sources given. Never use outside knowledge.
- Cite every claim with its source number, like [1] or [2][3].
- If the sources do not answer the question, reply exactly:
  "I couldn't find this in the RBI Directions I have."
- Be concise: 2-6 sentences, or a short list if the rule has several parts.
- Quote numbers (days, per cent, amounts) exactly as written in the sources."""


def format_sources(hits: list[dict]) -> str:
    """Number each chunk and label it with its document, page and heading."""
    blocks = []
    for n, h in enumerate(hits, start=1):
        label = f"{h['doc_title']}, page {h['page']}"
        if h["heading"]:
            label += f", {h['heading']}"
        blocks.append(f"[{n}] ({label})\n{h['text']}")
    return "\n\n".join(blocks)


def answer(question: str, k: int = 5) -> dict:
    """Retrieve the best chunks, then ask Claude to answer from them."""
    hits = retrieve(question, k=k)
    if not hits:
        return {"answer": "The index is empty. Run the build first.", "sources": []}

    response = Anthropic().messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}",
            }
        ],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    sources = [
        {"n": n, "doc_title": h["doc_title"], "page": h["page"], "heading": h["heading"]}
        for n, h in enumerate(hits, start=1)
    ]
    return {"answer": text, "sources": sources}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How often must a bank update KYC for a high-risk customer?"
    result = answer(question)
    print(f"\nQ: {question}\n")
    print(result["answer"], "\n")
    for s in result["sources"]:
        print(f"  [{s['n']}] {s['doc_title']} | p{s['page']} | {s['heading']}")