# RBI Regulations Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about the **Reserve Bank of India's Directions for Commercial Banks**, citing the exact document, page and section for every claim.

Built from scratch, every stage from PDF parsing to the web interface, and **measured** with a 20-question evaluation set written by a former bank branch manager.

![RBI Regulations Assistant answering a question with cited sources](docs/screenshot.png)

> **Disclaimer:** This is a learning and portfolio project, not legal or compliance advice. RBI amends its Directions often. Always verify an answer against the official Direction on [rbi.org.in](https://www.rbi.org.in) before acting on it.

---

## What it does

Ask a question in plain language, for example:

> *"How quickly must a bank close my credit card after I ask?"*

and get an answer drawn **only** from the RBI Directions, with numbered citations:

> The bank must honour your closure request within **seven working days**, provided you have paid all dues [1]. If it fails to do so, it must pay you a penalty of **₹500 per calendar day of delay** [1]…
>
> [1] Credit Cards and Debit Cards Directions, 2025, page 11, E. Closure of Credit Card

If the Directions don't contain the answer, it says so instead of guessing.

## Corpus

| | |
|---|---|
| Documents | 23 RBI Directions for Commercial Banks (2025, updated to 2026) |
| Pages | 1,999 |
| Chunks | 4,569 (average 109 words, maximum 300) |
| Topics | CRR/SLR, capital adequacy, deposits, credit facilities, cards, credit information, credit risk, IRACP (NPA), stressed assets, wilful defaulters, KYC, responsible business conduct, outsourcing and more |

The PDFs are public and are not stored in this repository. A script downloads them (see [Setup](#setup)).

## Architecture

```
RBI PDFs
   │  pdf_reader.py        PyMuPDF: text page by page
   ▼
Clean text
   │  text_cleaner.py      remove page numbers and repeated headers/footers,
   │                       rejoin lines broken by the PDF layout
   ▼
Labelled chunks
   │  chunker.py           one numbered paragraph = one chunk, labelled with
   │                       document, page, chapter and heading; 300-word cap
   ▼
Embeddings
   │  embedder.py          BAAI/bge-small-en-v1.5 (384 dimensions, local CPU)
   ▼
Vector database
   │  vector_store.py      ChromaDB (cosine similarity, metadata filters)
   ▼
Two-stage retrieval
   │  retriever.py         1. banking glossary expands the query (NPA ↔ non-performing asset)
   │                       2. vector search returns 50 candidates
   │                       3. cross-encoder reranker (ms-marco-MiniLM-L-6-v2) picks the best 5
   ▼
Cited answer
   │  answer_generator.py  Claude answers ONLY from the 5 sources and cites each claim
   ▼
Web interface
      app.py               Streamlit: streaming answer, expandable source cards,
                           search-in-one-document filter
```

### Key design decisions

- **Structure-aware chunking.** RBI writes one rule per numbered paragraph, so the chunker splits there instead of every N words. Each chunk is one complete rule, and its labels make the citation possible ("Chapter I, B. Applicability, para 3"). Sub-points like (a), (b) stay with their parent rule.
- **Labels are embedded with the text.** A paragraph that never mentions its topic still carries it through its heading.
- **Two-stage retrieval.** Vector search is fast but judges meaning roughly. The cross-encoder reads the question and each candidate side by side and is much better at telling "answers the question" from "mentions the topic".
- **Domain glossary.** Regulators write "NPA", customers write "non-performing asset". The glossary adds the other form to the query, so both match.
- **Grounded generation.** The system prompt forbids outside knowledge, requires a citation for every claim, and requires an explicit "not found" reply when the sources don't cover the question.

## Evaluation

Retrieval quality is measured with [`eval/questions.json`](eval/questions.json): 20 questions spread across the documents, each paired with the document and an exact phrase from the correct paragraph. Several are written in customer language on purpose ("break my fixed deposit early", "credit bureaus").

```
python -m rbi_rag.evaluator
```

| Retrieval mode | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| Vector search only | 7/20 | 13/20 | 0.46 |
| **Glossary + vector search + reranker** | **10/20** | **17/20** | **0.63** |

- **Hit@1:** the correct paragraph is the top result.
- **Hit@5:** the correct paragraph is among the 5 passages given to Claude.
- **MRR (mean reciprocal rank):** 1 for rank 1, 0.5 for rank 2, 0.33 for rank 3… averaged.

The reranker improved 8 of the 20 questions and made none worse. Reducing reranker candidates from 100 to 50 gave identical scores, so the faster setting is used.

## Setup

Requires Python 3.10+ and an [Anthropic API key](https://console.anthropic.com). Commands below are for Windows PowerShell.

```powershell
git clone https://github.com/ssushantdwivedi16-dotcom/rbi-rag.git
cd rbi-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Download the 23 RBI Directions into data\raw_pdfs
.\scripts\downloads_pdf.ps1

# 2. Add your API key (this file is ignored by Git)
"ANTHROPIC_API_KEY=your-key-here" | Out-File -Encoding ascii .env

# 3. Build the vector index (one time, about 10-25 minutes on a laptop CPU)
python -m rbi_rag.vector_store build

# 4. Run the web app
streamlit run app.py
```

Other entry points:

```powershell
python -m rbi_rag.answer_generator "Who is a wilful defaulter?"   # answer in the terminal
python -m rbi_rag.retriever                                       # retrieval only, no API call
python -m rbi_rag.evaluator                                       # measure retrieval quality
```

## Project structure

```
rbi-rag/
├── app.py                    Streamlit web interface
├── rbi_rag/
│   ├── pdf_reader.py         read PDFs page by page
│   ├── text_cleaner.py       clean page text
│   ├── chunker.py            labelled, structure-aware chunks + document titles
│   ├── embedder.py           sentence embeddings
│   ├── vector_store.py       ChromaDB build and search
│   ├── retriever.py          glossary + two-stage retrieval
│   ├── answer_generator.py   cited answers from Claude (normal and streaming)
│   └── evaluator.py          Hit@1, Hit@5, MRR
├── eval/questions.json       evaluation set
├── scripts/downloads_pdf.ps1 downloads the RBI PDFs
└── requirements.txt
```

## Lessons learned

1. **Fixed-size chunks cut rules in half.** A rule like "FOIR shall not exceed 50%" split across two chunks can't be retrieved as a whole. Splitting at the document's own numbered paragraphs fixed this.
2. **Measure before tuning.** The first instinct was to judge changes on 3 questions by eye. A 20-question evaluator showed which changes actually helped, and caught that a speed change (100 → 50 candidates) cost nothing.
3. **Diagnose the stage that fails.** For each miss, checking whether the right chunk existed, was labelled correctly, and where it ranked showed that cleaning and chunking were fine and ranking was the problem.
4. **Domain vocabulary matters.** The general-purpose reranker didn't know that NPA means non-performing asset. A small glossary written from banking experience moved the right document to the top.

## Known limitations

- **3 of 20 evaluation questions still miss** the top 5: the NPA definition, account-opening documents for individuals, and approved securities for SLR. All three are wording mismatches between customer and regulator language.
- **Some documents have no detected headings** (for example the IRACP Directions use a heading style the chunker doesn't recognise), so their chunks carry less context.
- **Tables** in the PDFs are extracted as plain text and lose their structure.
- **No automatic updates.** When RBI amends a Direction, the PDFs must be downloaded again and the index rebuilt.
- About 7–9 seconds per answer on a laptop CPU, most of it reranking.

## Roadmap

- Hybrid search (BM25 keywords + embeddings) for exact regulatory terms
- Heading detection for documents without "A. / B." headings
- Answer-quality evaluation (are the citations correct, not just the retrieval)
- Scheduled re-download and re-index of amended Directions
- Expand towards 10,000 pages: NBFC, small finance bank and co-operative bank Directions

## Tech stack

Python · PyMuPDF · sentence-transformers (BAAI/bge-small-en-v1.5, cross-encoder/ms-marco-MiniLM-L-6-v2) · ChromaDB · Anthropic Claude API · Streamlit

## Author

**Sushant Dwivedi**, Senior ML Engineer with 10+ years of banking operations experience. Building at [@AgenticArchitect.ai](https://www.linkedin.com/).