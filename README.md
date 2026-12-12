# Document Mind – AI-Powered Document Q&A Chatbot

Upload PDF, TXT or DOCX files, ask questions in plain English, and get answers that are **grounded in your documents**, with the document name and page number for every source.

> Built with Python, Streamlit, LangChain, sentence-transformers, SQLite and Google Gemini. Runs locally on Windows with VS Code.

---

## 1. Problem statement

Long reports, policies and contracts are slow to search. Keyword search misses synonyms, and a general-purpose chatbot may invent figures it has never seen. Users need answers that are **traceable to the source text**.

## 2. Objectives

- Let users upload several documents and ask natural-language questions.
- Retrieve the most relevant passages, then generate answers from them only.
- Show citations (document name and page) so every answer can be checked.
- Offer AI insights (summaries, key points, FAQs) and two-document comparison.
- Keep the project clean and modular enough to explain in an interview.

## 3. Features

| Area | What it does |
|---|---|
| Upload | Multi-file drag-and-drop, type and size validation, clear errors for corrupted or empty files, duplicate detection by SHA-256 hash |
| Processing | Text extraction (pypdf, python-docx), cleaning, configurable chunk size and overlap, embeddings, SQLite storage |
| Q&A | Semantic retrieval, grounded prompting, numbered citations, follow-up questions, "not found" response instead of guessing |
| Insights | TF-IDF keywords, KMeans topic clusters (scikit-learn), LLM summary, key points, FAQ, suggested questions |
| Comparison | Pick two documents, ask a comparison question, get a structured answer with balanced retrieval |
| History | Multiple conversations, search, reopen, delete |
| Management | Document library with status, pages and chunk counts; remove a document and its vectors |
| Dashboard | Light, card-based UI with metrics, recent activity and Plotly charts |
| Settings | Chunk size, overlap, top-k, similarity threshold, model name, temperature, API-key guidance |

## 4. Technology stack

| Purpose | Tool | Why this choice |
|---|---|---|
| UI | Streamlit + custom CSS | Fast Python web UI, light theme via CSS and `.streamlit/config.toml` |
| Charts | Plotly | Interactive charts that look good on a light background |
| LLM orchestration | LangChain (core, text splitters, Google GenAI) | Standard message types, prompt handling, and a text splitter |
| LLM | Google Gemini (default `gemini-2.5-flash`) | Free-tier API key; behind a provider abstraction so others can be added |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | Runs locally, no key needed, 384-dimensional vectors |
| Vector search | NumPy cosine similarity over SQLite | No compiled index library; see *Why not FAISS or ChromaDB?* below |
| Database | SQLite (built-in) | Stores documents, chunks, embeddings, conversations and messages in one file |
| Parsing | pypdf, python-docx | pypdf is the maintained successor of PyPDF2 |
| ML utilities | scikit-learn | TF-IDF and KMeans for insights |
| Data | pandas, NumPy | Numerical work and data handling |
| Testing | pytest | Unit tests with fakes; no network or API key required |
| Config | python-dotenv | Secrets stay in `.env`, out of the code and Git |

## 5. System architecture

```
                 ┌────────────────────────── Streamlit UI (app.py + components/) ──────────────────────────┐
                 │  Home · Upload · AI Chat · Insights · Comparison · History · Settings                  │
                 └─────────────┬──────────────────────────┬───────────────────────────┬─────────────────────┘
                               │                          │                           │
                    ┌──────────▼─────────┐     ┌──────────▼──────────┐     ┌─────────▼──────────┐
                    │ Document pipeline   │     │ RAG pipeline         │     │ Insights / compare  │
                    │ document_processor  │     │ rag_pipeline         │     │ summarizer           │
                    │ text_splitter       │     │ vector_store         │     │ document_comparison  │
                    │ embeddings          │     │ llm_service (LLM)    │     └─────────────────────┘
                    └──────────┬─────────┘     └──────────┬──────────┘
                               └──────────────┬───────────┘
                                   ┌──────────▼───────────┐       ┌───────────────────────┐
                                   │ SQLite (database/)    │       │ data/uploads/ (files) │
                                   │ documents · chunks ·  │       └───────────────────────┘
                                   │ conversations · msgs  │
                                   └──────────────────────┘
```

## 6. RAG workflow

RAG (Retrieval-Augmented Generation) means the model answers from text we *retrieve* for it, instead of relying on memory.

**Ingestion (once per document)**

1. **Extract** – read each PDF page, DOCX paragraph/table, or TXT file.
2. **Clean** – remove control characters and extra spaces.
3. **Split** – cut text into overlapping chunks (about 1000 characters, 200 overlap). Overlap keeps sentences that cross a boundary available in both chunks.
4. **Embed** – convert each chunk into a vector of 384 numbers that captures its meaning. Similar meanings give similar vectors.
5. **Store** – save chunk text, page number and vector in SQLite.

**Answering (every question)**

1. **Query processing** – tidy the question. A short follow-up such as "and in 2023?" is joined with the previous question so it can be searched.
2. **Query embedding** – embed the question with the same model.
3. **Similarity search** – compare the question vector with all chunk vectors using cosine similarity (a number from -1 to 1; higher means more similar).
4. **Context retrieval** – keep the top-k chunks above the similarity threshold. If none pass, the app says the information was not found and the LLM is *not* called.
5. **Prompt construction** – place numbered excerpts (with document name and page) and recent chat history into a prompt with strict rules: use only the excerpts, cite them, say "not found" when unsure.
6. **LLM generation** – Gemini writes the answer.
7. **Citations** – `[n]` markers in the answer are matched back to the real excerpts. Only real excerpts can be cited, so citations cannot be invented.

Relevant code: `src/rag_pipeline.py` (stages 1, 5–7), `src/vector_store.py` (stages 3–4), `src/embeddings.py` (stage 2).

## 7. Project structure

```
document-mind/
├── app.py                     # Streamlit entry point and sidebar navigation
├── requirements.txt           # Dependencies (Python 3.14 compatible floors)
├── README.md
├── .env.example               # Template for secrets (copy to .env)
├── .gitignore
├── pytest.ini
├── .streamlit/config.toml     # Forces the light theme
├── config/
│   └── settings.py            # Environment-based settings, logging setup
├── database/
│   ├── schema.sql             # Tables and constraints
│   └── db.py                  # All SQL, parameterised
├── src/
│   ├── document_processor.py  # Validation, PDF/DOCX/TXT extraction, cleaning, safe saving
│   ├── text_splitter.py       # Configurable chunking with overlap
│   ├── embeddings.py          # sentence-transformers wrapper (lazy loading)
│   ├── vector_store.py        # Cosine similarity search
│   ├── rag_pipeline.py        # Full RAG flow, prompts, citations
│   ├── llm_service.py         # Provider abstraction (Gemini), friendly error messages
│   ├── chat_manager.py        # Conversations and messages
│   ├── summarizer.py          # Keywords, topics, AI insights
│   ├── document_comparison.py # Two-document comparison
│   └── evaluation.py          # RAG quality heuristics
├── components/                # Streamlit pages and widgets
│   ├── ui.py · charts.py · dashboard.py · upload_component.py · chat_interface.py
│   └── insights_panel.py · comparison_panel.py · history_panel.py · settings_panel.py
├── styles/style.css           # Light-theme design system
├── tests/                     # pytest suite
├── sample_documents/          # Put test files here
└── data/                      # Created at runtime: uploads/, document_mind.db, logs/
```

The brief suggested a separate `vector_store/` folder. Embeddings are stored in the SQLite database instead, so there is one data file to back up and no index to rebuild. The `data/vector_store` folder is therefore not needed.

## 8. Installation and setup (Windows, PowerShell, VS Code)

Requirements: Python 3.14 installed from python.org (tick **"Add python.exe to PATH"**), and Git (optional).

**1. Open the project in VS Code** and open a terminal (`Ctrl+``).

**2. Create a virtual environment**

```powershell
py -3.14 -m venv .venv
```

If `py -3.14` is not found, run `py --list` to see installed versions and use the one you have, for example `py -3.13 -m venv .venv`.

**3. Activate it**

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once for your user account and try again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Your prompt should now start with `(.venv)`.

**4. Upgrade pip, then install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first install is large because it includes PyTorch (used by sentence-transformers). It can take several minutes.

**5. Configure the environment file**

```powershell
Copy-Item .env.example .env
notepad .env
```

Paste your key after `GEMINI_API_KEY=` and save. Get a free key from Google AI Studio (aistudio.google.com → *Get API key*). Never share or commit this key.

**6. Run the app**

```powershell
streamlit run app.py
```

The app opens at `http://localhost:8501`. On first use, the embedding model (about 90 MB) downloads once and is then cached.

**7. Run the tests**

```powershell
pytest
```

The tests need no API key and no internet, because they use fake embedding and LLM classes.

## 9. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Required for answers and AI insights |
| `LLM_PROVIDER` | `gemini` | Provider name |
| `LLM_MODEL` | `gemini-2.5-flash` | Model used for answers |
| `LLM_TEMPERATURE` | `0.2` | Lower = more consistent answers |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `MAX_FILE_SIZE_MB` | `20` | Upload limit per file |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking defaults |
| `TOP_K` | `4` | Passages retrieved per question |
| `MIN_SIMILARITY` | `0.25` | Passages below this score are ignored |

If the key is missing, the app still lets you upload and index documents. Questions show a clear message explaining what to add to `.env`. The app never shows a fake answer.

## 10. Sample questions

- *What was the company's total revenue in the last financial year?*
- *What risks does the report identify?*
- *Summarise the refund policy in two sentences.*
- *Who approved the project budget, and when?*
- *And what was it the year before?* (follow-up)
- *Compare the revenue figures in these two reports.* (Document Comparison page)

## 11. Screenshots

Add screenshots to a `docs/screenshots/` folder and link them here:

| Page | Screenshot |
|---|---|
| Home dashboard | `docs/screenshots/home.png` |
| Upload | `docs/screenshots/upload.png` |
| AI chat with sources | `docs/screenshots/chat.png` |
| Insights | `docs/screenshots/insights.png` |

## 12. Testing

```powershell
pytest                    # run everything
pytest tests/test_rag_pipeline.py -v   # one file
```

| Test file | Covers |
|---|---|
| `test_document_processor.py` | PDF/DOCX/TXT extraction, cleaning, invalid and empty files, corrupted files, chunking |
| `test_database.py` | Inserts, duplicate hash rejection, cascade deletes, conversations, statistics |
| `test_rag_pipeline.py` | Ingestion, duplicate detection, grounded answers, "not found" path, scope filtering, citations, follow-up expansion, missing API key, error translation, evaluation heuristics |

**Evaluation.** `src/evaluation.py` measures retrieval hit rate, faithfulness, answer relevance and citation correctness. These are simple word-overlap heuristics, not an LLM judge. Results are produced only when you run `run_evaluation()` on your own labelled questions, so this README does not claim any score. To run it, create a list of `EvalCase(question, expected_phrase)` objects and call `run_evaluation(pipeline, llm, cases)` from a Python shell.

## 13. Python 3.14 compatibility notes

- **Only actively maintained, pure-Python or wheel-provided packages** are used. `pypdf` replaces the deprecated `PyPDF2`.
- **FAISS and ChromaDB are not used.** `faiss-cpu` has historically lagged behind new Python releases, and ChromaDB brings a large dependency chain. Exact NumPy search is fast enough for this app's scale and installs reliably. The `VectorStore` class hides this choice, so either library can be added later.
- **Minimum versions** in `requirements.txt` are set to releases that ship Python 3.14 wheels, so pip does not try to compile C code on Windows.
- **Old LangChain imports are avoided.** Code uses `langchain_core`, `langchain_text_splitters` and `langchain_google_genai` instead of the removed `langchain.*` paths.

If an install fails with "no matching distribution" for one package, the usual fix is:

```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

If one package still lacks a wheel for your Python version, create the environment with Python 3.13 (`py -3.13 -m venv .venv`) instead. Everything else in the project is identical.

For PyTorch, if the default install is slow or fails, you can install the CPU build first:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| "No Gemini API key was found" | Check `.env` exists in the project root and has `GEMINI_API_KEY=...`, then restart Streamlit |
| "rate limit or quota reached" | Free-tier limits are per minute. Wait and retry, or lower `TOP_K` |
| Scanned PDF has no text | Run OCR first (for example, Adobe Acrobat or `ocrmypdf`) and upload the result |
| `ModuleNotFoundError` | Activate `.venv` first, then run `pip install -r requirements.txt` |
| Embedding model download fails | Check your internet connection, then restart the app |

## 15. Limitations

- Scanned or image-only PDFs are rejected; OCR is out of scope.
- Retrieval is exact search over all chunks, which is fine for thousands of chunks but not for millions.
- DOCX and TXT files have no page numbers, so their citations show "Full text".
- Answer quality depends on the LLM and on chunking. Tables and complex layouts may extract imperfectly.
- The app is for a single local user. It has no login or multi-tenant isolation.
- Documents are sent to the external LLM provider as excerpts when you ask a question. Do not upload confidential material unless your provider terms allow it.

## 16. Future improvements

- Hybrid search (keyword BM25 plus vector) and a cross-encoder re-ranker.
- Table-aware extraction for financial statements.
- OCR fallback for scanned PDFs.
- Streaming answers token by token.
- Pluggable providers (OpenAI, Ollama for fully local models).
- Automated RAG evaluation with a labelled question set and an LLM judge.
- Authentication and per-user workspaces.

## 17. Git quick start

```powershell
git init
git add .
git commit -m "Initial commit: Document Mind"
```

`.gitignore` already excludes `.env`, the `.venv` folder, uploaded files and the database.
