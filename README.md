# 02 — Text Splitters for Advanced RAG

This module is part of an **Advanced RAG (Retrieval-Augmented Generation)** learning series. It explores every major strategy for splitting raw text into chunks before indexing them into a vector store — a critical step that directly impacts retrieval quality.

---

## Why Text Splitting Matters

Large Language Models have a **fixed context window** (e.g., 8k, 128k tokens). When building a RAG pipeline, you cannot pass an entire document to the model at once. Instead, you:

1. Split documents into smaller, manageable **chunks**
2. Embed each chunk into a vector
3. Store vectors in a **vector database**
4. At query time, retrieve only the most relevant chunks
5. Pass those chunks as context to the LLM

**The problem:** If you split poorly —
- Chunks too large → exceed context limits, noisy retrieval
- Chunks too small → lose surrounding context, answers become fragmented
- Splits at wrong boundaries → a sentence or idea is cut in half, destroying meaning

**The solution:** Choose the right splitting strategy for your data type and use case.

---

## Project Structure

```
02_text_splitters/
├── main.py                          # Entry point (project scaffold)
├── pyproject.toml                   # Project metadata & pinned dependencies
├── requirements.txt                 # Pip-installable dependencies
└── notebooks/
    ├── character_text_splitters.ipynb   # Fixed-size character splitting
    ├── recursive_text_splitter.ipynb    # Hierarchical recursive splitting
    ├── semantic_text_splitter.ipynb     # Meaning-aware semantic splitting
    ├── llm_based_splitter.ipynb         # LLM-powered intelligent splitting
    └── document_text_splitter.ipynb     # Language-specific splitting (code, JSON, Markdown)
```

---

## Setup & Installation

**Prerequisites:** Python ≥ 3.12, an OpenAI API key

```bash
# Install dependencies
pip install -r requirements.txt

# Or using uv / pyproject.toml
uv sync
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

> The notebooks that use `SemanticChunker` or the LLM-based splitter require a valid OpenAI API key loaded via `python-dotenv`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `langchain` | Core LangChain framework |
| `langchain-text-splitters` | All rule-based text splitters |
| `langchain-experimental` | `SemanticChunker` (embedding-based) |
| `langchain-openai` | OpenAI embeddings + chat models |
| `langchain-core` | `Document` object, prompt templates |
| `tiktoken` | Token counting for OpenAI-compatible splits |
| `python-dotenv` | Load `OPENAI_API_KEY` from `.env` |
| `termcolor` | Colorized chunk display in terminal/notebook |
| `ipykernel` | Jupyter notebook kernel |

---

## Notebooks

### 1. `character_text_splitters.ipynb` — Character Text Splitter

**What it is:** The simplest and most foundational splitter. It splits text by a chosen separator (a character or string) and cuts chunks at a fixed `chunk_size` measured in characters.

**The problem it solves:** You need a quick, deterministic way to break plain text into equal-sized chunks without any external dependencies. No API calls, no models — just string operations.

**Key concepts covered:**

| Concept | Description |
|---|---|
| `chunk_size` | Maximum number of characters per chunk |
| `chunk_overlap` | How many characters to repeat at the start of the next chunk — preserves cross-boundary context |
| `separator` | The string to split on: `""` (every character), `" "` (word boundaries), `"\n\n"` (paragraphs) |
| Token-based splitting | `CharacterTextSplitter.from_tiktoken_encoder()` measures chunk size in **tokens** (not characters), which is more accurate for LLM context limits |
| `split_text()` vs `split_documents()` | Raw strings vs LangChain `Document` objects with metadata |

**Why chunk overlap matters:** Without overlap, a sentence that spans two chunks is cut in half. If chunk A ends mid-idea and chunk B starts a new one, the retriever may miss the connection. Overlap ensures the boundary region appears in both chunks.

**What `termcolor` is used for:** The `display_chunks()` helper prints each chunk in a random terminal color, making it visually easy to see exactly where splits happen and how much overlap exists.

**Code pattern:**
```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=20,
    separator="\n\n"
)
chunks = splitter.split_text(text)
```

---

### 2. `recursive_text_splitter.ipynb` — Recursive Character Text Splitter

**What it is:** A smarter version of the character splitter. Instead of one fixed separator, it tries a **prioritized list of separators** in order: `["\n\n", "\n", " ", ""]`. It recursively splits on the highest-priority separator first, and only falls back to smaller separators if the chunk is still too large.

**The problem it solves:** The plain `CharacterTextSplitter` splits blindly at a character count and can break a paragraph, sentence, or even a word in the middle. `RecursiveCharacterTextSplitter` respects natural language structure — it prefers to split on paragraph breaks, then newlines, then spaces, and only as a last resort on individual characters.

**This is the most recommended general-purpose splitter for plain text and prose.**

**Key concepts covered:**

| Concept | Description |
|---|---|
| Hierarchical separator cascade | Tries `"\n\n"` first (paragraphs), then `"\n"` (lines), then `" "` (words), then `""` (chars) |
| `split_documents()` | Splits a list of `Document` objects and preserves their `metadata` |

**When to use it over `CharacterTextSplitter`:** Always prefer it for unstructured prose, articles, books, and general documents. Use `CharacterTextSplitter` only when you need explicit control over a single separator.

**Code pattern:**
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20
)
chunks = splitter.split_text(text)
```

---

### 3. `semantic_text_splitter.ipynb` — Semantic Chunker

**What it is:** An embedding-based splitter from `langchain-experimental`. Instead of using character counts or separators, it embeds every sentence and measures the **cosine similarity** between adjacent sentences. When similarity drops sharply (a topic boundary), it places a chunk split there.

**The problem it solves:** Rule-based splitters are completely unaware of meaning. A sentence about "pasta recipes" and a sentence about "climate change" could end up in the same chunk simply because the character count hasn't been exceeded yet. This poisons retrieval — the chunk retrieved for an AI question contains irrelevant food content.

`SemanticChunker` detects **topic shifts** and splits exactly at those boundaries, keeping coherent ideas together.

**This is the highest-quality splitter for prose with mixed topics.**

**Key concepts covered:**

| Concept | Description |
|---|---|
| `breakpoint_threshold_type` | How to decide where to cut: `"standard_deviation"`, `"interquartile"`, or `"percentile"` |
| `breakpoint_threshold_amount` | Sensitivity of the split — lower values cut more aggressively |
| `OpenAIEmbeddings` | Used to compute sentence vectors; requires `OPENAI_API_KEY` |

**Trade-off:** This splitter makes real API calls to generate embeddings, so it has latency and cost. It is best suited for offline preprocessing pipelines, not real-time splitting.

**The demo text intentionally mixes three topics** (AI, pasta recipes, climate change) to demonstrate that the semantic chunker correctly identifies and separates them into distinct chunks.

**Code pattern:**
```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

chunker = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=0.1
)
chunks = chunker.split_text(text)
```

---

### 4. `llm_based_splitter.ipynb` — LLM-Based Intelligent Splitter

**What it is:** Uses a language model (GPT) directly as the chunking engine. A prompt instructs the model to read the text, identify natural topic boundaries, split accordingly, and also generate a **1-2 line summary** for each chunk. Structured output is enforced with Pydantic schemas so the response is always machine-parseable.

**The problem it solves:** Even semantic chunking measures similarity mathematically but doesn't truly "understand" the text. An LLM can reason about the content — it knows that a transition from "neural networks" to "pasta recipes" is a topic boundary even with unusual or ambiguous phrasing. It also produces a summary per chunk, which can be stored as metadata and used as a **richer search target** than the raw chunk text.

**This approach produces the highest semantic quality but is the most expensive.**

**Key concepts covered:**

| Concept | Description |
|---|---|
| Pydantic structured output | `Chunk` (chunk_text + summary) and `Chunker` (list of Chunk) schemas enforce JSON shape |
| `model.with_structured_output()` | Forces the LLM to return valid JSON matching the Pydantic schema |
| `ChatPromptTemplate` | System prompt explains the chunking task; human prompt passes the text |
| LangChain Expression Language (LCEL) | `prompt | llm_chunker` pipeline |
| Metadata-enriched Documents | Each `Document` carries `{"summary": "..."}` metadata for downstream use |

**Why this is powerful for RAG:** Storing chunk summaries as metadata means you can embed the summary (a concise description) rather than the raw text, improving retrieval accuracy. You then return the full `page_content` as context to the LLM.

**Code pattern:**
```python
from langchain_openai.chat_models import ChatOpenAI
from pydantic import BaseModel

class Chunk(BaseModel):
    chunk_text: str
    summary: str

class Chunker(BaseModel):
    chunks: list[Chunk]

model = ChatOpenAI(model="gpt-4o-mini")
llm_chunker = model.with_structured_output(schema=Chunker)

chain = prompt | llm_chunker
response = chain.invoke({"text": text})

docs = [Document(page_content=c.chunk_text, metadata={"summary": c.summary})
        for c in response.chunks]
```

---

### 5. `document_text_splitter.ipynb` — Language-Aware Document Splitters

**What it is:** Specialized splitters that understand the **syntax and structure** of specific document types — Python code, JSON objects, and Markdown — and split at semantically meaningful boundaries for each format.

**The problem it solves:** Generic text splitters treat source code or structured data as plain strings, often cutting in the middle of a function definition, a JSON array, or a Markdown section. This renders the chunk meaningless or invalid. Language-aware splitters know the grammar of each format and split at natural structural units.

---

#### Python Code — `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)`

Splits Python source code respecting class definitions, function definitions, and logical blocks. The separators used are Python-specific (e.g., `\nclass `, `\ndef `, `\n\n`).

**Why needed:** If you split a function in the middle, the retrieved chunk is syntactically incomplete and the LLM cannot reason about it correctly.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=700,
    chunk_overlap=100
)
code_chunks = python_splitter.split_text(python_code)
```

You can inspect the exact separators used for any language:
```python
python_splitter.get_separators_for_language(Language.PYTHON)
python_splitter.get_separators_for_language(Language.MARKDOWN)
```

---

#### JSON — `RecursiveJsonSplitter`

Splits nested JSON objects by recursively walking the tree and grouping keys until the `max_chunk_size` (in characters) is reached. Each chunk is a valid, self-contained sub-object.

**Why needed:** A flat character split on JSON would break in the middle of a string value or nested array, producing invalid JSON that cannot be parsed or understood.

```python
from langchain_text_splitters import RecursiveJsonSplitter

json_splitter = RecursiveJsonSplitter(max_chunk_size=200)
chunks_dict = json_splitter.split_json(json_data=JSON_DATA)  # returns list of dicts
chunks_text = json_splitter.split_text(JSON_DATA)            # returns list of JSON strings
```

---

#### Markdown — `MarkdownHeaderTextSplitter`

Splits Markdown by **header hierarchy** (`#`, `##`, `###`). Each resulting `Document` carries metadata with the headers it belongs to (e.g., `{"Header_1": "AI Overview", "Header_2": "Machine Learning"}`).

**Why needed:** Markdown documents are hierarchically structured. Splitting at arbitrary character counts would mix content from unrelated sections. Splitting on headers produces chunks that are thematically unified, and the header metadata provides free, high-quality search labels.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [("#", "Header_1"), ("##", "Header_2"), ("###", "Header_3")]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False
)
markdown_chunks = markdown_splitter.split_text(MARKDOWN_TEXT)
```

---

## Comparison of Strategies

| Splitter | Awareness | Cost | Best For |
|---|---|---|---|
| `CharacterTextSplitter` | None (char count only) | Free | Quick prototyping, simple plain text |
| `RecursiveCharacterTextSplitter` | Language structure (separators) | Free | General-purpose prose, most RAG use cases |
| `SemanticChunker` | Meaning (via embeddings) | Low (embedding API) | Mixed-topic documents, high retrieval quality |
| LLM-based | Full language understanding | High (LLM API) | Highest quality, adds summaries as metadata |
| `from_language(Language.X)` | Code syntax | Free | Source code ingestion |
| `RecursiveJsonSplitter` | JSON tree structure | Free | API responses, config files, structured data |
| `MarkdownHeaderTextSplitter` | Markdown header hierarchy | Free | Documentation, wikis, READMEs |

---

## Key Takeaways

1. **There is no single best splitter** — the right choice depends on the data type and the quality/cost trade-off acceptable for your pipeline.
2. **`chunk_overlap` is almost always beneficial** — it prevents context loss at chunk boundaries and is cheap to add.
3. **Metadata is as important as content** — header metadata from Markdown splits and LLM-generated summaries can dramatically improve retrieval precision.
4. **Token-based sizing is more accurate than character-based** for managing LLM context windows, since models count tokens not characters.
5. **Semantic and LLM splitters require preprocessing** — they are not suitable for splitting text at query time due to latency and cost.
