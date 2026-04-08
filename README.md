# 📚 RAG Components: Document Loaders & Text Splitters

> A complete study reference for Retrieval-Augmented Generation (RAG) pipeline ingestion layer.

---

## 🗂️ Table of Contents

1. [What is RAG Ingestion?](#what-is-rag-ingestion)
2. [Document Loaders](#document-loaders)
   - [TextLoader](#1-textloader)
   - [PyPDFLoader](#2-pypdfloader)
   - [CSVLoader](#3-csvloader)
   - [WebBaseLoader](#4-webbaseloader)
   - [WikipediaLoader](#5-wikipedialoader)
   - [DirectoryLoader](#6-directoryloader)
   - [UnstructuredFileLoader](#7-unstructuredfileloader)
   - [JSONLoader](#8-jsonloader)
   - [NotionDirectoryLoader](#9-notiondirectoryloader)
   - [GitLoader](#10-gitloader)
3. [Text Splitters](#text-splitters)
   - [CharacterTextSplitter](#1-charactertextsplitter)
   - [RecursiveCharacterTextSplitter](#2-recursivecharactertextsplitter)
   - [TokenTextSplitter](#3-tokentextsplitter)
   - [MarkdownHeaderTextSplitter](#4-markdownheadertextsplitter)
   - [HTMLHeaderTextSplitter](#5-htmlheadertextsplitter)
   - [SentenceTransformersTokenTextSplitter](#6-sentencetransformerstokentextsplitter)
   - [SpacyTextSplitter](#7-spacytextsplitter)
   - [NLTKTextSplitter](#8-nltktextsplitter)
4. [Comparison Table](#comparison-table)
5. [RAG Pipeline Flow](#rag-pipeline-flow)

---

## 🔍 What is RAG Ingestion?

RAG (Retrieval-Augmented Generation) works in two phases:

```
Load → Split → Embed → Store → Retrieve → Generate
 ↑        ↑
 |        |
Loaders  Splitters
```

- **Document Loaders** bring raw data into LangChain `Document` objects.
- **Text Splitters** break those documents into optimal chunks for embedding.

---

## 📥 Document Loaders

### 1. TextLoader

Loads plain `.txt` files.

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("data/my_file.txt", encoding="utf-8")
docs = loader.load()
```

**Use case:** Simple text files, notes, logs.

---

### 2. PyPDFLoader

Loads PDF files page by page.

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/report.pdf")
docs = loader.load()  # Each page = one Document
```

**Use case:** Research papers, manuals, invoices.

> 💡 Each page becomes a separate `Document` object with `page` metadata.

---

### 3. CSVLoader

Loads CSV files, each row becomes a document.

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="data/employees.csv",
    source_column="name"  # optional: use as document source
)
docs = loader.load()
```

**Use case:** Structured tabular data, product catalogs, FAQs.

---

### 4. WebBaseLoader

Scrapes web pages using `BeautifulSoup`.

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://example.com/article")
docs = loader.load()
```

**Use case:** Web scraping, documentation sites, news articles.

---

### 5. WikipediaLoader

Fetches Wikipedia articles directly.

```python
from langchain_community.document_loaders import WikipediaLoader

loader = WikipediaLoader(query="Artificial Intelligence", load_max_docs=2)
docs = loader.load()
```

**Use case:** General knowledge base, fact-checking.

---

### 6. DirectoryLoader

Loads all files from a directory (with glob patterns).

```python
from langchain_community.document_loaders import DirectoryLoader

loader = DirectoryLoader(
    path="./data/",
    glob="**/*.pdf",       # pattern to match
    loader_cls=PyPDFLoader # specify loader type
)
docs = loader.load()
```

**Use case:** Bulk loading multiple files of the same type.

---

### 7. UnstructuredFileLoader

Handles many formats: PDF, Word, HTML, images (with OCR), etc.

```python
from langchain_community.document_loaders import UnstructuredFileLoader

loader = UnstructuredFileLoader("data/mixed_document.docx")
docs = loader.load()
```

**Use case:** Mixed or unknown file types, enterprise documents.

---

### 8. JSONLoader

Loads JSON/JSONL files with `jq` schema support.

```python
from langchain_community.document_loaders import JSONLoader

loader = JSONLoader(
    file_path="data/products.json",
    jq_schema=".[] | .description",  # jq expression
    text_content=True
)
docs = loader.load()
```

**Use case:** API responses, structured JSON datasets.

---

### 9. NotionDirectoryLoader

Loads exported Notion workspace pages.

```python
from langchain_community.document_loaders import NotionDirectoryLoader

loader = NotionDirectoryLoader("notion_export/")
docs = loader.load()
```

**Use case:** Knowledge bases, wikis, project notes from Notion.

---

### 10. GitLoader

Loads source code files from a Git repository.

```python
from langchain_community.document_loaders import GitLoader

loader = GitLoader(
    repo_path="./my_repo/",
    branch="main",
    file_filter=lambda path: path.endswith(".py")
)
docs = loader.load()
```

**Use case:** Code documentation, codebase Q&A bots.

---

## ✂️ Text Splitters

### 1. CharacterTextSplitter

Splits on a single character (default: `\n\n`).

```python
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)
```

**Best for:** Simple paragraph-separated text.

---

### 2. RecursiveCharacterTextSplitter

Tries multiple separators in order: `["\n\n", "\n", " ", ""]`.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len
)
chunks = splitter.split_documents(docs)
```

**Best for:** ✅ General purpose — recommended default for most RAG use cases.

---

### 3. TokenTextSplitter

Splits by **token count** (not character count) using tiktoken.

```python
from langchain.text_splitter import TokenTextSplitter

splitter = TokenTextSplitter(
    chunk_size=512,   # in tokens
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)
```

**Best for:** When working with token-limited LLMs (GPT-4, Claude).

---

### 4. MarkdownHeaderTextSplitter

Splits Markdown by header levels (`#`, `##`, `###`).

```python
from langchain.text_splitter import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(markdown_text)
```

**Best for:** Documentation, README files, structured markdown content.

---

### 5. HTMLHeaderTextSplitter

Splits HTML content by header tags (`<h1>`, `<h2>`, etc.).

```python
from langchain.text_splitter import HTMLHeaderTextSplitter

headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
]

splitter = HTMLHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(html_text)
```

**Best for:** Web-scraped HTML pages, web documentation.

---

### 6. SentenceTransformersTokenTextSplitter

Uses sentence-transformers tokenizer for splitting.

```python
from langchain.text_splitter import SentenceTransformersTokenTextSplitter

splitter = SentenceTransformersTokenTextSplitter(
    chunk_overlap=50,
    model_name="all-MiniLM-L6-v2"
)
chunks = splitter.split_documents(docs)
```

**Best for:** When using sentence-transformer embedding models.

---

### 7. SpacyTextSplitter

Splits using spaCy's sentence tokenizer (NLP-aware).

```python
from langchain.text_splitter import SpacyTextSplitter

splitter = SpacyTextSplitter(chunk_size=1000)
chunks = splitter.split_documents(docs)
```

**Best for:** Linguistically meaningful splits, NLP-heavy applications.

---

### 8. NLTKTextSplitter

Uses NLTK's sentence tokenizer for splits.

```python
from langchain.text_splitter import NLTKTextSplitter

splitter = NLTKTextSplitter(chunk_size=1000)
chunks = splitter.split_documents(docs)
```

**Best for:** Academic or formal text where sentence boundaries matter.

---

## 📊 Comparison Table

### Document Loaders

| Loader | Format | Key Feature |
|---|---|---|
| `TextLoader` | `.txt` | Simple, fast |
| `PyPDFLoader` | `.pdf` | Page-by-page |
| `CSVLoader` | `.csv` | Row-per-document |
| `WebBaseLoader` | URL | Web scraping |
| `WikipediaLoader` | Wikipedia | Query-based fetch |
| `DirectoryLoader` | Any (glob) | Bulk loading |
| `UnstructuredFileLoader` | Mixed | OCR support |
| `JSONLoader` | `.json` | jq schema support |
| `NotionDirectoryLoader` | Notion export | Workspace docs |
| `GitLoader` | Git repo | Source code files |

---

### Text Splitters

| Splitter | Split Method | Token-Aware | Best For |
|---|---|---|---|
| `CharacterTextSplitter` | Single char | ❌ | Simple text |
| `RecursiveCharacterTextSplitter` | Multi-level | ❌ | General purpose ✅ |
| `TokenTextSplitter` | Token count | ✅ | LLM token limits |
| `MarkdownHeaderTextSplitter` | MD headers | ❌ | Markdown docs |
| `HTMLHeaderTextSplitter` | HTML headers | ❌ | HTML pages |
| `SentenceTransformersTokenTextSplitter` | ST tokens | ✅ | ST embeddings |
| `SpacyTextSplitter` | NLP sentences | ❌ | Formal text |
| `NLTKTextSplitter` | NLTK sentences | ❌ | Academic text |

---

## 🔄 RAG Pipeline Flow

```
  Raw Data Sources
  ┌─────────────────────────────────────────┐
  │  PDF  │  CSV  │  Web  │  TXT  │  JSON  │
  └──────────────────┬──────────────────────┘
                     │
              Document Loaders
                     │
                     ▼
           LangChain Documents
           [ page_content + metadata ]
                     │
              Text Splitters
                     │
                     ▼
              Chunked Documents
           [ chunk_size + chunk_overlap ]
                     │
             Embedding Model
                     │
                     ▼
             Vector Store (FAISS / Chroma / Pinecone)
                     │
                     ▼
          Retriever → LLM → Final Answer
```

---

## 📝 Quick Tips

- Always set `chunk_overlap` to **10–20%** of `chunk_size` to preserve context across chunks.
- Use `RecursiveCharacterTextSplitter` as your **default** — it handles most cases well.
- For **token-limited models**, prefer `TokenTextSplitter` over character-based ones.
- When using **structured formats** (Markdown, HTML), use their dedicated splitters to preserve semantic structure.
- Add **metadata** to documents using `loader.load()` to enable filtered retrieval later.

---

*Study notes compiled for RAG pipeline implementation using LangChain.*
