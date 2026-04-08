# 🤖 RAG Pipeline: Complete Study Reference

> A comprehensive guide covering Document Loaders, Text Splitters, Vector Databases, and Retrievers for Retrieval-Augmented Generation.

---

## 🗂️ Table of Contents

1. [What is RAG?](#what-is-rag)
2. [Document Loaders](#-document-loaders)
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
3. [Text Splitters](#-text-splitters)
   - [CharacterTextSplitter](#1-charactertextsplitter)
   - [RecursiveCharacterTextSplitter](#2-recursivecharactertextsplitter)
   - [TokenTextSplitter](#3-tokentextsplitter)
   - [MarkdownHeaderTextSplitter](#4-markdownheadertextsplitter)
   - [HTMLHeaderTextSplitter](#5-htmlheadertextsplitter)
   - [SentenceTransformersTokenTextSplitter](#6-sentencetransformerstokentextsplitter)
   - [SpacyTextSplitter](#7-spacytextsplitter)
   - [NLTKTextSplitter](#8-nltktextsplitter)
4. [Vector Databases](#-vector-databases)
   - [FAISS](#1-faiss)
   - [Chroma](#2-chroma)
   - [Pinecone](#3-pinecone)
   - [Weaviate](#4-weaviate)
   - [Qdrant](#5-qdrant)
   - [Milvus](#6-milvus)
   - [PGVector](#7-pgvector)
   - [Redis Vector Store](#8-redis-vector-store)
5. [Retrievers](#-retrievers)
   - [VectorStoreRetriever](#1-vectorstoreretriever)
   - [MultiQueryRetriever](#2-multiqueryretriever)
   - [ContextualCompressionRetriever](#3-contextualcompressionretriever)
   - [SelfQueryRetriever](#4-selfqueryretriever)
   - [ParentDocumentRetriever](#5-parentdocumentretriever)
   - [EnsembleRetriever](#6-ensembleretriever)
   - [BM25Retriever](#7-bm25retriever)
   - [TimeWeightedVectorStoreRetriever](#8-timeweightedvectorstoreretriever)
6. [Master Comparison Tables](#-master-comparison-tables)
7. [Complete RAG Pipeline Flow](#-complete-rag-pipeline-flow)
8. [Quick Tips](#-quick-tips)

---

## 🔍 What is RAG?

**Retrieval-Augmented Generation (RAG)** enhances LLMs by retrieving relevant external knowledge before generating an answer — reducing hallucinations and keeping responses grounded in real data.

```
  Raw Data
     │
     ▼
Document Loaders  →  Text Splitters  →  Embed  →  Vector DB
                                                       │
                                                       ▼
                                 Answer  ←  LLM  ←  Retrievers
```

The full pipeline has four core components:

| Stage | Component | Role |
|---|---|---|
| **Ingest** | Document Loaders | Load raw data into LangChain Documents |
| **Chunk** | Text Splitters | Break documents into optimal chunks |
| **Store** | Vector Databases | Embed and store chunks for similarity search |
| **Fetch** | Retrievers | Find and return the most relevant chunks |

---

## 📥 Document Loaders

Document Loaders bring raw data from various sources into LangChain `Document` objects — each containing `page_content` and `metadata`.

---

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

> 💡 Each page becomes a separate `Document` with `page` in metadata.

---

### 3. CSVLoader

Loads CSV files — each row becomes a document.

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="data/employees.csv",
    source_column="name"  # optional: use column as document source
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

Fetches Wikipedia articles directly by query.

```python
from langchain_community.document_loaders import WikipediaLoader

loader = WikipediaLoader(query="Artificial Intelligence", load_max_docs=2)
docs = loader.load()
```

**Use case:** General knowledge base, fact-checking.

---

### 6. DirectoryLoader

Loads all files from a directory using glob patterns.

```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="./data/",
    glob="**/*.pdf",        # pattern to match
    loader_cls=PyPDFLoader  # specify loader type per file
)
docs = loader.load()
```

**Use case:** Bulk loading multiple files of the same type.

---

### 7. UnstructuredFileLoader

Handles many formats: PDF, Word, HTML, images (with OCR), and more.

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
    jq_schema=".[] | .description",  # jq expression to extract fields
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

Text Splitters break `Document` objects into smaller chunks suitable for embedding and retrieval. Key parameters:

- `chunk_size` — maximum size of each chunk
- `chunk_overlap` — overlap between consecutive chunks (preserves context)

---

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

**Best for:** Token-limited LLMs like GPT-4 and Claude.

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

Uses the sentence-transformers tokenizer for splitting.

```python
from langchain.text_splitter import SentenceTransformersTokenTextSplitter

splitter = SentenceTransformersTokenTextSplitter(
    chunk_overlap=50,
    model_name="all-MiniLM-L6-v2"
)
chunks = splitter.split_documents(docs)
```

**Best for:** Pipelines using sentence-transformer embedding models.

---

### 7. SpacyTextSplitter

Splits using spaCy's NLP-aware sentence tokenizer.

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

## 🗄️ Vector Databases

Vector Databases store embedded chunks and enable fast similarity search at query time.

---

### 1. FAISS

Facebook AI Similarity Search — fast, in-memory, local vector store.

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Create from documents
vectorstore = FAISS.from_documents(docs, embeddings)

# Save locally
vectorstore.save_local("faiss_index")

# Load from disk
vectorstore = FAISS.load_local("faiss_index", embeddings)

# Similarity search
results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Free, fast, no server needed, great for prototyping.  
**Cons:** Not persistent by default, not scalable for production.  
**Best for:** Local development, small-to-medium datasets.

---

### 2. Chroma

Open-source, embedded vector database with persistence support.

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Create and persist
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Load existing
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Easy setup, persistent, metadata filtering, open-source.  
**Cons:** Not ideal for very large-scale production.  
**Best for:** Local projects, research, medium-scale apps.

---

### 3. Pinecone

Fully managed, cloud-native vector database.

```python
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="YOUR_PINECONE_API_KEY")

# Create index (once)
pc.create_index(
    name="rag-index",
    dimension=1536,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)

embeddings = OpenAIEmbeddings()

vectorstore = PineconeVectorStore.from_documents(
    docs,
    embeddings,
    index_name="rag-index"
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Scalable, managed, production-ready, fast at scale.  
**Cons:** Paid (has free tier), requires internet, vendor lock-in.  
**Best for:** Production apps, large-scale deployments.

---

### 4. Weaviate

Open-source vector database with built-in ML modules and hybrid search.

```python
import weaviate
from langchain_community.vectorstores import Weaviate

client = weaviate.Client("http://localhost:8080")

vectorstore = Weaviate.from_documents(
    docs,
    embeddings,
    client=client,
    by_text=False
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Hybrid search (vector + keyword), rich filtering, open-source.  
**Cons:** Complex setup, resource-heavy.  
**Best for:** Hybrid search use cases, enterprise knowledge bases.

---

### 5. Qdrant

High-performance vector database with rich payload filtering.

```python
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient

client = QdrantClient(":memory:")  # or host="localhost", port=6333

vectorstore = Qdrant.from_documents(
    docs,
    embeddings,
    location=":memory:",
    collection_name="rag_collection"
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Fast, rich payload filtering, supports on-disk & in-memory, open-source.  
**Cons:** Newer ecosystem, fewer integrations than Pinecone.  
**Best for:** Production with complex metadata filtering needs.

---

### 6. Milvus

Highly scalable, cloud-native vector database for billion-scale data.

```python
from langchain_community.vectorstores import Milvus

vectorstore = Milvus.from_documents(
    docs,
    embeddings,
    connection_args={"host": "localhost", "port": "19530"},
    collection_name="rag_collection"
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Handles billions of vectors, distributed, battle-tested.  
**Cons:** Heavy infrastructure, complex ops.  
**Best for:** Enterprise-scale RAG with massive datasets.

---

### 7. PGVector

PostgreSQL extension for vector similarity search.

```python
from langchain_community.vectorstores import PGVector

CONNECTION_STRING = "postgresql+psycopg2://user:password@localhost/dbname"

vectorstore = PGVector.from_documents(
    docs,
    embeddings,
    collection_name="rag_docs",
    connection_string=CONNECTION_STRING
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Uses existing PostgreSQL infra, ACID compliant, SQL + vector in one DB.  
**Cons:** Not as fast as dedicated vector DBs at large scale.  
**Best for:** Teams already using PostgreSQL who want to add vector search.

---

### 8. Redis Vector Store

Redis as a vector database using the RediSearch module.

```python
from langchain_community.vectorstores import Redis

vectorstore = Redis.from_documents(
    docs,
    embeddings,
    redis_url="redis://localhost:6379",
    index_name="rag_index"
)

results = vectorstore.similarity_search("your query", k=4)
```

**Pros:** Ultra-low latency, in-memory speed, combines caching + vector search.  
**Cons:** Memory-bound, requires RediSearch module.  
**Best for:** Real-time, low-latency RAG applications.

---

## 🔎 Retrievers

Retrievers define *how* relevant chunks are fetched from the vector store for a given query.

---

### 1. VectorStoreRetriever

The default retriever — wraps any vector store.

```python
# Basic similarity search
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

docs = retriever.invoke("your query")
```

**MMR — Maximal Marginal Relevance (reduces redundancy):**

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
)
```

**Score threshold — only return high-confidence results:**

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7, "k": 4}
)
```

**Best for:** Default choice for most RAG pipelines.

---

### 2. MultiQueryRetriever

Generates multiple rephrased queries to improve recall.

```python
from langchain.retrievers import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)

retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# LLM generates 3+ query variants → fetches for all → deduplicates
docs = retriever.invoke("What is machine learning?")
```

**Best for:** Ambiguous or narrow queries where a single phrasing may miss results.

---

### 3. ContextualCompressionRetriever

Compresses retrieved chunks — keeps only the relevant parts.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)
compressor = LLMChainExtractor.from_llm(llm)

retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever()
)

# Fetches docs → strips irrelevant parts → returns compressed context
docs = retriever.invoke("your query")
```

**Best for:** Reducing noise in retrieved context, improving LLM answer quality.

---

### 4. SelfQueryRetriever

Translates natural language into structured metadata filters automatically.

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo
from langchain_openai import ChatOpenAI

metadata_field_info = [
    AttributeInfo(name="source", description="The source file", type="string"),
    AttributeInfo(name="page", description="Page number", type="integer"),
    AttributeInfo(name="year", description="Publication year", type="integer"),
]

retriever = SelfQueryRetriever.from_llm(
    llm=ChatOpenAI(temperature=0),
    vectorstore=vectorstore,
    document_contents="Research papers on AI",
    metadata_field_info=metadata_field_info
)

# Auto-generates: filter={"year": {"$gt": 2022}}
docs = retriever.invoke("papers published after 2022 about neural networks")
```

**Best for:** Structured datasets with rich metadata, filtered search.

---

### 5. ParentDocumentRetriever

Stores small chunks for retrieval but returns the larger parent document.

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.text_splitter import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter
)

retriever.add_documents(docs)

# Retrieves small chunk → returns full parent document
results = retriever.invoke("your query")
```

**Best for:** Balancing precision (small chunks) with rich context (large chunks).

---

### 6. EnsembleRetriever

Combines multiple retrievers using Reciprocal Rank Fusion (RRF).

```python
from langchain.retrievers import EnsembleRetriever, BM25Retriever

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 4

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Hybrid search: keyword + semantic
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

docs = ensemble_retriever.invoke("your query")
```

**Best for:** ✅ Hybrid search — best overall recall and precision.

---

### 7. BM25Retriever

Classic keyword-based retrieval (no embeddings needed).

```python
from langchain_community.retrievers import BM25Retriever

retriever = BM25Retriever.from_documents(docs)
retriever.k = 4

results = retriever.invoke("your query")
```

**Best for:** Keyword-heavy queries, exact term matching, no embedding cost.

---

### 8. TimeWeightedVectorStoreRetriever

Boosts relevance of more recently added documents.

```python
from langchain.retrievers import TimeWeightedVectorStoreRetriever

retriever = TimeWeightedVectorStoreRetriever(
    vectorstore=vectorstore,
    decay_rate=0.01,  # lower = slower decay (range: 0.0 to 1.0)
    k=4
)

retriever.add_documents([doc])
results = retriever.invoke("your query")
```

**Best for:** News feeds, support tickets, time-sensitive knowledge bases.

---

## 📊 Master Comparison Tables

### Document Loaders

| Loader | Format | Key Feature | Best For |
|---|---|---|---|
| `TextLoader` | `.txt` | Simple, fast | Notes, logs |
| `PyPDFLoader` | `.pdf` | Page-by-page | Papers, manuals |
| `CSVLoader` | `.csv` | Row-per-document | Tabular data, FAQs |
| `WebBaseLoader` | URL | Web scraping | Articles, docs sites |
| `WikipediaLoader` | Wikipedia | Query-based fetch | Knowledge base |
| `DirectoryLoader` | Any (glob) | Bulk loading | Multiple files |
| `UnstructuredFileLoader` | Mixed | OCR support | Enterprise docs |
| `JSONLoader` | `.json` | jq schema support | API data |
| `NotionDirectoryLoader` | Notion export | Workspace docs | Wikis, notes |
| `GitLoader` | Git repo | Source code files | Code Q&A bots |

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

### Vector Databases

| Vector DB | Hosting | Persistence | Scale | Best For |
|---|---|---|---|---|
| FAISS | Local | Manual save | Small–Medium | Prototyping |
| Chroma | Local / Cloud | ✅ Built-in | Small–Medium | Dev & research |
| Pinecone | Managed Cloud | ✅ Always | Large | Production SaaS |
| Weaviate | Self / Cloud | ✅ Always | Large | Hybrid search |
| Qdrant | Self / Cloud | ✅ Always | Large | Filtered search |
| Milvus | Self / Cloud | ✅ Always | Billion-scale | Enterprise |
| PGVector | Self-hosted | ✅ Postgres | Medium | Postgres users |
| Redis | Self / Cloud | Optional | Medium | Low-latency apps |

---

### Retrievers

| Retriever | Strategy | LLM Required | Best For |
|---|---|---|---|
| `VectorStoreRetriever` | Semantic similarity | ❌ | General purpose ✅ |
| `MultiQueryRetriever` | Query expansion | ✅ | Ambiguous queries |
| `ContextualCompressionRetriever` | Compress chunks | ✅ | Reducing noise |
| `SelfQueryRetriever` | Metadata filtering | ✅ | Structured datasets |
| `ParentDocumentRetriever` | Small-to-big | ❌ | Context preservation |
| `EnsembleRetriever` | Hybrid (BM25 + vector) | ❌ | Best recall ✅ |
| `BM25Retriever` | Keyword (TF-IDF) | ❌ | Exact term matching |
| `TimeWeightedVectorStoreRetriever` | Recency boosting | ❌ | Time-sensitive data |

---

## 🔄 Complete RAG Pipeline Flow

```
  ┌─────────────────────────────────────────────────────────┐
  │                     RAW DATA SOURCES                    │
  │   PDF  │  CSV  │  Web  │  TXT  │  JSON  │  Git  │ ...  │
  └───────────────────────────┬─────────────────────────────┘
                              │
                    ① DOCUMENT LOADERS
              (TextLoader, PyPDFLoader, CSVLoader,
               WebBaseLoader, DirectoryLoader, ...)
                              │
                              ▼
                    LangChain Documents
                  [ page_content + metadata ]
                              │
                    ② TEXT SPLITTERS
         (RecursiveCharacterTextSplitter, TokenTextSplitter,
          MarkdownHeaderTextSplitter, SpacyTextSplitter, ...)
                              │
                              ▼
                       Chunked Documents
                  [ chunk_size + chunk_overlap ]
                              │
                    ③ EMBEDDING MODEL
              (OpenAIEmbeddings, HuggingFaceEmbeddings, ...)
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────┐
  │                    ④ VECTOR DATABASE                    │
  │         FAISS │ Chroma │ Pinecone │ Qdrant │ Milvus     │
  │         PGVector │ Weaviate │ Redis Vector Store        │
  │        [ stores embeddings + metadata + raw text ]      │
  └───────────────────────────┬─────────────────────────────┘
                              │
                    ⑤ RETRIEVERS
        (VectorStoreRetriever, EnsembleRetriever,
         MultiQueryRetriever, ParentDocumentRetriever, ...)
                              │
                              ▼
                    Retrieved Context Chunks
                              │
                    ⑥ LLM (GPT / Claude / Gemini)
                              │
                              ▼
                       ✅ Final Answer
```

---

## 📝 Quick Tips

### Document Loaders
- Use `DirectoryLoader` with `glob` patterns to bulk-load files efficiently.
- Always set `encoding="utf-8"` in `TextLoader` to avoid encoding errors.
- Add rich **metadata** at load time (`source`, `date`, `author`) — retrievers can filter on it later.

### Text Splitters
- Always set `chunk_overlap` to **10–20%** of `chunk_size` to preserve context at boundaries.
- Use `RecursiveCharacterTextSplitter` as your **default** — it handles most cases well.
- For **token-limited models**, prefer `TokenTextSplitter` over character-based splitters.
- Use `MarkdownHeaderTextSplitter` or `HTMLHeaderTextSplitter` for structured formats — they preserve semantic hierarchy.

### Vector Databases
- Use **FAISS or Chroma** for local development, **Pinecone or Qdrant** for production.
- Always index **metadata** fields you plan to filter on (source, date, category).
- For cost savings, cache embeddings so you only embed documents once.

### Retrievers
- **EnsembleRetriever (BM25 + vector)** consistently outperforms either alone — use it when accuracy matters most.
- **SelfQueryRetriever** is powerful but requires a well-defined metadata schema upfront.
- Use **MMR** (`search_type="mmr"`) to avoid returning repetitive chunks from similar documents.
- **ParentDocumentRetriever** solves the chunk-size dilemma — small for retrieval, large for context.
- Always evaluate retrieval quality with metrics like **MRR**, **NDCG**, or **Recall@K** before tuning the LLM.

---

*Complete RAG pipeline study notes — Document Loaders · Text Splitters · Vector Databases · Retrievers*
