# AI Document Q&A Assistant

🚀 Live Demo – https://ai-document-app-assistant-2mry2pqbf9jmnzvfzudnjy.streamlit.app/

An intelligent, graph-enhanced Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions using natural language.

Built with **Streamlit, Google Gemini, LangChain, and NetworkX**, the application combines semantic retrieval, keyword search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and knowledge graph context to improve document retrieval and generate source-supported answers.

## Application Screenshots

### Application Home Page
![Application Home](screenshots/app_home.png)

### Knowledge Graph Visualization
![Knowledge Graph](screenshots/knowledge_graph.png)

### Question Answering with Source Citations
![Q&A with Citations](screenshots/qa_with_citations.png)

## Key Features

### Document Processing
- Upload and process multiple PDF documents.
- Extract text and split documents into manageable chunks.
- Preserve document metadata, including source filenames and page numbers.

### Advanced Hybrid Retrieval
- Generate document embeddings using Google Gemini.
- Perform semantic similarity search.
- Retrieve keyword-based results using BM25.
- Combine rankings using Reciprocal Rank Fusion (RRF).
- Improve retrieval relevance with Cross-Encoder reranking.

### Knowledge Graph Integration
- Extract entities and relationships from document chunks using Gemini.
- Build a directed knowledge graph using NetworkX.
- Store relationship source information, including filenames and page numbers.
- Retrieve relevant graph context to supplement document-based retrieval.

### AI-Powered Question Answering
- Generate contextual answers using Google Gemini.
- Combine retrieved document chunks, graph context, and conversation history.
- Display source filename and page references.
- Verify answer grounding and citation references.
- Grounding verification using Gemini as an LLM judge.
- Citation verification by matching source filenames and page numbers against retrieved documents.

### Additional Features
- AI-generated document insights.
- Suggested questions based on uploaded documents.
- Evaluation dashboard for retrieval performance.
- Chat history and conversation export in TXT and PDF formats.

## System Architecture

The application follows a graph-enhanced RAG pipeline.

1. **PDF Extraction:** Extract text and metadata from uploaded PDF documents.
2. **Text Chunking:** Divide extracted text into smaller chunks while retaining source information.
3. **Embedding Generation:** Generate vector embeddings using Google's Gemini embedding model.
4. **Hybrid Retrieval:** Retrieve relevant chunks using semantic similarity search and BM25 keyword search.
5. **Rank Fusion:** Combine retrieval results using Reciprocal Rank Fusion.
6. **Reranking:** Apply a Cross-Encoder to improve the ordering of retrieved chunks.
7. **Knowledge Graph Construction:** Extract entities and relationships and store them in a NetworkX graph.
8. **Context Retrieval:** Retrieve relevant graph relationships alongside document chunks.
9. **Answer Generation:** Pass the retrieved context to Gemini to generate an answer with source references.
10. **Verification:** Check answer grounding and whether citations match retrieved sources.

## Retrieval Pipeline

```text
          PDF Documents
                 |
                 v
          Text Extraction
                 |
                 v
            Chunking
                 |
          +------+------+
          |             |
          v             v
    Gemini Embeddings   BM25 Search
          |             |
          v             v
    Semantic Search   Keyword Search
          |             |
          +------+------+
                 |
                 v
       Reciprocal Rank Fusion
                 |
                 v
        Cross-Encoder Reranking
                 |
                 v
       Relevant Document Chunks
                 |
                 +------------------+
                 |                  |
                 v                  v
          Knowledge Graph     Conversation
             Context            History
                 |                  |
                 +--------+---------+
                          |
                          v
                  Gemini LLM
                          |
                          v
                 Generated Answer
                          |
                          v
                Source Verification
```

## Retrieval Evaluation

The retrieval pipeline was evaluated using a small benchmark containing five questions based on a single PDF document.

The following results compare retrieval performance before and after Cross-Encoder reranking.

| Evaluation Metric | Before Reranking (RRF) | After Reranking |
|---|---:|---:|
| Recall@3 | 50% | 95% |
| Precision@3 | 33.33% | 60% |
| MRR@3 | 70% | 86.67% |

**Observations:**
- Recall@3 improved, indicating that more relevant chunks appeared in the top three results.
- Precision@3 improved, indicating better relevance among the retrieved results.
- MRR@3 improved, indicating that relevant results were generally ranked higher.

*Note: These results are from a limited five-question benchmark on one document. They demonstrate the observed improvement in this evaluation and should not be interpreted as general performance guarantees.*

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding Model |
| RAG Framework | LangChain |
| Vector Store | InMemoryVectorStore |
| Keyword Retrieval | BM25 (rank-bm25) |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | Sentence Transformers Cross-Encoder |
| Knowledge Graph | NetworkX |
| PDF Processing | PyPDF |
| Evaluation | Custom retrieval evaluation |
| Export | ReportLab |

## Project Structure

```text
AI-Document-QA-Assistant/
│
├── .devcontainer/
├── .github/
│   └── workflows/
│       └── python-ci.yml
├── screenshots/
│   ├── app_home.png
│   ├── knowledge_graph.png
│   └── qa_with_citations.png
│
├── app.py
├── pdf_reader.py
├── text_splitter.py
├── rag.py
├── gemini_service.py
├── knowledge_graph.py
├── insights.py
├── suggestions.py
├── evaluation.py
├── evaluation_dataset.json
├── test_knowledge_graph.py
├── test_reranker.py
├── check_models.py
├── models.txt
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/codeWithKiru/AI-Document-QA-Assistant.git
cd AI-Document-QA-Assistant
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The Cross-Encoder model may download automatically the first time it is used.

### 4. Configure the Gemini API key

Copy the `.env.example` file to `.env`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```
**Mac/Linux:**
```bash
cp .env.example .env

Open the `.env` file and replace the placeholder with your own Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key

Keep your API key private. Never commit your `.env` file or expose credentials in source code.
```
### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## How to Use

1. Launch the Streamlit application.
2. Upload one or more PDF documents.
3. Click **Process Documents** and wait for processing to complete.
4. Explore document insights and the knowledge graph.
5. Ask questions through the chat interface.
6. Review retrieved sources and page references.
7. Export the conversation as a TXT or PDF file.

## Running Tests

Run the automated tests using:

```bash
python -m pytest -v
```

These tests cover knowledge graph construction, relationship handling, and retrieval functionality.

## Limitations

- The current vector store uses `InMemoryVectorStore`, so indexed vectors are not persisted between application restarts.
- Knowledge graph retrieval depends on the quality of extracted entities and relationships.
- Answer quality depends on PDF extraction, chunking, retrieval relevance, and LLM output.
- Gemini API usage is subject to account quotas and rate limits.
- Retrieval evaluation currently uses a small, single-document benchmark.

## Future Improvements

- Persistent vector storage.
- Improved multi-document source filtering.
- More advanced graph traversal and entity disambiguation.
- Larger and more diverse retrieval evaluation datasets.
- More comprehensive automated answer-faithfulness evaluation.

## Project Scope

This project implements an **advanced, graph-enhanced RAG pipeline inspired by Knowledge-Augmented Generation (KAG)** concepts. It is not a complete implementation of the official KAG framework.

## Author

**Kiruthika M E**

GitHub: https://github.com/codeWithKiru
