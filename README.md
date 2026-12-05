# AI Document Q&A Assistant

An AI-powered PDF question-answering application built with Streamlit and Google Gemini. It combines semantic search, BM25 keyword search, reciprocal rank fusion, cross-encoder reranking, and a knowledge graph to retrieve relevant document information and generate cited answers.

## Features

- Upload and process one or more PDF documents.
- Extract PDF text and split it into chunks.
- Generate embeddings with Google Gemini.
- Perform hybrid retrieval using semantic search and BM25 keyword search.
- Combine retrieval rankings using Reciprocal Rank Fusion (RRF).
- Rerank retrieved chunks with a Cross-Encoder.
- Extract entities and relationships to build a NetworkX knowledge graph.
- Retrieve related graph context for questions.
- Generate answers with Google Gemini and show source filename/page references.
- Generate AI-powered document insights.
- Maintain chat history and export conversations as TXT or PDF.

## Architecture

1. **PDF processing:** Extract text from uploaded PDFs and split it into chunks with source metadata.
2. **Embedding and indexing:** Create Gemini embeddings and store document vectors in an in-memory vector store.
3. **Hybrid retrieval:** Run semantic similarity search and BM25 keyword retrieval, then combine rankings with RRF.
4. **Reranking:** Use a Cross-Encoder to rerank candidate chunks for the current question.
5. **Knowledge graph:** Extract entity relationships from document chunks and store them in a NetworkX directed graph.
6. **Answer generation:** Pass retrieved document chunks, relevant graph context, and conversation history to Gemini. Display source references with the answer.

> This is a graph-enhanced RAG application inspired by knowledge-augmented generation approaches. It is not an implementation of the complete KAG framework.

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- LangChain
- InMemoryVectorStore
- BM25 (`rank-bm25`)
- Sentence Transformers / Cross-Encoder
- NetworkX
- ReportLab

## Project Structure

```text
AI-Document-QA-Assistant/
├── app.py
├── pdf_reader.py
├── text_splitter.py
├── rag.py
├── gemini_service.py
├── knowledge_graph.py
├── insights.py
├── suggestions.py
├── requirements.txt
├── .env
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd AI-Document-QA-Assistant
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The Cross-Encoder model may download the first time it is used, so the initial startup can take longer.

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Do not commit `.env` or publish your API key. Add `.env` and `venv/` to `.gitignore`.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal.

## Usage

1. Upload one or more PDF files in the sidebar.
2. Select **Process Documents** and wait for processing to finish.
3. Review the document dashboard, AI insights, and knowledge graph.
4. Ask questions using the chat input or Quick AI Actions.
5. Expand **Retrieved Sources** to inspect the supporting document excerpts and page references.
6. Export the conversation as a TXT or PDF file when needed.

## Notes and Limitations

- The current vector store is `InMemoryVectorStore`; indexed vectors are held in application memory and are not persisted between app restarts.
- FAISS is not used in the current implementation.
- Gemini API usage is subject to the quota and rate limits of the configured API account.
- The quality of answers and graph relationships depends on PDF text extraction, chunking, retrieval, and model output.
- Upload only documents you are permitted to process. Avoid exposing confidential documents or API keys.

## Future Improvements

- Persistent vector storage.
- More robust multi-document source filtering.
- Improved graph exploration and relationship disambiguation.
- Automated evaluation of retrieval quality and answer faithfulness.

