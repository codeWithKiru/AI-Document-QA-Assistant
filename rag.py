import os

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

# from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", google_api_key=os.getenv("GOOGLE_API_KEY")
)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def create_vector_store(chunks):

    documents = []

    for chunk in chunks:

        documents.append(
            Document(
                page_content=chunk["text"],
                metadata={"filename": chunk["filename"], "page": chunk["page"]},
            )
        )

    # vector_store = FAISS.from_documents(
    vector_store = InMemoryVectorStore.from_documents(documents, embeddings)

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 3

    vector_store.all_chunks = chunks
    vector_store.bm25_retriever = bm25_retriever

    return vector_store


def retrieve_chunks(vector_store, question, k=3):

    # Semantic search
    vector_docs = vector_store.similarity_search(question, k=k)

    # Keyword search
    bm25_docs = vector_store.bm25_retriever.invoke(question)

    # Reciprocal Rank Fusion
    scores = {}
    documents = {}

    for rank, doc in enumerate(vector_docs):
        key = (doc.metadata["filename"], doc.metadata["page"], doc.page_content)
        scores[key] = scores.get(key, 0) + 1 / (60 + rank + 1)
        documents[key] = doc

    for rank, doc in enumerate(bm25_docs):
        key = (doc.metadata["filename"], doc.metadata["page"], doc.page_content)
        scores[key] = scores.get(key, 0) + 1 / (60 + rank + 1)
        documents[key] = doc

    # Sort by RRF score
    ranked_keys = sorted(scores, key=scores.get, reverse=True)

    # Prepare question-document pairs
    rerank_pairs = [
        [question, documents[key].page_content]
        for key in ranked_keys
    ]

    # Cross-encoder reranking
    rerank_scores = reranker.predict(rerank_pairs)

    # Sort documents by reranking scores
    reranked_results = sorted(
        zip(rerank_scores, ranked_keys),
        key=lambda x: x[0],
        reverse=True
    )

    retrieved = []

    for score, key in reranked_results[:k]:
        doc = documents[key]

        retrieved.append({
            "filename": doc.metadata["filename"],
            "page": doc.metadata["page"],
            "text": doc.page_content
        })

    return retrieved