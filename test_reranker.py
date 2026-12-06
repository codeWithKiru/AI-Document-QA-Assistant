from rag import retrieve_chunks
from langchain_core.documents import Document


class DummyVectorStore:

    def __init__(self, documents):
        self.documents = documents
        self.bm25_retriever = self

    def similarity_search(self, question, k=3):
        return self.documents[:k]

    def invoke(self, question):
        return self.documents[1:4]


documents = [
    Document(
        page_content="Random Forest is an ensemble learning algorithm.",
        metadata={
            "chunk_id": "chunk_1",
            "filename": "test.pdf",
            "page": 1
        }
    ),
    Document(
        page_content="Python is widely used for machine learning.",
        metadata={
            "chunk_id": "chunk_2",
            "filename": "test.pdf",
            "page": 2
        }
    ),
    Document(
        page_content="SHAP explains machine learning model predictions.",
        metadata={
            "chunk_id": "chunk_3",
            "filename": "test.pdf",
            "page": 3
        }
    ),
    Document(
        page_content="HTML is used to structure web pages.",
        metadata={
            "chunk_id": "chunk_4",
            "filename": "test.pdf",
            "page": 4
        }
    )
]
store = DummyVectorStore(documents)

results = retrieve_chunks(
    store,
    "Which algorithm is used for ensemble learning?"
)

for result in results:
    print(result["text"])

def test_retrieve_chunks():
    results = retrieve_chunks(
        store,
        "Which algorithm is used for ensemble learning?"
    )

    assert len(results) > 0
    assert len(results) <= 3
    assert all("chunk_id" in result for result in results)
    assert all("text" in result for result in results)