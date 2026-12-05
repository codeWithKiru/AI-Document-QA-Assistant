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
        metadata={"filename": "test.pdf", "page": 1}
    ),
    Document(
        page_content="Python is widely used for machine learning.",
        metadata={"filename": "test.pdf", "page": 2}
    ),
    Document(
        page_content="SHAP explains machine learning model predictions.",
        metadata={"filename": "test.pdf", "page": 3}
    ),
    Document(
        page_content="HTML is used to structure web pages.",
        metadata={"filename": "test.pdf", "page": 4}
    )
]

store = DummyVectorStore(documents)

results = retrieve_chunks(
    store,
    "Which algorithm is used for ensemble learning?"
)

for result in results:
    print(result["text"])