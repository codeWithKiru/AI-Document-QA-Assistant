import json
from pathlib import Path

from rag import retrieve_chunks_with_stages


def precision_at_k(ranked_ids, relevant_ids, k):
    retrieved = ranked_ids[:k]

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_ids
    ) / k


def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0

    retrieved = set(ranked_ids[:k])

    return len(retrieved & relevant_ids) / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids, relevant_ids, k):
    for rank, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def calculate_metrics(ranked_ids, relevant_ids, k):

    return {
        "precision_at_k": precision_at_k(
            ranked_ids, relevant_ids, k
        ),
        "recall_at_k": recall_at_k(
            ranked_ids, relevant_ids, k
        ),
        "mrr_at_k": reciprocal_rank_at_k(
            ranked_ids, relevant_ids, k
        )
    }


def evaluate_retrieval(vector_store, dataset_path="evaluation_dataset.json", k=3):

    dataset_path = Path(dataset_path)

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset.get("questions", [])

    if not questions:
        raise ValueError("No benchmark questions found.")

    available_ids = {
        chunk["chunk_id"]
        for chunk in vector_store.all_chunks
    }

    question_results = []

    for item in questions:

        question_id = item["id"]
        question = item["question"]

        relevant_ids = set(item["relevant_chunk_ids"])

        missing_ids = relevant_ids - available_ids

        if missing_ids:
            raise ValueError(
                f"{question_id}: Relevant chunk IDs not found: "
                f"{sorted(missing_ids)}"
            )

        stages = retrieve_chunks_with_stages(
            vector_store,
            question,
            k=k
        )

        rrf_ids = [
            chunk["chunk_id"]
            for chunk in stages["rrf"]
        ]

        reranked_ids = [
            chunk["chunk_id"]
            for chunk in stages["reranked"]
        ]

        question_results.append({
            "id": question_id,
            "question": question,
            "rrf": calculate_metrics(
                rrf_ids, relevant_ids, k
            ),
            "reranked": calculate_metrics(
                reranked_ids, relevant_ids, k
            ),
            "rrf_retrieved_ids": rrf_ids[:k],
            "reranked_retrieved_ids": reranked_ids[:k]
        })

    def calculate_average(stage):

        metric_names = [
            "precision_at_k",
            "recall_at_k",
            "mrr_at_k"
        ]

        return {
            metric: sum(
                result[stage][metric]
                for result in question_results
            ) / len(question_results)
            for metric in metric_names
        }

    return {
        "k": k,
        "total_questions": len(question_results),
        "results": question_results,
        "summary": {
            "rrf": calculate_average("rrf"),
            "reranked": calculate_average("reranked")
        }
    }