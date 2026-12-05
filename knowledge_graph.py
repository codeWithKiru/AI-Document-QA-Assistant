import json
import re
import networkx as nx
from gemini_service import llm


def create_knowledge_graph():
    """Create an empty knowledge graph."""
    return nx.DiGraph()


def add_relationship(graph, subject, relation, object, filename, page):
    """Add an entity relationship with source information."""

    graph.add_node(subject)
    graph.add_node(object)

    if not graph.has_edge(subject, object):
        graph.add_edge(
            subject,
            object,
            relation=relation,
            filename=filename,
            page=page
        )

    return graph




def extract_relationships(text, filename, page):
    prompt = f"""
You are an expert knowledge graph relationship extractor.

Extract meaningful, functional relationships between entities
explicitly described in the document.

Focus on:
1. Technologies and their actual functions.
2. Algorithms and the problems they solve.
3. Programming languages and how they are used.
4. Frameworks and the applications they support.
5. Projects and their objectives.
6. Tools and the tasks they perform.

Use specific relationship labels:
- uses
- built_using
- implemented_with
- used_for
- applied_to
- performs
- predicts
- improves
- supports
- automates

IMPORTANT:
- Extract only relationships explicitly supported by the document.
- Do not create relationships based only on section headings.
- Do not create category relationships such as:
  "SQL --used_for--> Programming & Tools".
- Do not connect two entities merely because they appear together.
- Prefer meaningful functional relationships.
- Preserve actual entity names.
- Avoid duplicate relationships.
- Return an empty list if no meaningful relationship exists.


Return ONLY valid JSON in this exact format:
[
    {{
        "subject": "LangChain",
        "relation": "used_for",
        "object": "developing GenAI applications"
    }},
    {{
        "subject": "LLMs",
        "relation": "used_for",
        "object": "summarization"
    }}
]

If no meaningful relationships exist, return [].
Do not use additional keys.

Document text:
{text}
"""

    try:
        response = llm.invoke(prompt)
        content = response.content

        if isinstance(content, list):
            content = "\n".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )

        content = content.replace("\r", " ").replace("\n", " ").strip()
        match = re.search(r"\[.*\]", content)

        if not match:
            return []

        

        relationships = json.loads(match.group())

        return [
            {
                "subject": item["subject"],
                "relation": item["relation"],
                "object": item["object"],
                "filename": filename,
                "page": page
            }
            for item in relationships
            if isinstance(item, dict)
            and all(
                key in item and isinstance(item[key], str) and item[key].strip()
                for key in ["subject", "relation", "object"]
            )
        ]

    except Exception as e:
        print(f"Relationship extraction error: {e}")
        return []


def retrieve_graph_context(graph, question):
    """Retrieve relevant relationships within two hops."""

    stop_words = {
        "what", "how", "why", "when", "where", "which",
        "the", "and", "for", "with", "from", "does",
        "did", "are", "is", "was", "were", "can",
        "could", "used", "use", "explain", "describe","project", "projects",
        "application", "applications",
        "document", "documents",
        "described", "support"
    }

    question_words = {
        word.lower().strip(".,?!:;()")
        for word in question.split()
        if len(word) > 2
        and word.lower().strip(".,?!:;()") not in stop_words
    }

    matched_nodes = set()

    for node in graph.nodes():
        node_words = {
            word.lower().strip(".,?!:;()")
            for word in node.split()
        }

        node_text = node.lower()

        if node_text in question.lower() or question_words.intersection(node_words):
            matched_nodes.add(node)

    frontier = set(matched_nodes)
    visited = set(matched_nodes)
    relevant_edges = set()

    for _ in range(2):
        next_frontier = set()

        for node in frontier:

            for neighbor in graph.successors(node):
                relevant_edges.add((node, neighbor))
                if neighbor not in visited:
                    next_frontier.add(neighbor)

            for neighbor in graph.predecessors(node):
                relevant_edges.add((neighbor, node))
                if neighbor not in visited:
                    next_frontier.add(neighbor)

        visited.update(next_frontier)
        frontier = next_frontier

    scored_results = []

    for subject, obj in relevant_edges:
        data = graph.get_edge_data(subject, obj)

        relationship_text = (
            f"{subject} {data['relation']} {obj}"
        ).lower()

        score = sum(
            1 for word in question_words
            if word in relationship_text
        )

        if score > 0:
            scored_results.append((
                score,
                f"{subject} --{data['relation']}--> {obj} "
                f"(Source: {data['filename']}, Page: {data['page']})"
            ))

    scored_results.sort(key=lambda item: item[0], reverse=True)

    return [item[1] for item in scored_results[:8]]
