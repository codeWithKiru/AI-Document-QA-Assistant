from knowledge_graph import (
    create_knowledge_graph,
    add_relationship,
    extract_relationships
)

graph = create_knowledge_graph()

relationships = extract_relationships(
    text="Python is used for machine learning and data analysis.",
    filename="test.pdf",
    page=1
)

for item in relationships:
    add_relationship(
        graph,
        item["subject"],
        item["relation"],
        item["object"],
        item["filename"],
        item["page"]
    )

print("Extracted relationships:", relationships)
print("Graph nodes:", list(graph.nodes(data=True)))
print("Graph edges:", list(graph.edges(data=True)))