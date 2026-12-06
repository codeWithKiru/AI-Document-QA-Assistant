
from knowledge_graph import create_knowledge_graph, add_relationship


def test_create_knowledge_graph():
    graph = create_knowledge_graph()

    assert graph is not None
    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0


def test_add_relationship():
    graph = create_knowledge_graph()

    add_relationship(
        graph,
        "Python",
        "used_for",
        "Machine Learning",
        "test.pdf",
        1
    )

    assert graph.has_edge("Python", "Machine Learning")
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1


def test_relationship_source_metadata():
    graph = create_knowledge_graph()

    add_relationship(
        graph,
        "Python",
        "used_for",
        "Machine Learning",
        "test.pdf",
        1
    )

    edge_data = graph.get_edge_data("Python", "Machine Learning")

    assert edge_data is not None
    assert len(edge_data["relationships"]) > 0
