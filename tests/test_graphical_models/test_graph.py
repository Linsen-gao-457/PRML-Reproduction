import pytest

from prml.graphical_models import DirectedAcyclicGraph


@pytest.fixture
def section_8_2_2_graph():
    # a -> e <- f, e -> c, f -> b (the d-separation example of Section 8.2.2)
    return DirectedAcyclicGraph({"e": ["a", "f"], "c": ["e"], "b": ["f"]})


def test_topological_order_puts_parents_first(section_8_2_2_graph):
    order = section_8_2_2_graph.nodes
    for parent, child in section_8_2_2_graph.edges:
        assert order.index(parent) < order.index(child)


def test_rejects_cycles_and_self_loops():
    with pytest.raises(ValueError, match="cycle"):
        DirectedAcyclicGraph({"a": ["b"], "b": ["c"], "c": ["a"]})
    with pytest.raises(ValueError, match="own parent"):
        DirectedAcyclicGraph({"a": ["a"]})


def test_book_d_separation_examples(section_8_2_2_graph):
    graph = section_8_2_2_graph
    # Observing c (a descendant of the head-to-head node e) opens the path.
    assert not graph.is_d_separated("a", "b", given=["c"])
    # Observing the tail-to-tail node f blocks the only path.
    assert graph.is_d_separated("a", "b", given=["f"])


@pytest.mark.parametrize(
    "parents, given, separated",
    [
        ({"a": ["c"], "b": ["c"]}, [], False),  # tail-to-tail, unobserved
        ({"a": ["c"], "b": ["c"]}, ["c"], True),  # tail-to-tail, observed
        ({"c": ["a"], "b": ["c"]}, [], False),  # head-to-tail, unobserved
        ({"c": ["a"], "b": ["c"]}, ["c"], True),  # head-to-tail, observed
        ({"c": ["a", "b"]}, [], True),  # head-to-head, unobserved
        ({"c": ["a", "b"]}, ["c"], False),  # head-to-head, observed
        ({"c": ["a", "b"], "d": ["c"]}, ["d"], False),  # descendant observed
    ],
)
def test_three_canonical_structures(parents, given, separated):
    graph = DirectedAcyclicGraph(parents)
    assert graph.is_d_separated("a", "b", given=given) is separated


def test_d_separation_rejects_overlapping_sets(section_8_2_2_graph):
    with pytest.raises(ValueError, match="disjoint"):
        section_8_2_2_graph.is_d_separated("a", "b", given=["a"])
    with pytest.raises(ValueError, match="Unknown"):
        section_8_2_2_graph.is_d_separated("a", "z")


def test_moralization_marries_parents_and_drops_directions():
    graph = DirectedAcyclicGraph({"x4": ["x1", "x2", "x3"]})
    moral = graph.moralize()
    expected = {
        frozenset(p)
        for p in [
            ("x1", "x4"),
            ("x2", "x4"),
            ("x3", "x4"),
            ("x1", "x2"),
            ("x1", "x3"),
            ("x2", "x3"),
        ]
    }
    assert {frozenset(e) for e in moral.edges} == expected
    assert {frozenset(e) for e in graph.married_pairs()} == {
        frozenset(p) for p in [("x1", "x2"), ("x1", "x3"), ("x2", "x3")]
    }
