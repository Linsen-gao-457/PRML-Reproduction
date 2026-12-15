import numpy as np
import pytest

from prml.graphical_models import (
    ChainMRF,
    DiscreteBayesianNetwork,
    Factor,
    FactorGraph,
    IsingDenoiser,
)


def random_tree(rng):
    """Factor graph of Figure 8.51: fa(x1,x2), fb(x2,x3), fc(x2,x4), plus extras."""
    cards = {"x1": 2, "x2": 3, "x3": 2, "x4": 4, "x5": 2}
    scopes = [("x1", "x2"), ("x2", "x3"), ("x2", "x4"), ("x4",), ("x3", "x5")]
    factors = [
        Factor(scope, rng.random([cards[v] for v in scope]) + 0.05) for scope in scopes
    ]
    return FactorGraph(cards, factors)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("evidence", [None, {"x3": 1}, {"x1": 0, "x4": 2}])
def test_sum_product_matches_brute_force(seed, evidence):
    graph = random_tree(np.random.default_rng(seed))
    exact = graph.brute_force_marginals(evidence)
    for variable, marginal in graph.sum_product(evidence).items():
        np.testing.assert_allclose(marginal, exact[variable], atol=1e-12)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("evidence", [None, {"x2": 0}])
def test_max_sum_matches_brute_force(seed, evidence):
    graph = random_tree(np.random.default_rng(seed))
    assignment, log_max = graph.max_sum(evidence)
    expected, expected_log_max = graph.brute_force_map(evidence)
    assert assignment == expected
    assert log_max == pytest.approx(expected_log_max)


def test_max_sum_is_not_the_product_of_marginal_maxima():
    # Joint table from Section 8.4.5: marginal maxima give (0, 0), joint max is (1, 0).
    table = np.array([[0.3, 0.3], [0.4, 0.0]])  # indexed [x, y]
    graph = FactorGraph({"x": 2, "y": 2}, [Factor(("x", "y"), table)])
    marginals = graph.sum_product()
    assert (marginals["x"].argmax(), marginals["y"].argmax()) == (0, 0)
    assert graph.max_sum()[0] == {"x": 1, "y": 0}


def test_handles_forests_and_unconnected_variables():
    graph = FactorGraph(
        {"a": 2, "b": 2, "c": 3},
        [Factor(("a", "b"), [[1.0, 2.0], [3.0, 4.0]])],
    )
    marginals = graph.sum_product()
    np.testing.assert_allclose(marginals["c"], np.ones(3) / 3)
    np.testing.assert_allclose(marginals["a"], [0.3, 0.7])


def test_rejects_loops():
    cards = {"a": 2, "b": 2, "c": 2}
    table = np.ones((2, 2))
    graph = FactorGraph(
        cards,
        [
            Factor(("a", "b"), table),
            Factor(("b", "c"), table),
            Factor(("c", "a"), table),
        ],
    )
    assert not graph.is_tree()
    with pytest.raises(ValueError, match="loop"):
        graph.sum_product()


def test_factor_graph_from_bayesian_network_has_same_joint():
    network = DiscreteBayesianNetwork(
        parents={"a": [], "b": ["a"], "c": ["a"]},
        cardinalities={"a": 2, "b": 3, "c": 2},
        cpts={
            "a": [0.3, 0.7],
            "b": [[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]],
            "c": [[0.9, 0.1], [0.4, 0.6]],
        },
    )
    graph = network.to_factor_graph()
    assert graph.is_tree()
    np.testing.assert_allclose(graph.joint_table(), network.joint_table())
    np.testing.assert_allclose(
        graph.sum_product({"c": 1})["b"], network.query("b", {"c": 1})
    )


def test_factor_graph_from_markov_random_field():
    potentials = {("a", "b"): [[2.0, 1.0], [1.0, 2.0]], ("b",): [1.0, 3.0]}
    graph = FactorGraph.from_markov_random_field({"a": 2, "b": 2}, potentials)
    joint = graph.joint_table()
    np.testing.assert_allclose(joint, [[2.0, 3.0], [1.0, 6.0]])


def test_chain_message_passing_matches_brute_force():
    rng = np.random.default_rng(3)
    sizes = [3, 2, 4, 3, 2]
    potentials = [rng.random((sizes[i], sizes[i + 1])) + 0.1 for i in range(4)]
    unary = [rng.random(k) + 0.1 for k in sizes]
    chain = ChainMRF(potentials, unary)

    joint = chain.joint_table()
    for n, marginal in enumerate(chain.marginals()):
        others = tuple(i for i in range(len(sizes)) if i != n)
        np.testing.assert_allclose(marginal, joint.sum(axis=others), atol=1e-12)
    for n, pair in enumerate(chain.pairwise_marginals()):
        others = tuple(i for i in range(len(sizes)) if i not in (n, n + 1))
        np.testing.assert_allclose(pair, joint.sum(axis=others), atol=1e-12)

    unnormalized = unary[0]
    for psi, u in zip(potentials, unary[1:]):
        unnormalized = (
            unnormalized[..., None]
            * psi.reshape((1,) * (unnormalized.ndim - 1) + psi.shape)
            * u
        )
    assert chain.log_partition == pytest.approx(np.log(unnormalized.sum()))


def brute_force_ising_minimum(model, y):
    best, best_energy = None, np.inf
    for code in range(2**y.size):
        bits = (code >> np.arange(y.size)) & 1
        x = (2 * bits - 1).reshape(y.shape)
        energy = model.energy(x, y)
        if energy < best_energy:
            best, best_energy = x, energy
    return best, best_energy


@pytest.mark.parametrize("seed", range(4))
def test_graph_cut_finds_global_minimum(seed):
    rng = np.random.default_rng(seed)
    y = rng.choice([-1, 1], size=(3, 4))
    model = IsingDenoiser(h=rng.normal(scale=0.5), beta=1.0, eta=rng.uniform(0.5, 2.5))
    _, best_energy = brute_force_ising_minimum(model, y)
    assert model.energy(model.graph_cut(y), y) == pytest.approx(best_energy)


def test_icm_never_increases_energy_and_cleans_isolated_noise():
    y = -np.ones((8, 8), dtype=int)
    y[3, 4] = 1  # one flipped pixel
    model = IsingDenoiser(h=0.0, beta=1.0, eta=2.1)
    x, energies = model.icm(y)
    assert np.all(np.diff(energies) <= 1e-12)
    np.testing.assert_array_equal(x, -np.ones((8, 8)))


def exact_ising_marginals(model, y):
    """p(x_i = +1 | y) by enumerating every configuration of a small image."""
    p_plus = np.zeros(y.shape)
    total = 0.0
    for code in range(2**y.size):
        x = (2 * ((code >> np.arange(y.size)) & 1) - 1).reshape(y.shape)
        weight = np.exp(-model.energy(x, y))
        total += weight
        p_plus += weight * (x == 1)
    return p_plus / total


@pytest.mark.parametrize("seed", range(3))
def test_loopy_bp_is_exact_on_a_single_row(seed):
    # A one-row image is a chain, so the grid has no loops and BP is exact.
    rng = np.random.default_rng(seed)
    y = rng.choice([-1, 1], size=(1, 9))
    model = IsingDenoiser(h=rng.normal(scale=0.3), beta=0.8, eta=1.2)
    _, p_plus, _ = model.loopy_belief_propagation(y, max_iterations=500, tol=1e-12)
    np.testing.assert_allclose(p_plus, exact_ising_marginals(model, y), atol=1e-8)


def test_loopy_bp_approximates_marginals_on_a_small_grid():
    rng = np.random.default_rng(0)
    y = rng.choice([-1, 1], size=(3, 4))
    model = IsingDenoiser(h=0.0, beta=0.4, eta=1.0)
    x, p_plus, _ = model.loopy_belief_propagation(y, max_iterations=500, tol=1e-12)
    exact = exact_ising_marginals(model, y)
    np.testing.assert_allclose(p_plus, exact, atol=0.05)
    np.testing.assert_array_equal(x, np.where(exact > 0.5, 1, -1))


def test_loopy_bp_cleans_isolated_noise():
    y = -np.ones((8, 8), dtype=int)
    y[3, 4] = 1
    x, _, _ = IsingDenoiser(h=0.0, beta=1.0, eta=2.1).loopy_belief_propagation(y)
    np.testing.assert_array_equal(x, -np.ones((8, 8)))


def test_from_probabilities_matches_pairwise_tables():
    a, b = 0.9, 0.8
    model = IsingDenoiser.from_probabilities(a, b)
    # exp(beta * x_i x_j) is proportional to [[a, 1 - a], [1 - a, a]].
    assert np.exp(2 * model.beta) == pytest.approx(a / (1 - a))
    assert np.exp(2 * model.eta) == pytest.approx(b / (1 - b))
    assert model.h == 0.0
    with pytest.raises(ValueError, match="neighbor_agreement"):
        IsingDenoiser.from_probabilities(1.0, 0.9)
