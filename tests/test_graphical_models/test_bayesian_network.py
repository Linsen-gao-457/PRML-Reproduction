import numpy as np
import pytest

from prml.graphical_models import DiscreteBayesianNetwork, LinearGaussianNetwork


@pytest.fixture
def fuel_network():
    # Section 8.2.1: battery B, fuel F, gauge G; state 1 = charged / full / reads full.
    p_gauge_full = np.array([[0.1, 0.2], [0.2, 0.8]])  # indexed [B, F]
    return DiscreteBayesianNetwork(
        parents={"B": [], "F": [], "G": ["B", "F"]},
        cardinalities={"B": 2, "F": 2, "G": 2},
        cpts={
            "B": [0.1, 0.9],
            "F": [0.1, 0.9],
            "G": np.stack([1 - p_gauge_full, p_gauge_full], axis=-1),
        },
    )


def test_joint_table_is_normalized_and_matches_joint_probability(fuel_network):
    joint = fuel_network.joint_table()
    assert joint.sum() == pytest.approx(1.0)
    b, f, g = (fuel_network.nodes.index(n) for n in "BFG")
    state = {"B": 1, "F": 0, "G": 1}
    index = [0, 0, 0]
    index[b], index[f], index[g] = state["B"], state["F"], state["G"]
    assert fuel_network.joint_probability(state) == pytest.approx(joint[tuple(index)])
    assert joint[tuple(index)] == pytest.approx(0.9 * 0.1 * 0.2)


def test_explaining_away_matches_book(fuel_network):
    assert fuel_network.query("F")[0] == pytest.approx(0.1)
    assert fuel_network.query("F", {"G": 0})[0] == pytest.approx(0.257, abs=1e-3)
    assert fuel_network.query("F", {"G": 0, "B": 0})[0] == pytest.approx(
        0.111, abs=1e-3
    )


def test_query_orders_axes_like_targets(fuel_network):
    fb = fuel_network.query(["F", "B"], {"G": 0})
    bf = fuel_network.query(["B", "F"], {"G": 0})
    np.testing.assert_allclose(fb, bf.T)


def test_ancestral_sampling_frequencies(fuel_network):
    samples = fuel_network.sample(200_000, rng=0)
    columns = {n: fuel_network.nodes.index(n) for n in "BFG"}
    gauge_empty = samples[:, columns["G"]] == 0
    estimate = np.mean(samples[gauge_empty, columns["F"]] == 0)
    assert estimate == pytest.approx(0.257, abs=0.01)
    assert np.mean(samples[:, columns["B"]]) == pytest.approx(0.9, abs=0.005)


def test_rejects_invalid_tables():
    with pytest.raises(ValueError, match="distribution"):
        DiscreteBayesianNetwork({"a": []}, {"a": 2}, {"a": [0.4, 0.4]})
    with pytest.raises(ValueError, match="shape"):
        DiscreteBayesianNetwork(
            {"b": ["a"]}, {"a": 2, "b": 2}, {"a": [0.5, 0.5], "b": [0.5, 0.5]}
        )


def test_linear_gaussian_recursion_matches_matrix_form():
    network = LinearGaussianNetwork(
        {
            "x1": {"bias": 1.0, "variance": 0.5},
            "x2": {"bias": -1.0, "variance": 0.3, "parents": {"x1": 0.8}},
            "x3": {"bias": 0.5, "variance": 0.2, "parents": {"x1": -0.4, "x2": 1.2}},
        }
    )
    W = network.weight_matrix()
    A = np.linalg.inv(np.eye(3) - W)  # x = (I - W)^{-1} (b + noise)
    b = np.array([network.biases[n] for n in network.nodes])
    D = np.diag([network.variances[n] for n in network.nodes])
    np.testing.assert_allclose(network.mean(), A @ b)
    np.testing.assert_allclose(network.covariance(), A @ D @ A.T)

    samples = network.sample(200_000, rng=1)
    np.testing.assert_allclose(samples.mean(axis=0), network.mean(), atol=0.02)
    np.testing.assert_allclose(np.cov(samples.T), network.covariance(), atol=0.03)
