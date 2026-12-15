"""Linear-Gaussian directed models (PRML Section 8.1.4)."""

import numpy as np

from .graph import DirectedAcyclicGraph


class LinearGaussianNetwork:
    """Directed graph where each node is a linear-Gaussian function of its parents.

    ``p(x_i | pa_i) = N(x_i | sum_j w_ij x_j + b_i, v_i)`` (equation 8.11),
    so the joint distribution is a multivariate Gaussian.

    Parameters
    ----------
    nodes : mapping
        ``nodes[name]`` is a mapping with keys ``"bias"`` (float),
        ``"variance"`` (positive float) and optional ``"parents"``, a mapping
        ``{parent: weight}``.

    Attributes
    ----------
    graph : DirectedAcyclicGraph
    nodes : tuple
        Nodes in topological order; the axis order of :meth:`mean`,
        :meth:`covariance` and :meth:`sample`.
    """

    def __init__(self, nodes):
        weights = {
            name: dict(spec.get("parents") or {}) for name, spec in nodes.items()
        }
        self.graph = DirectedAcyclicGraph(
            {name: list(w) for name, w in weights.items()}
        )
        self.nodes = self.graph.nodes
        undefined = set(self.nodes) - set(nodes)
        if undefined:
            raise ValueError(
                f"Parents without a definition: {sorted(map(str, undefined))}."
            )
        self.weights = {
            name: {p: float(w) for p, w in weights[name].items()} for name in self.nodes
        }
        self.biases = {name: float(nodes[name]["bias"]) for name in self.nodes}
        self.variances = {name: float(nodes[name]["variance"]) for name in self.nodes}
        if any(v <= 0 for v in self.variances.values()):
            raise ValueError("Variances must be positive.")

    def mean(self):
        """Joint mean from ``E[x_i] = sum_j w_ij E[x_j] + b_i`` (equation 8.15)."""
        mean = {}
        for node in self.nodes:
            mean[node] = self.biases[node] + sum(
                w * mean[p] for p, w in self.weights[node].items()
            )
        return np.array([mean[node] for node in self.nodes])

    def covariance(self):
        """Joint covariance from the recursion in equation 8.16.

        ``cov[x_i, x_j] = sum_k w_jk cov[x_i, x_k] + I_ij v_j``, evaluated in
        topological order so every term on the right is already known.
        """
        index = {node: i for i, node in enumerate(self.nodes)}
        n = len(self.nodes)
        cov = np.zeros((n, n))
        for j, node_j in enumerate(self.nodes):
            for i in range(j + 1):
                value = sum(
                    w * cov[i, index[k]] for k, w in self.weights[node_j].items()
                )
                if i == j:
                    value += self.variances[node_j]
                cov[i, j] = cov[j, i] = value
        return cov

    def weight_matrix(self):
        """Matrix ``W`` with ``W[i, j] = w_ij`` in ``nodes`` order."""
        index = {node: i for i, node in enumerate(self.nodes)}
        W = np.zeros((len(self.nodes), len(self.nodes)))
        for node, parents in self.weights.items():
            for parent, w in parents.items():
                W[index[node], index[parent]] = w
        return W

    def sample(self, n_samples, rng=None):
        """Ancestral samples ``x_i = sum_j w_ij x_j + b_i + sqrt(v_i) eps_i`` (8.14).

        Returns
        -------
        ndarray of shape (n_samples, n_nodes)
        """
        rng = np.random.default_rng(rng)
        index = {node: i for i, node in enumerate(self.nodes)}
        samples = np.zeros((n_samples, len(self.nodes)))
        for node in self.nodes:
            value = self.biases[node] + np.sqrt(
                self.variances[node]
            ) * rng.standard_normal(n_samples)
            for parent, w in self.weights[node].items():
                value += w * samples[:, index[parent]]
            samples[:, index[node]] = value
        return samples
