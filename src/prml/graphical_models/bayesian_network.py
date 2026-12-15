"""Discrete Bayesian networks (PRML Sections 8.1.2 and 8.1.3)."""

import numpy as np

from .factor_graph import FactorGraph, _expand
from .graph import DirectedAcyclicGraph


class DiscreteBayesianNetwork:
    """Directed graphical model with a conditional probability table per node.

    The joint distribution factorizes as ``p(x) = prod_k p(x_k | pa_k)``
    (equation 8.5).

    Parameters
    ----------
    parents : mapping
        ``parents[node]`` lists that node's parents.
    cardinalities : mapping
        Number of states of every node.
    cpts : mapping
        ``cpts[node]`` has shape ``(K_parent_1, ..., K_parent_m, K_node)``
        with parents in the order given by ``parents[node]``. Each slice
        along the last axis is a distribution and must sum to one.

    Attributes
    ----------
    graph : DirectedAcyclicGraph
    nodes : tuple
        Nodes in topological order; this is the column order of samples and
        the axis order of :meth:`joint_table`.
    """

    def __init__(self, parents, cardinalities, cpts):
        self.graph = DirectedAcyclicGraph(parents)
        self.nodes = self.graph.nodes
        missing = set(self.nodes) - set(cardinalities)
        if missing:
            raise ValueError(f"Missing cardinalities for {sorted(map(str, missing))}.")
        self.cardinalities = {node: int(cardinalities[node]) for node in self.nodes}
        self.cpts = {}
        for node in self.nodes:
            if node not in cpts:
                raise ValueError(f"Missing conditional probability table for {node!r}.")
            table = np.asarray(cpts[node], dtype=float)
            expected = tuple(
                self.cardinalities[p] for p in self.graph.parents(node)
            ) + (self.cardinalities[node],)
            if table.shape != expected:
                raise ValueError(
                    f"Table for {node!r} has shape {table.shape}, expected {expected}."
                )
            if (table < 0).any() or not np.allclose(table.sum(axis=-1), 1.0):
                raise ValueError(
                    f"Each row of the table for {node!r} must be a distribution."
                )
            self.cpts[node] = table
        self._index = {node: i for i, node in enumerate(self.nodes)}

    def _row(self, node, states):
        """Distribution of ``node`` given its parents' states."""
        parent_states = tuple(states[self._index[p]] for p in self.graph.parents(node))
        return self.cpts[node][parent_states]

    def sample(self, n_samples, rng=None):
        """Draw samples by ancestral sampling (Section 8.1.2).

        Nodes are visited in topological order, so every parent has a value
        before its children are drawn from ``p(x_k | pa_k)``.

        Parameters
        ----------
        n_samples : int
            Number of joint samples.
        rng : numpy.random.Generator or int, optional
            Random generator or seed.

        Returns
        -------
        ndarray of shape (n_samples, n_nodes)
            Integer states with columns in ``nodes`` order.
        """
        rng = np.random.default_rng(rng)
        samples = np.zeros((n_samples, len(self.nodes)), dtype=int)
        for node in self.nodes:
            column = self._index[node]
            parent_columns = [self._index[p] for p in self.graph.parents(node)]
            rows = self.cpts[node][tuple(samples[:, parent_columns].T)]
            # Inverse-CDF sampling for every sample at once.
            cumulative = np.cumsum(rows, axis=-1)
            u = rng.random((n_samples, 1))
            samples[:, column] = np.minimum(
                (u > cumulative).sum(axis=-1), self.cardinalities[node] - 1
            )
        return samples

    def joint_probability(self, assignment):
        """Return ``p(x)`` for a complete assignment ``{node: state}``."""
        states = [assignment[node] for node in self.nodes]
        return float(
            np.prod(
                [
                    self._row(node, states)[states[self._index[node]]]
                    for node in self.nodes
                ]
            )
        )

    def joint_table(self):
        """Full joint distribution with one axis per node in ``nodes`` order."""
        n = len(self.nodes)
        joint = np.ones([self.cardinalities[node] for node in self.nodes])
        for node in self.nodes:
            axes = [self._index[p] for p in self.graph.parents(node)] + [
                self._index[node]
            ]
            joint = joint * _expand(self.cpts[node], axes, n)
        return joint

    def query(self, targets, evidence=None):
        """Posterior ``p(targets | evidence)`` by brute-force enumeration.

        Parameters
        ----------
        targets : node or sequence of nodes
            Query variables; the result has one axis per target in this order.
        evidence : mapping, optional
            Observed values ``{node: state}``.

        Returns
        -------
        ndarray
            Normalized posterior table.
        """
        if isinstance(targets, (str, bytes)) or not hasattr(targets, "__iter__"):
            targets = [targets]
        targets = list(targets)
        evidence = dict(evidence or {})
        if set(targets) & set(evidence):
            raise ValueError("A node cannot be both a target and evidence.")
        joint = self.joint_table()
        index = [slice(None)] * len(self.nodes)
        for node, state in evidence.items():
            index[self._index[node]] = state
        reduced = joint[tuple(index)]
        remaining = [node for node in self.nodes if node not in evidence]
        others = tuple(i for i, node in enumerate(remaining) if node not in targets)
        table = reduced.sum(axis=others)
        kept = [node for node in remaining if node in targets]
        table = np.transpose(table, [kept.index(t) for t in targets])
        total = table.sum()
        if total <= 0:
            raise ValueError("The evidence has zero probability.")
        return table / total

    def to_factor_graph(self):
        """Factor graph with one factor per conditional distribution."""
        return FactorGraph.from_bayesian_network(self)
