"""Factor graphs with the sum-product and max-sum algorithms.

Implements PRML Sections 8.4.3 (factor graphs), 8.4.4 (sum-product) and
8.4.5 (max-sum) for discrete variables on tree-structured graphs.
"""

from collections import deque

import numpy as np


class Factor:
    """Non-negative function of a set of discrete variables.

    Parameters
    ----------
    variables : sequence of hashable
        Distinct variables in the factor's scope, matching the table axes.
    table : array_like
        Non-negative values with one axis per variable.
    name : str, optional
        Label used when plotting.
    """

    def __init__(self, variables, table, name=None):
        self.variables = tuple(variables)
        self.table = np.asarray(table, dtype=float)
        self.name = name
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("A factor cannot list the same variable twice.")
        if self.table.ndim != len(self.variables):
            raise ValueError(
                f"Factor over {self.variables} needs a table with "
                f"{len(self.variables)} axes, got {self.table.ndim}."
            )
        if not np.isfinite(self.table).all() or (self.table < 0).any():
            raise ValueError("Factor tables must be finite and non-negative.")

    def __repr__(self):
        label = f"{self.name!r}, " if self.name else ""
        return f"Factor({label}{self.variables}, shape={self.table.shape})"


def _expand(table, axes, n_dims):
    """Broadcast ``table`` whose axes are positions ``axes`` of an n-D array."""
    order = np.argsort(axes)
    shape = [1] * n_dims
    for axis, size in zip(np.asarray(axes)[order], np.asarray(table.shape)[order]):
        shape[axis] = size
    return np.transpose(table, order).reshape(shape)


class FactorGraph:
    """Bipartite graph of discrete variables and factors.

    The joint distribution is ``p(x) = prod_s f_s(x_s) / Z``.

    Parameters
    ----------
    cardinalities : mapping
        Number of states of each variable. Order defines ``variables``.
    factors : sequence of Factor
        Factors whose scopes use the declared variables.
    """

    def __init__(self, cardinalities, factors):
        self.cardinalities = {v: int(k) for v, k in cardinalities.items()}
        if any(k < 1 for k in self.cardinalities.values()):
            raise ValueError("Every variable needs at least one state.")
        self.variables = tuple(self.cardinalities)
        self.factors = list(factors)
        for factor in self.factors:
            for variable, size in zip(factor.variables, factor.table.shape):
                if variable not in self.cardinalities:
                    raise ValueError(f"Unknown variable {variable!r} in {factor}.")
                if size != self.cardinalities[variable]:
                    raise ValueError(
                        f"Axis for {variable!r} in {factor} has size {size}, "
                        f"expected {self.cardinalities[variable]}."
                    )
        self._variable_factors = {v: [] for v in self.variables}
        for index, factor in enumerate(self.factors):
            for variable in factor.variables:
                self._variable_factors[variable].append(index)

    # ------------------------------------------------------------------
    # Construction (Section 8.4.3)
    # ------------------------------------------------------------------
    @classmethod
    def from_bayesian_network(cls, network):
        """One factor ``p(x_i | pa_i)`` per node of a discrete Bayesian network."""
        factors = [
            Factor(
                network.graph.parents(node) + (node,),
                network.cpts[node],
                name=f"p({node})"
                if not network.graph.parents(node)
                else f"p({node}|{','.join(map(str, network.graph.parents(node)))})",
            )
            for node in network.nodes
        ]
        return cls(network.cardinalities, factors)

    @classmethod
    def from_markov_random_field(cls, cardinalities, potentials):
        """One factor per clique potential ``psi_C(x_C)`` of an MRF.

        Parameters
        ----------
        cardinalities : mapping
            Number of states of each variable.
        potentials : mapping
            ``potentials[clique]`` is a table indexed by the variables of
            ``clique`` (a tuple) in order.
        """
        factors = [
            Factor(clique, table, name=f"psi({','.join(map(str, clique))})")
            for clique, table in potentials.items()
        ]
        return cls(cardinalities, factors)

    # ------------------------------------------------------------------
    # Brute force reference
    # ------------------------------------------------------------------
    def joint_table(self):
        """Unnormalized joint ``prod_s f_s`` with axes in ``variables`` order."""
        index = {v: i for i, v in enumerate(self.variables)}
        joint = np.ones([self.cardinalities[v] for v in self.variables])
        for factor in self.factors:
            axes = [index[v] for v in factor.variables]
            joint = joint * _expand(factor.table, axes, len(self.variables))
        return joint

    def _evidence_vectors(self, evidence):
        vectors = {v: np.ones(self.cardinalities[v]) for v in self.variables}
        for variable, value in (evidence or {}).items():
            if variable not in self.cardinalities:
                raise ValueError(f"Unknown evidence variable {variable!r}.")
            if not 0 <= value < self.cardinalities[variable]:
                raise ValueError(f"Evidence {variable!r}={value} is out of range.")
            vectors[variable] = np.zeros(self.cardinalities[variable])
            vectors[variable][value] = 1.0
        return vectors

    def brute_force_marginals(self, evidence=None):
        """Exact marginals ``p(x_i | evidence)`` by summing the full joint."""
        joint = self.joint_table()
        vectors = self._evidence_vectors(evidence)
        for i, v in enumerate(self.variables):
            joint = joint * _expand(vectors[v], [i], len(self.variables))
        total = joint.sum()
        if total <= 0:
            raise ValueError("The evidence has zero probability.")
        marginals = {}
        for i, v in enumerate(self.variables):
            others = tuple(j for j in range(len(self.variables)) if j != i)
            marginals[v] = joint.sum(axis=others) / total
        return marginals

    # ------------------------------------------------------------------
    # Tree structure
    # ------------------------------------------------------------------
    def _neighbors(self, node):
        kind, key = node
        if kind == "v":
            return [("f", f) for f in self._variable_factors[key]]
        return [("v", v) for v in self.factors[key].variables]

    def is_tree(self):
        """Return whether the factor graph has no loops (it may be a forest)."""
        n_nodes = len(self.variables) + len(self.factors)
        n_edges = sum(len(f.variables) for f in self.factors)
        return n_edges == n_nodes - len(self._components())

    def _components(self):
        """BFS orders ``[(node, parent), ...]`` for each connected component."""
        seen = set()
        components = []
        for variable in self.variables:
            root = ("v", variable)
            if root in seen:
                continue
            order = []
            queue = deque([(root, None)])
            seen.add(root)
            while queue:
                node, parent = queue.popleft()
                order.append((node, parent))
                for neighbor in self._neighbors(node):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append((neighbor, node))
            components.append(order)
        return components

    def _require_tree(self):
        if not self.is_tree():
            raise ValueError(
                "Exact message passing needs a tree-structured factor graph; "
                "this graph contains a loop."
            )

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def _factor_to_variable(self, index, target, incoming, log_space):
        """Message from factor ``index`` to variable ``target`` (8.66 / 8.93)."""
        factor = self.factors[index]
        n = len(factor.variables)
        with np.errstate(divide="ignore"):
            values = np.log(factor.table) if log_space else factor.table.copy()
        for axis, variable in enumerate(factor.variables):
            if variable == target:
                continue
            message = _expand(incoming[(("v", variable), ("f", index))], [axis], n)
            values = values + message if log_space else values * message
        target_axis = factor.variables.index(target)
        moved = np.moveaxis(values, target_axis, 0).reshape(
            self.cardinalities[target], -1
        )
        return moved, (moved.max(axis=1) if log_space else moved.sum(axis=1))

    def _variable_to_factor(self, variable, target, incoming, evidence, log_space):
        """Message from a variable to a factor (8.69 / 8.94)."""
        if log_space:
            with np.errstate(divide="ignore"):
                message = np.log(evidence[variable])
        else:
            message = evidence[variable].copy()
        for f in self._variable_factors[variable]:
            if ("f", f) == target:
                continue
            incoming_message = incoming[(("f", f), ("v", variable))]
            message = (
                message + incoming_message if log_space else message * incoming_message
            )
        return message

    @staticmethod
    def _normalize(message):
        total = message.sum()
        return message / total if total > 0 else message

    def sum_product(self, evidence=None):
        """Exact marginals by the sum-product algorithm (Section 8.4.4).

        Messages travel from the leaves to a root variable and back, so each
        marginal is available after two passes. Messages are rescaled to sum
        to one, which does not change the normalized marginals.

        Parameters
        ----------
        evidence : mapping, optional
            Observed values ``{variable: state}``.

        Returns
        -------
        dict
            ``marginals[variable]`` is ``p(variable | evidence)``.
        """
        self._require_tree()
        evidence_vectors = self._evidence_vectors(evidence)
        messages = {}

        def send(source, target):
            if source[0] == "v":
                message = self._variable_to_factor(
                    source[1], target, messages, evidence_vectors, log_space=False
                )
            else:
                _, message = self._factor_to_variable(
                    source[1], target[1], messages, log_space=False
                )
            messages[(source, target)] = self._normalize(message)

        for order in self._components():
            for node, parent in reversed(order):  # leaves -> root
                if parent is not None:
                    send(node, parent)
            for node, parent in order:  # root -> leaves
                for child in self._neighbors(node):
                    if child != parent:
                        send(node, child)

        marginals = {}
        for variable in self.variables:
            belief = evidence_vectors[variable].copy()
            for f in self._variable_factors[variable]:
                belief = belief * messages[(("f", f), ("v", variable))]
            total = belief.sum()
            if total <= 0:
                raise ValueError("The evidence has zero probability.")
            marginals[variable] = belief / total
        return marginals

    def max_sum(self, evidence=None):
        """Most probable joint state by the max-sum algorithm (Section 8.4.5).

        Messages in log space travel from the leaves to a root. The root takes
        its best state, then the stored maximizing choices are followed back
        towards the leaves, which guarantees a consistent joint assignment.

        Parameters
        ----------
        evidence : mapping, optional
            Observed values ``{variable: state}``.

        Returns
        -------
        assignment : dict
            ``{variable: state}`` maximizing ``prod_s f_s``.
        log_max : float
            ``log max_x prod_s f_s(x_s)`` (unnormalized).
        """
        self._require_tree()
        evidence_vectors = self._evidence_vectors(evidence)
        messages = {}
        back_pointers = {}
        assignment = {}
        log_max = 0.0

        for order in self._components():
            for node, parent in reversed(order):
                if parent is None:
                    continue
                if node[0] == "v":
                    messages[(node, parent)] = self._variable_to_factor(
                        node[1], parent, messages, evidence_vectors, log_space=True
                    )
                else:
                    index, target = node[1], parent[1]
                    values, message = self._factor_to_variable(
                        index, target, messages, log_space=True
                    )
                    others = [v for v in self.factors[index].variables if v != target]
                    shape = [self.cardinalities[v] for v in others]
                    best = values.argmax(axis=1)
                    back_pointers[index] = (
                        others,
                        np.array(np.unravel_index(best, shape)).T
                        if others
                        else np.zeros((len(best), 0), dtype=int),
                    )
                    messages[(node, parent)] = message

            root = order[0][0]
            with np.errstate(divide="ignore"):
                score = np.log(evidence_vectors[root[1]])
            for f in self._variable_factors[root[1]]:
                score = score + messages[(("f", f), root)]
            if not np.isfinite(score.max()):
                raise ValueError("Every joint state has zero probability.")
            assignment[root[1]] = int(score.argmax())
            log_max += float(score.max())

            for node, parent in order:  # back-tracking
                if node[0] == "f":
                    others, table = back_pointers[node[1]]
                    choice = table[assignment[parent[1]]]
                    for variable, state in zip(others, choice):
                        assignment[variable] = int(state)

        return {v: assignment[v] for v in self.variables}, log_max

    def brute_force_map(self, evidence=None):
        """Most probable joint state by enumerating every configuration."""
        joint = self.joint_table()
        vectors = self._evidence_vectors(evidence)
        for i, v in enumerate(self.variables):
            joint = joint * _expand(vectors[v], [i], len(self.variables))
        best = np.unravel_index(int(joint.argmax()), joint.shape)
        return dict(zip(self.variables, map(int, best))), float(np.log(joint.max()))
