"""Directed and undirected graph structures used by graphical models.

Implements the graph-only parts of PRML Chapter 8: topological ordering,
d-separation (Section 8.2.2), and moralization (Section 8.3.4).
"""

from collections import deque


class UndirectedGraph:
    """Simple undirected graph with hashable node labels.

    Parameters
    ----------
    nodes : iterable of hashable
        Node labels. Order is preserved.
    edges : iterable of pair
        Undirected edges ``(u, v)``. Self-loops are rejected.
    """

    def __init__(self, nodes, edges=()):
        self.nodes = tuple(dict.fromkeys(nodes))
        self._neighbors = {node: set() for node in self.nodes}
        for u, v in edges:
            self.add_edge(u, v)

    def add_edge(self, u, v):
        """Add the undirected edge ``u - v``."""
        if u not in self._neighbors or v not in self._neighbors:
            raise ValueError(f"Edge ({u!r}, {v!r}) uses an unknown node.")
        if u == v:
            raise ValueError("Self-loops are not allowed.")
        self._neighbors[u].add(v)
        self._neighbors[v].add(u)

    def neighbors(self, node):
        """Return the neighbors of ``node`` in node order."""
        return tuple(n for n in self.nodes if n in self._neighbors[node])

    def has_edge(self, u, v):
        """Return whether ``u`` and ``v`` are adjacent."""
        return v in self._neighbors[u]

    @property
    def edges(self):
        """Edges as ``(u, v)`` pairs with ``u`` before ``v`` in node order."""
        index = {node: i for i, node in enumerate(self.nodes)}
        return tuple(
            (u, v)
            for u in self.nodes
            for v in self.neighbors(u)
            if index[u] < index[v]
        )


class DirectedAcyclicGraph:
    """Directed acyclic graph described by each node's parents.

    Parameters
    ----------
    parents : mapping
        ``parents[node]`` is an iterable of that node's parents. Parents that
        are not keys are added as root nodes.

    Attributes
    ----------
    nodes : tuple
        All nodes in a topological order (parents before children).
    """

    def __init__(self, parents):
        declared = {node: tuple(dict.fromkeys(pa)) for node, pa in parents.items()}
        for node, pa in list(declared.items()):
            if node in pa:
                raise ValueError(f"Node {node!r} cannot be its own parent.")
            for parent in pa:
                declared.setdefault(parent, ())
        self._parents = declared
        self._children = {node: [] for node in declared}
        for node, pa in declared.items():
            for parent in pa:
                self._children[parent].append(node)
        self.nodes = self._topological_order()

    def _topological_order(self):
        in_degree = {node: len(pa) for node, pa in self._parents.items()}
        queue = deque(node for node, degree in in_degree.items() if degree == 0)
        order = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for child in self._children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(order) != len(self._parents):
            raise ValueError("The graph contains a directed cycle.")
        return tuple(order)

    def parents(self, node):
        """Return the parents of ``node``."""
        return self._parents[node]

    def children(self, node):
        """Return the children of ``node``."""
        return tuple(self._children[node])

    @property
    def edges(self):
        """Directed edges as ``(parent, child)`` pairs."""
        return tuple((p, node) for node in self.nodes for p in self._parents[node])

    def ancestors(self, nodes):
        """Return ``nodes`` together with all of their ancestors."""
        result = set()
        stack = list(self._as_set(nodes))
        while stack:
            node = stack.pop()
            if node not in result:
                result.add(node)
                stack.extend(self._parents[node])
        return result

    def _as_set(self, nodes):
        if isinstance(nodes, (str, bytes)) or not hasattr(nodes, "__iter__"):
            nodes = [nodes]
        nodes = set(nodes)
        unknown = nodes - set(self._parents)
        if unknown:
            raise ValueError(f"Unknown nodes: {sorted(map(repr, unknown))}")
        return nodes

    def reachable(self, source, given=()):
        """Nodes d-connected to ``source`` given the observed set ``given``.

        Uses the "Bayes-ball" reachability search: a path is blocked at a
        tail-to-tail or head-to-tail node that is observed, and at a
        head-to-head node unless it or one of its descendants is observed.

        Parameters
        ----------
        source : node or iterable of nodes
            Starting nodes.
        given : node or iterable of nodes, default=()
            Observed nodes.

        Returns
        -------
        set
            Unobserved nodes reachable along an active trail, including any
            unobserved source nodes.
        """
        sources = self._as_set(source)
        observed = self._as_set(given)
        # A head-to-head node unblocks a path when it or a descendant is
        # observed, i.e. when it is an ancestor of the observed set.
        observed_ancestors = self.ancestors(observed)

        # "up" means the trail arrives from a child, "down" from a parent.
        queue = deque((node, "up") for node in sources)
        visited = set()
        reachable = set()
        while queue:
            node, direction = queue.popleft()
            if (node, direction) in visited:
                continue
            visited.add((node, direction))
            if node not in observed:
                reachable.add(node)
            if direction == "up" and node not in observed:
                queue.extend((p, "up") for p in self._parents[node])
                queue.extend((c, "down") for c in self._children[node])
            elif direction == "down":
                if node not in observed:
                    queue.extend((c, "down") for c in self._children[node])
                if node in observed_ancestors:
                    queue.extend((p, "up") for p in self._parents[node])
        return reachable

    def is_d_separated(self, a, b, given=()):
        """Return whether node sets ``a`` and ``b`` are d-separated by ``given``.

        Parameters
        ----------
        a, b, given : node or iterable of nodes
            Pairwise disjoint node sets. ``a`` and ``b`` must be non-empty.

        Returns
        -------
        bool
            ``True`` when every path from ``a`` to ``b`` is blocked, so the
            graph implies ``a`` is conditionally independent of ``b`` given
            ``given``.
        """
        a, b, c = self._as_set(a), self._as_set(b), self._as_set(given)
        if not a or not b:
            raise ValueError("a and b must be non-empty.")
        if a & b or a & c or b & c:
            raise ValueError("a, b, and given must be disjoint.")
        return not (self.reachable(a, c) & b)

    def moralize(self):
        """Return the moral graph (Section 8.3.4).

        Every pair of parents that share a child is "married" with an
        undirected edge, and all remaining arrows lose their direction.

        Returns
        -------
        UndirectedGraph
            Moral graph over the same nodes.
        """
        moral = UndirectedGraph(self.nodes, [(p, c) for p, c in self.edges])
        for node in self.nodes:
            pa = self._parents[node]
            for i, u in enumerate(pa):
                for v in pa[i + 1 :]:
                    moral.add_edge(u, v)
        return moral

    def married_pairs(self):
        """Edges added by moralization that are not edges of the DAG."""
        moral = self.moralize()
        directed = {frozenset(edge) for edge in self.edges}
        return tuple(e for e in moral.edges if frozenset(e) not in directed)
