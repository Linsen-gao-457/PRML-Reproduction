"""Binary image de-noising with an Ising Markov random field (PRML Section 8.3.3)."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


class IsingDenoiser:
    """Ising model ``E(x, y) = h sum x_i - beta sum x_i x_j - eta sum x_i y_i`` (8.42).

    Pixels take values in ``{-1, +1}``; ``x`` is the clean image, ``y`` the
    observed noisy image, and neighbors are the four adjacent pixels.

    Parameters
    ----------
    h : float, default=0.0
        Bias towards one pixel value.
    beta : float, default=1.0
        Non-negative coupling between neighboring clean pixels.
    eta : float, default=2.1
        Non-negative coupling between each clean pixel and its observation.
    """

    def __init__(self, h=0.0, beta=1.0, eta=2.1):
        if beta < 0 or eta < 0:
            raise ValueError("beta and eta must be non-negative.")
        self.h = float(h)
        self.beta = float(beta)
        self.eta = float(eta)

    @classmethod
    def from_probabilities(cls, neighbor_agreement=0.9, observation_agreement=0.9):
        """Build the model from agreement probabilities instead of energies.

        A pairwise table ``[[a, 1 - a], [1 - a, a]]`` equals ``exp(beta x_i x_j)``
        up to a constant when ``beta = log(a / (1 - a)) / 2``; the same holds
        for the observation table with ``eta``. This is the parameterization
        used by the factor-graph formulation of de-noising, with ``h = 0``.

        Parameters
        ----------
        neighbor_agreement : float, default=0.9
            Probability weight ``a`` that two neighboring clean pixels agree.
        observation_agreement : float, default=0.9
            Probability weight ``b`` that a clean pixel and its observation agree.
        """
        for name, p in (
            ("neighbor_agreement", neighbor_agreement),
            ("observation_agreement", observation_agreement),
        ):
            if not 0.5 <= p < 1:
                raise ValueError(f"{name} must be in [0.5, 1).")
        return cls(
            h=0.0,
            beta=0.5 * np.log(neighbor_agreement / (1 - neighbor_agreement)),
            eta=0.5 * np.log(observation_agreement / (1 - observation_agreement)),
        )

    @staticmethod
    def _check(image, name):
        image = np.asarray(image)
        if image.ndim != 2 or not np.isin(image, (-1, 1)).all():
            raise ValueError(f"{name} must be a 2-D array of -1 and +1 values.")
        return image.astype(int)

    @staticmethod
    def _neighbor_sum(x):
        total = np.zeros_like(x)
        total[1:, :] += x[:-1, :]
        total[:-1, :] += x[1:, :]
        total[:, 1:] += x[:, :-1]
        total[:, :-1] += x[:, 1:]
        return total

    def energy(self, x, y):
        """Energy ``E(x, y)`` of equation 8.42."""
        x, y = self._check(x, "x"), self._check(y, "y")
        pairs = (x[1:, :] * x[:-1, :]).sum() + (x[:, 1:] * x[:, :-1]).sum()
        return float(self.h * x.sum() - self.beta * pairs - self.eta * (x * y).sum())

    def icm(self, y, x_init=None, max_sweeps=20):
        """Iterated conditional modes: coordinate-wise energy minimization.

        Each pixel is set to the value with lower energy while its neighbors
        are held fixed. Pixels are updated in a checkerboard order: pixels of
        one color share no edges, so a whole color can be updated at once and
        every update is still an exact coordinate-wise minimization. The
        energy never increases, so the method stops at a local minimum.

        Parameters
        ----------
        y : ndarray of shape (H, W)
            Observed image with values -1 and +1.
        x_init : ndarray of shape (H, W), optional
            Starting image. Defaults to ``y``, as in PRML.
        max_sweeps : int, default=20
            Maximum number of passes over all pixels.

        Returns
        -------
        x : ndarray of shape (H, W)
            Restored image.
        energies : list of float
            Energy before the first sweep and after every sweep.
        """
        y = self._check(y, "y")
        x = y.copy() if x_init is None else self._check(x_init, "x_init").copy()
        rows, cols = np.indices(y.shape)
        colors = [(rows + cols) % 2 == c for c in (0, 1)]
        energies = [self.energy(x, y)]
        for _ in range(max_sweeps):
            changed = False
            for mask in colors:
                # Local energy of x_i is -x_i * field_i; choose the sign of field_i.
                field = self.beta * self._neighbor_sum(x) + self.eta * y - self.h
                best = np.where(field > 0, 1, np.where(field < 0, -1, x))
                update = mask & (best != x)
                if update.any():
                    x[update] = best[update]
                    changed = True
            energies.append(self.energy(x, y))
            if not changed:
                break
        return x, energies

    def loopy_belief_propagation(self, y, max_iterations=100, damping=0.5, tol=1e-6):
        """Approximate marginals by sum-product messages on the pixel grid.

        The grid has loops, so the sum-product algorithm of Section 8.4.4 is
        no longer exact; running it anyway is loopy belief propagation
        (Section 8.4.7). For binary pixels every message ``m(x) ∝ exp(mu x)``
        is described by one number ``mu``. The message from pixel ``j`` to
        neighbor ``i`` is::

            mu_{j->i} = artanh(tanh(beta) * tanh(theta_j + sum_{k != i} mu_{k->j}))

        with local field ``theta_j = eta y_j - h``. All messages are updated
        in parallel, mixed with their previous values by ``damping`` to
        prevent oscillation, until they stop changing. Each restored pixel
        takes its more probable value under the approximate marginal.

        Parameters
        ----------
        y : ndarray of shape (H, W)
            Observed image with values -1 and +1.
        max_iterations : int, default=100
            Maximum number of parallel message updates.
        damping : float, default=0.5
            Weight in ``[0, 1)`` kept from the previous messages.
        tol : float, default=1e-6
            Stop when no message changes by more than this.

        Returns
        -------
        x : ndarray of shape (H, W)
            Restored image (marginal maximizers).
        p_plus : ndarray of shape (H, W)
            Approximate marginal ``p(x_i = +1 | y)``.
        n_iterations : int
            Number of updates performed.
        """
        y = self._check(y, "y")
        if not 0 <= damping < 1:
            raise ValueError("damping must be in [0, 1).")
        theta = self.eta * y - self.h
        coupling = np.tanh(self.beta)
        # Incoming messages at each pixel from the neighbor above/below/left/right.
        above, below, left, right = (np.zeros(y.shape) for _ in range(4))

        def send(cavity):
            return np.arctanh(coupling * np.tanh(cavity))

        n_iterations = 0
        while n_iterations < max_iterations:
            n_iterations += 1
            total = theta + above + below + left + right
            new_above, new_below = np.zeros(y.shape), np.zeros(y.shape)
            new_left, new_right = np.zeros(y.shape), np.zeros(y.shape)
            # Each sender leaves out the message it received from the receiver.
            new_above[1:, :] = send(total[:-1, :] - below[:-1, :])
            new_below[:-1, :] = send(total[1:, :] - above[1:, :])
            new_left[:, 1:] = send(total[:, :-1] - right[:, :-1])
            new_right[:, :-1] = send(total[:, 1:] - left[:, 1:])

            change = 0.0
            updated = []
            for old, new in (
                (above, new_above),
                (below, new_below),
                (left, new_left),
                (right, new_right),
            ):
                new = damping * old + (1 - damping) * new
                change = max(change, float(np.max(np.abs(new - old))))
                updated.append(new)
            above, below, left, right = updated
            if change < tol:
                break

        field = theta + above + below + left + right
        p_plus = 1.0 / (1.0 + np.exp(-2.0 * field))
        x = np.where(field > 0, 1, np.where(field < 0, -1, y))
        return x, p_plus, n_iterations

    def graph_cut(self, y, scale=1000):
        """Exact minimum-energy image via a minimum s-t cut.

        For ``beta >= 0`` the energy is submodular, so a minimum cut in the
        graph below gives the global minimum (Greig, Porteous and Seheult,
        1989). Pixels on the source side of the cut take the value +1.

        - source -> pixel: cost of ``x_i = -1``
        - pixel -> sink: cost of ``x_i = +1``
        - pixel <-> neighbor: ``2 beta``, paid when the two values differ

        Parameters
        ----------
        y : ndarray of shape (H, W)
            Observed image with values -1 and +1.
        scale : int, default=1000
            Edge capacities are multiplied by ``scale`` and rounded to
            integers, as required by :func:`scipy.sparse.csgraph.maximum_flow`.

        Returns
        -------
        ndarray of shape (H, W)
            Restored image.
        """
        y = self._check(y, "y")
        height, width = y.shape
        n = height * width
        source, sink = n, n + 1
        pixel = np.arange(n).reshape(height, width)

        cost_plus = (self.h - self.eta * y).ravel()
        cost_minus = -cost_plus
        offset = np.minimum(cost_plus, cost_minus)

        def to_int(value):
            return np.rint(np.asarray(value) * scale).astype(np.int64)

        tails = [np.full(n, source), pixel.ravel()]
        heads = [pixel.ravel(), np.full(n, sink)]
        capacities = [to_int(cost_minus - offset), to_int(cost_plus - offset)]
        for a, b in (
            (pixel[:, :-1], pixel[:, 1:]),
            (pixel[:-1, :], pixel[1:, :]),
        ):
            a, b = a.ravel(), b.ravel()
            pair = np.full(a.size, to_int(2 * self.beta))
            tails += [a, b]
            heads += [b, a]
            capacities += [pair, pair]

        tails = np.concatenate(tails)
        heads = np.concatenate(heads)
        capacities = np.concatenate(capacities)
        keep = capacities > 0
        graph = csr_matrix(
            (capacities[keep].astype(np.int32), (tails[keep], heads[keep])),
            shape=(n + 2, n + 2),
        )
        flow = maximum_flow(graph, source, sink, method="dinic").flow

        residual = (graph - flow).tocsr()
        residual.data[residual.data < 0] = 0
        residual.eliminate_zeros()
        source_side = breadth_first_order(
            residual, source, directed=True, return_predecessors=False
        )
        x = -np.ones(n + 2, dtype=int)
        x[source_side] = 1
        return x[:n].reshape(height, width)
