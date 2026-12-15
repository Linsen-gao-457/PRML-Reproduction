"""Exact inference on a chain of discrete nodes (PRML Section 8.4.1)."""

import numpy as np


class ChainMRF:
    """Undirected chain ``p(x) = psi_12(x1,x2) ... psi_{N-1,N}(x_{N-1},x_N) / Z``.

    Parameters
    ----------
    potentials : sequence of array_like
        ``potentials[n]`` has shape ``(K_n, K_{n+1})`` and holds the
        non-negative potential between nodes ``n`` and ``n + 1``.
    unary : sequence of array_like, optional
        Optional non-negative node potentials, one vector per node. They are
        absorbed into the neighboring pairwise potentials.
    """

    def __init__(self, potentials, unary=None):
        self.potentials = [np.asarray(p, dtype=float) for p in potentials]
        if not self.potentials:
            raise ValueError("A chain needs at least two nodes (one potential).")
        for n, p in enumerate(self.potentials):
            if p.ndim != 2 or (p < 0).any() or not np.isfinite(p).all():
                raise ValueError(
                    f"Potential {n} must be a finite, non-negative matrix."
                )
            if n and p.shape[0] != self.potentials[n - 1].shape[1]:
                raise ValueError(f"Potentials {n - 1} and {n} disagree on a node size.")
        self.cardinalities = [self.potentials[0].shape[0]] + [
            p.shape[1] for p in self.potentials
        ]
        self.n_nodes = len(self.cardinalities)
        if unary is None:
            self.unary = [np.ones(k) for k in self.cardinalities]
        else:
            self.unary = [np.asarray(u, dtype=float) for u in unary]
            if [len(u) for u in self.unary] != self.cardinalities:
                raise ValueError("Unary potentials must match the node sizes.")
        self._run()

    def _run(self):
        """Compute normalized forward and backward messages and log Z."""
        N = self.n_nodes
        alpha = [None] * N
        beta = [None] * N
        log_scale = 0.0

        # Forward: mu_alpha(x_n) = sum_{x_{n-1}} psi(x_{n-1}, x_n) mu_alpha(x_{n-1})
        message = self.unary[0].copy()
        for n in range(N):
            if n:
                message = (alpha[n - 1] @ self.potentials[n - 1]) * self.unary[n]
            total = message.sum()
            if total <= 0:
                raise ValueError("The chain assigns zero probability to every state.")
            alpha[n] = message / total
            log_scale += np.log(total)

        # Backward: mu_beta(x_n) = sum_{x_{n+1}} psi(x_n, x_{n+1}) mu_beta(x_{n+1})
        beta[N - 1] = np.ones(self.cardinalities[-1]) / self.cardinalities[-1]
        for n in range(N - 2, -1, -1):
            message = self.potentials[n] @ (beta[n + 1] * self.unary[n + 1])
            beta[n] = message / message.sum()

        self.forward_messages = alpha
        self.backward_messages = beta
        self.log_partition = log_scale

    def marginals(self):
        """List of node marginals ``p(x_n) = mu_alpha(x_n) mu_beta(x_n) / Z`` (8.54)."""
        result = []
        for a, b in zip(self.forward_messages, self.backward_messages):
            m = a * b
            result.append(m / m.sum())
        return result

    def pairwise_marginals(self):
        """List of joint marginals ``p(x_n, x_{n+1})`` for neighboring nodes (8.58)."""
        result = []
        for n, psi in enumerate(self.potentials):
            m = (
                self.forward_messages[n][:, None]
                * psi
                * (self.unary[n + 1] * self.backward_messages[n + 1])[None, :]
            )
            result.append(m / m.sum())
        return result

    def joint_table(self):
        """Normalized joint distribution by brute force (``K^N`` entries)."""
        joint = self.unary[0]
        for psi, u in zip(self.potentials, self.unary[1:]):
            joint = (
                joint[..., None] * psi.reshape((1,) * (joint.ndim - 1) + psi.shape) * u
            )
        return joint / joint.sum()
