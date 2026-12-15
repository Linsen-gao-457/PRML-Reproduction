"""Exact inference on a chain by passing forward and backward messages.

Message passing costs ``O(N K^2)`` while summing the joint directly costs
``O(K^N)`` (Section 8.4.1). The left panel shows every node's marginal, and
the right panel times both methods as the chain grows.

Run from the repository root with
``python -m chapters.ch08.chain_message_passing``.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from prml.graphical_models import ChainMRF
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure
from prml.utils.random import create_rng


def random_chain(n_nodes, n_states, coupling, rng):
    potentials = [
        np.exp(coupling * rng.standard_normal((n_states, n_states)))
        for _ in range(n_nodes - 1)
    ]
    return ChainMRF(potentials)


def brute_force_marginals(chain):
    joint = chain.joint_table()
    n = joint.ndim
    return [joint.sum(axis=tuple(j for j in range(n) if j != i)) for i in range(n)]


def best_time(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def create_figure(chain, timings, config):
    plot = config["plot"]
    marginals = np.array(chain.marginals())
    error = np.max(np.abs(marginals - np.array(brute_force_marginals(chain))))

    figure, (left, right) = plt.subplots(
        1, 2, figsize=plot["figure_size"], layout="constrained"
    )
    image = left.imshow(
        marginals.T, origin="lower", aspect="auto", cmap=plot["cmap"], vmin=0, vmax=1
    )
    figure.colorbar(image, ax=left, label="$p(x_n = k)$")
    left.set(
        xlabel="Node $n$",
        ylabel="State $k$",
        xticks=range(chain.n_nodes),
        xticklabels=range(1, chain.n_nodes + 1),
        yticks=range(chain.cardinalities[0]),
        title=f"Marginals from message passing\n"
        f"max |difference| from brute force: {error:.1e}",
    )

    sizes, message_times, brute_times = map(np.array, zip(*timings))
    right.plot(sizes, brute_times, "o-", label="Sum over the full joint, $O(K^N)$")
    right.plot(sizes, message_times, "s-", label="Message passing, $O(NK^2)$")
    right.set(
        yscale="log",
        xlabel="Chain length $N$",
        ylabel="Seconds (best of repeats)",
        title=f"Time for all marginals ($K = {config['timing']['n_states']}$)",
    )
    right.legend()
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/chain_message_passing.yaml")
    spec = config["chain"]
    rng = create_rng(seed=spec["seed"])
    chain = random_chain(spec["n_nodes"], spec["n_states"], spec["coupling"], rng)

    timing = config["timing"]
    timings = []
    for n_nodes in timing["n_nodes"]:
        potentials = random_chain(
            n_nodes, timing["n_states"], spec["coupling"], rng
        ).potentials
        message_time = best_time(
            lambda p=potentials: ChainMRF(p).marginals(), timing["repeats"]
        )
        brute_time = best_time(
            lambda p=potentials: brute_force_marginals(ChainMRF(p)), timing["repeats"]
        )
        timings.append((n_nodes, message_time, brute_time))

    figure = create_figure(chain, timings, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
