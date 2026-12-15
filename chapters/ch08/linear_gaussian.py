"""Linear-Gaussian network: the joint mean and covariance from local relations.

The mean and covariance are computed with the recursions of Section 8.1.4
(equations 8.15 and 8.16) and compared with ancestral samples.

Run from the repository root with ``python -m chapters.ch08.linear_gaussian``.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from prml.graphical_models import LinearGaussianNetwork
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure


def covariance_ellipse(mean, covariance, n_sigma, **kwargs):
    """Ellipse containing points within ``n_sigma`` Mahalanobis distance."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    width, height = 2 * n_sigma * np.sqrt(eigenvalues[::-1])
    return Ellipse(mean, width, height, angle=angle, fill=False, **kwargs)


def create_figure(network, samples, config):
    plot = config["plot"]
    mean, covariance = network.mean(), network.covariance()
    index = {node: i for i, node in enumerate(network.nodes)}

    figure, axes = plt.subplots(
        1, len(plot["pairs"]), figsize=plot["figure_size"], layout="constrained"
    )
    for axis, (u, v) in zip(axes, plot["pairs"]):
        i, j = index[u], index[v]
        axis.scatter(
            samples[:, i],
            samples[:, j],
            s=plot["marker_size"],
            alpha=plot["sample_alpha"],
            color="tab:blue",
            label="Ancestral samples",
        )
        sub_mean = mean[[i, j]]
        sub_cov = covariance[np.ix_([i, j], [i, j])]
        for k, n_sigma in enumerate(plot["sigma_levels"]):
            axis.add_patch(
                covariance_ellipse(
                    sub_mean,
                    sub_cov,
                    n_sigma,
                    color="red",
                    linewidth=1.8,
                    label="Analytic $1\\sigma$, $2\\sigma$" if k == 0 else None,
                )
            )
        axis.plot(*sub_mean, "rx", markersize=10, mew=2)
        empirical = np.corrcoef(samples[:, i], samples[:, j])[0, 1]
        analytic = sub_cov[0, 1] / np.sqrt(sub_cov[0, 0] * sub_cov[1, 1])
        axis.set(
            xlabel=f"${u[0]}_{u[1:]}$",
            ylabel=f"${v[0]}_{v[1:]}$",
            title=f"correlation: analytic {analytic:.3f}, sampled {empirical:.3f}",
        )
        axis.set_aspect("equal", adjustable="datalim")
    axes[0].legend(fontsize="small", loc="upper left")

    sample_mean = samples.mean(axis=0)
    figure.suptitle(
        "Linear-Gaussian network  $x_1 \\to x_2 \\to x_3$,  $x_1 \\to x_3$     "
        f"analytic mean {np.round(mean, 3)}, sample mean {np.round(sample_mean, 3)}"
    )
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/linear_gaussian.yaml")
    network = LinearGaussianNetwork(config["network"])
    samples = network.sample(
        config["sampling"]["n_samples"], rng=config["sampling"]["seed"]
    )

    figure = create_figure(network, samples, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
