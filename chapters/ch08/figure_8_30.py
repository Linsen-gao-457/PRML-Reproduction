"""Figure 8.30: binary image de-noising with an Ising Markov random field.

A binary image is corrupted by flipping a fixed fraction of its pixels,
then restored with the same Ising model by three methods:

- iterated conditional modes (ICM), a local energy minimizer (as in PRML);
- an exact graph cut, the global energy minimizer (as in PRML);
- loopy belief propagation, sum-product messages on the pixel grid, taking
  each pixel's more probable value under its approximate marginal.

Run from the repository root with ``python -m chapters.ch08.figure_8_30``.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from prml.graphical_models import IsingDenoiser
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure
from prml.utils.random import create_rng


def create_image(config):
    """Render the text image and return pixels in {-1, +1} (+1 = ink)."""
    width, height, dpi = config["width"], config["height"], config["dpi"]
    figure = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    axis.add_patch(
        FancyBboxPatch(
            (0.06, 0.07),
            0.88,
            0.86,
            boxstyle="round,pad=0,rounding_size=0.06",
            fill=False,
            linewidth=config["box_line_width"],
            edgecolor="black",
            mutation_aspect=width / height,
        )
    )
    for text, y in zip(config["lines"], config["line_heights"]):
        axis.text(
            0.5,
            y,
            text,
            ha="center",
            va="center",
            fontsize=config["font_size"],
            fontweight=config["text_weight"],
            fontstyle=config["text_style"],
        )
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba())[..., 0]
    plt.close(figure)
    return np.where(pixels < 128, 1, -1)


def add_noise(image, flip_fraction, rng):
    """Flip exactly ``round(flip_fraction * size)`` pixels chosen at random."""
    n_flips = int(round(flip_fraction * image.size))
    indices = rng.choice(image.size, size=n_flips, replace=False)
    noisy = image.copy()
    noisy.ravel()[indices] *= -1
    return noisy


def create_model(config):
    """Ising model from energies (h, beta, eta) or agreement probabilities."""
    if "neighbor_agreement" in config:
        return IsingDenoiser.from_probabilities(
            config["neighbor_agreement"], config["observation_agreement"]
        )
    return IsingDenoiser(config["h"], config["beta"], config["eta"])


def create_figure(panels, p_plus, config):
    plot = config["plot"]
    cmap = ListedColormap([plot["background_color"], plot["ink_color"]])
    figure, axes = plt.subplots(2, 3, figsize=plot["figure_size"], layout="constrained")
    for axis, (title, image) in zip(axes.ravel(), panels):
        axis.imshow(image, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        axis.set_title(title)

    marginal = axes[1, 2].imshow(
        p_plus, cmap=plot["marginal_cmap"], vmin=0, vmax=1, interpolation="nearest"
    )
    axes[1, 2].set_title("Loopy BP marginal $p(x_i = +1 \\mid \\mathbf{y})$")
    figure.colorbar(marginal, ax=axes[1, 2], shrink=0.8)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/figure_8_30.yaml")
    rng = create_rng(seed=config["noise"]["seed"])

    clean = create_image(config["image"])
    noisy = add_noise(clean, config["noise"]["flip_fraction"], rng)
    model = create_model(config["model"])
    icm, _ = model.icm(noisy, max_sweeps=config["icm"]["max_sweeps"])
    graph_cut = model.graph_cut(noisy)
    belief, p_plus, _ = model.loopy_belief_propagation(noisy, **config["loopy_bp"])

    def agreement(image):
        return np.mean(image == clean)

    panels = [
        ("Original binary image", clean),
        (f"Noisy: {1 - agreement(noisy):.1%} of pixels flipped", noisy),
        (f"ICM: {agreement(icm):.1%} of pixels agree", icm),
        (f"Graph cut: {agreement(graph_cut):.1%} of pixels agree", graph_cut),
        (f"Loopy BP: {agreement(belief):.1%} of pixels agree", belief),
    ]
    figure = create_figure(panels, p_plus, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
