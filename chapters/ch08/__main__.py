import argparse

from .chain_message_passing import run as run_6
from .d_separation import run as run_3
from .discrete_bayesian_network import run as run_1
from .figure_8_30 import run as run_4
from .linear_gaussian import run as run_2
from .max_sum import run as run_8
from .moralization import run as run_5
from .sum_product import run as run_7

EXPERIMENTS = {
    "1": ("Discrete Bayesian network and ancestral sampling", run_1),
    "2": ("Linear-Gaussian network", run_2),
    "3": ("D-separation", run_3),
    "4": ("Figure 8.30: image de-noising with ICM, graph cut and loopy BP", run_4),
    "5": ("Moralization", run_5),
    "6": ("Message passing on a chain", run_6),
    "7": ("Sum-product algorithm", run_7),
    "8": ("Max-sum algorithm", run_8),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run PRML Chapter 8 experiments.")
    parser.add_argument(
        "experiment",
        choices=[*EXPERIMENTS, "all"],
        help="experiment number, or 'all' to run every implemented experiment",
    )
    return parser.parse_args()


def main():
    selected = parse_args().experiment
    experiment_numbers = EXPERIMENTS if selected == "all" else [selected]

    for number in experiment_numbers:
        description, run = EXPERIMENTS[number]
        print(f"Running ch08 experiment {number}: {description}")
        run()


if __name__ == "__main__":
    main()
