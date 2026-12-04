# Chapter 8: Graphical Models

Reproductions and demonstrations of the graphical models from Chapter 8 of
Christopher M. Bishop's _Pattern Recognition and Machine Learning_ (PRML).

## Running the experiments

Install the project from the repository root, then invoke the Chapter 8 module
with an experiment number. For example:

```bash
python -m chapters.ch08 4
```

Run every implemented Chapter 8 experiment with:

```bash
python -m chapters.ch08 all
```

Each experiment reads its parameters from `configs/ch08/` and writes its plot
to `outputs/figures/ch08/` by default.

## Implemented figures

| Experiment | Figure or demonstration     | Section | Concept                                                                                       | Configuration                                |
| ---------: | :-------------------------- | :-----: | --------------------------------------------------------------------------------------------- | -------------------------------------------- |
|        `1` | Discrete Bayesian network   | 8.1.2–3 | Fuel-gauge network: exact inference by enumeration, ancestral sampling, and explaining away   | `configs/ch08/discrete_bayesian_network.yaml` |
|        `2` | Linear-Gaussian network     |  8.1.4  | Joint mean and covariance from the recursions (8.15) and (8.16), checked against samples      | `configs/ch08/linear_gaussian.yaml`          |
|        `3` | D-separation                |  8.2.2  | Bayes-ball reachability on the Section 8.2.2 example graph                                    | `configs/ch08/d_separation.yaml`             |
|        `4` | Figure 8.30                 |  8.3.3  | Ising-model image de-noising with ICM, an exact graph cut, and loopy belief propagation       | `configs/ch08/figure_8_30.yaml`              |
|        `5` | Moralization                |  8.3.4  | Marry co-parents and drop arrow directions                                                    | `configs/ch08/moralization.yaml`             |
|        `6` | Message passing on a chain  |  8.4.1  | Forward/backward messages give every marginal in `O(NK^2)` instead of `O(K^N)`                | `configs/ch08/chain_message_passing.yaml`    |
|        `7` | Sum-product algorithm       | 8.4.3–4 | Exact marginals on the tree factor graph of Figure 8.51, with and without evidence            | `configs/ch08/sum_product.yaml`              |
|        `8` | Max-sum algorithm           |  8.4.5  | Most probable joint state by back-tracking; differs from the maxima of the marginals          | `configs/ch08/max_sum.yaml`                  |

Outputs are written to `outputs/figures/ch08/<script name>.png`.

## Notes on Figure 8.30

The book's handwritten image is not distributed, so the script renders a
binary "Bayes' Theorem" image with Matplotlib. Exactly 10% of the pixels,
chosen without replacement, are flipped to make the noisy image.

All three restoration methods use the same Ising energy (8.42),

```text
E(x, y) = h * sum_i x_i - beta * sum_{i~j} x_i x_j - eta * sum_i x_i y_i,
```

with pixels in `{-1, +1}` and four neighbors per pixel. With the book's
parameters (`h = 0`, `beta = 1.0`, `eta = 2.1`):

| Method                   | What it computes                                       | Pixels agreeing with the original | PRML caption |
| ------------------------ | ------------------------------------------------------ | --------------------------------: | -----------: |
| ICM                      | A local minimum of the energy                          |                             96.0% |          96% |
| Graph cut                | The global minimum of the energy (the MAP image)       |                             99.0% |          99% |
| Loopy belief propagation | The more probable value under each approximate marginal |                             99.1% |            — |

- **ICM** updates pixels in a checkerboard order rather than a raster scan.
  Pixels of one color share no edges, so a whole color is updated at once
  while every update is still an exact coordinate-wise minimization.
- **Graph cut** is exact because the energy is submodular for `beta >= 0`.
  Edge capacities are scaled to integers for
  `scipy.sparse.csgraph.maximum_flow`.
- **Loopy belief propagation** follows the factor-graph treatment of this
  example in [ctgk/PRML](https://github.com/ctgk/PRML/blob/main/notebooks/ch08_Graphical_Models.ipynb):
  each clean pixel is a hidden variable joined to its observed pixel and to
  its four neighbors, and sum-product messages are passed even though the
  grid has loops (Section 8.4.7), so the marginals are approximate. For binary
  pixels each message is a single number, so all messages are updated in
  parallel with NumPy and damped by 0.5 until they converge (82 updates
  here). The last panel shows the approximate marginal `p(x_i = +1 | y)`;
  pixels near 0.5 are the ones the model is unsure about.

The ctgk notebook writes the model with probability tables instead of
energies: neighbors agree with weight `a` and a pixel agrees with its
observation with weight `b`. These tables are the same Ising model with
`h = 0`, `beta = log(a / (1 - a)) / 2` and `eta = log(b / (1 - b)) / 2`. To use
that form, replace the `model` block in `configs/ch08/figure_8_30.yaml` with

```yaml
model: {neighbor_agreement: 0.9, observation_agreement: 0.9}
```

which gives `beta = eta = 1.10`. The observation then counts for less than
with the book's `eta = 2.1`, and all three methods restore more pixels (ICM
99.4%, graph cut and loopy BP 99.6%). The notebook also uses a 28 x 28
MNIST digit and random one-at-a-time message updates; this script keeps the
larger rendered image and parallel updates, which need no extra dependency
or download.

## Shared implementation

The experiment scripts reuse the components under
`src/prml/graphical_models/`:

- `DirectedAcyclicGraph` stores parents, gives a topological order, checks
  d-separation (`is_d_separated`, `reachable`), and builds the moral graph.
- `DiscreteBayesianNetwork` holds a conditional probability table per node
  and supports ancestral sampling, the joint table, and brute-force queries.
- `LinearGaussianNetwork` computes the joint Gaussian of a linear-Gaussian
  DAG and draws ancestral samples.
- `IsingDenoiser` implements the energy (8.42), ICM, the graph cut, and
  loopy belief propagation; `IsingDenoiser.from_probabilities` builds it
  from agreement probabilities.
- `ChainMRF` passes forward and backward messages along a chain.
- `Factor` and `FactorGraph` build factor graphs from Bayesian networks or
  MRF clique potentials and run the sum-product and max-sum algorithms on
  trees (and forests), with optional evidence.

`chapters/ch08/graph_drawing.py` contains the small Matplotlib helpers used
to draw directed graphs, undirected graphs, and factor graphs.
