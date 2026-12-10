# Graph-conditioned copula completion (pilot)

Run from this directory with Python, numpy and PyTorch installed:

    python experiment.py --steps 1000 --seed 42

No changes to precise runtime dependencies. The pilot uses a fixed seven-variable
region chain, independently drawn local clouds, and held-out global samples.
Each region has a noisy modular arithmetic constraint invisible to pairwise
correlation. A shared recurrent region-message network conditions a categorical
autoregressive density decoder. The graph-free control uses global mean messages
with the same trainable parameter count. Row pooling is permutation invariant.
This is a small architecture smoke experiment, not yet a foundation model.

Report held-out discrete NLL and empirical local marginal total variation.
The uniform independent reference is the population Gaussian-copula limit for
this pairwise-independent generator. Empirical TV includes finite-sample noise.

## Required next experiments

- Strong non-neural baseline: smoothed local categorical conditional tables
  composed along the known junction tree. This generator is exactly a junction
  tree, so this baseline should be very difficult to beat. Do not claim an
  advantage over classical gluing from beating independence.
- Randomize graph topology, variable labels, region order and dimension; use
  shared coordinate identities and joint separator tokens for multi-coordinate
  overlaps. The current pilot uses fixed positions and singleton separators.
- Add cyclic compatible margins, noisy incompatible margins, nonlinear
  continuous copulas, and multivariate paths with temporal dependence.
- Compare with exact maximum-entropy completion on small discrete problems,
  vine copulas and conditional flow models; report uncertainty across seeds.
- Evaluate held-out higher-order moments, portfolio projections, tail events,
  marginal consistency and conservative extension. Avoid claiming recovery of
  unidentified dependence outside the synthetic prior.
- Add quantized distribution embeddings and test compression against uncompressed
  messages; TurboQuant inner-product guarantees do not imply density fidelity.

No numerical results are claimed here; training has not been run by the author
of this draft PR.
