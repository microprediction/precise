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

## Bowling path experiment

The HumpDay simulator is adapted with optional pin trajectory recording.
Each episode has its own random throw distribution, 105 pins, overlapping
20-pin neighborhoods and independently simulated clouds. The target is an
independent full-system ensemble. Generate separate episodes offline:

    mkdir -p train test
    for s in $(seq 1 20); do python bowling_data.py --seed "$s" --output "train/$s.npz"; done
    for s in $(seq 1001 1005); do python bowling_data.py --seed "$s" --output "test/$s.npz"; done
    python test_region_model.py
    python region_model.py --train 'train/*.npz' --test 'test/*.npz'

The region model uses shared empirical quantile edges fitted only to input
clouds, a per-pin temporal GRU, permutation-invariant sample pooling, weighted
region overlap message passing and a time-major autoregressive categorical
decoder. It supports variable region count, pin count and path length (within
each episode regions must have equal size). It compares graph messages with
global mean messages. The output is a normalized discrete joint path law.

Limitations: the decoder is serial and expensive for 105 pins; start with
coarse temporal stride and small episodes. Region embeddings are pooled,
not yet explicit joint separator density tokens. Quantile bins have ties
and do not imply uniform margins for collision indicators or stationary pins.
No exact marginal consistency or physical constraints are enforced.
Continuous reconstruction, cascade scores, classical junction-tree/transport
baselines, and TurboQuant compression remain to be implemented. Neither
the smoke test nor training has been executed in the PR authoring session.

## CPU smoke results

PyTorch 2.10.0 CPU, one OpenMP thread. The model and smoke test were
reconstructed locally from the fetched PR source (direct GitHub checkout
was unavailable in the execution container). The small synthetic smoke
test passed, including backward, sampling and row/region permutation checks.
A separate synthetic shape test used 105 variables, 21 dates, 3 channels,
15 overlapping 20-variable regions, 4 samples per region, 2 target paths
and hidden width 16. Both graph and graph-free models completed a forward,
backward and AdamW step, and generated samples of shape (2,105,21,3).
Initial losses were 2.7762 and 2.8200 nats/token respectively; these are
untrained smoke values, not comparative performance results. The actual
bowling physics data pipeline and full training remain untested.
