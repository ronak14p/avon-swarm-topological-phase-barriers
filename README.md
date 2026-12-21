# When Swarms Must Climb

**Winding, Curvature and Continuation in Cyclic Exchange**

Ronak Patel · Avon Labs · ronak@avonlabs.com

[Read the 15-page paper](paper/main.pdf) or inspect the [source](paper/main.tex),
[results](data/results.json) and [checksums](SHA256SUMS.txt).

## What the experiment measures

Each pair of neighboring agents in a regular polygon takes a turn executing
a closed exchange. A zero learned residual gives the clockwise default
amplitude −9/8. The target is +5/4. Training uses exact gradients of a
specified open-loop objective. The auxiliary objective supplies the preferred
orientation. The height lift protects the intermediate trajectories when a
third spatial direction is available.

For total turn count W, the normalized minimax height above the wrong
well equals W/4 exactly when the weighted coupling gap is at least one.
The rise from zero residuals is then 3807 W / 16384. Multiply by the
loss scale for physical cost. At weaker coupling the paper gives a
constructive bypass and an exact result for independent slots.

## Practical schedule

1. Compute the largest eigenvalue of the scaled graph Laplacian in the
   paper. Call this value σ.
   Set the normalized step to h = 1 / (5.75 + σ).
2. Start with zero residuals and use the per-turn weighted gradient update
   in equation (8) at λ = 2/3. For unit separation, raise the shared
   height amplitude to 1/2 before starting.
3. Once the minimum amplitude reaches 1/2, lower the height to zero,
   restore λ = 1 and refine to tolerance. A fixed first stage of
   ceil(39 / (4 h)) updates also suffices at the exact zero start.

Only the final planar policy is deployable if the lift is unavailable.
Continuous planar interpolation can collide. The guarantees concern these
templates, directed reward and update rules. The noisy escape result is a
lower bound at small temperature. It does not predict a finite-time
success rate for unrelated learning algorithms.

## Reproduction

Use Python 3.14.8 with NumPy 2.5.5, SymPy 1.14.0 and Matplotlib 3.11.2
for the recorded numeric environment. The full build uses Bash, Tectonic
0.17.0, qpdf, Poppler utilities and sha256sum. The first compile can require
network access for the TeX bundle. No datasets or pretrained models are
needed. Run from this directory.

```sh
sha256sum --check SHA256SUMS.txt
bash scripts/replay.sh
```

Set PYTHON and TECTONIC to the desired executable names if needed.
The replay regenerates the experiments, figures, manuscript and manifest.
It compares two complete passes, with a cache-only second compilation.
It checks TeX diagnostics, the author block, PDF metadata, page count and
PDF structure. To check against the distributed hashes after rebuilding,
preserve the original manifest separately or use Git to inspect changes.
Versions, fonts and numerical libraries can affect byte-level output.

For the experiments alone run `python3 scripts/verify_and_run.py`.
This also refreshes the manifest for available files. Recompile the paper
with the full replay after changing any figure or text. Local build caches
and logs are excluded from version control.

## Reading the outputs

- [The exchange diagram](figures/exchange.pdf) shows the two orientations
  and the lifted section through the planar collision.
- [The barrier plot](figures/barrier.pdf) compares the diagonal path to a
  transverse detour. The sampled peak is 1.88472. The proof certifies
  an upper bound of 1.9375 along the entire detour.
- [The training plot](figures/training.pdf) shows the exact zero start
  and the scalar slowdown near the sharp λ = 4/5 cutoff.
- The JSON stores the winding checks, exact symbolic values, graph tests,
  switch and refinement counts, and finite-temperature first hits.
  Each of five batches contains one exact zero start and 32 nearby starts.
  In the noisy test a zero first-hit index indicates right censoring.
  The normalized cost is used throughout except for the two fields
  `physical_height` and `initial_excess`, which use a scale of two.
