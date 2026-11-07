# Shor Algorithm Simulators

This repository contains small, plain-NumPy simulators for two closely related
Shor order-finding workflows:

- `main.py`: Kitaev / semi-classical Shor using one reusable control qubit.
- `standard_shor.py`: textbook Shor using a full `t`-qubit control register
  and an inverse QFT.

Both implementations are intended for toy-scale integers and for studying the
structure of the algorithms, not for efficient large-number factoring.

## Repository Layout

- `main.py`: command-line entry point for the one-control-qubit simulator.
- `standard_shor.py`: command-line entry point for the standard simulator.
- `shor_common/`: shared modular arithmetic, continued-fraction
  post-processing, simulator error models, and common Shor helper functions.
- `shor_one_qubit/`: Kitaev phase-estimation implementation.
- `shor_standard/`: standard phase-estimation implementation.
- `error_correction/`: classical recovery and bit-string distance diagnostics
  for the Kitaev simulator.
- `graphs/`: plotting scripts grouped by error model, generated figures/data,
  and graph-specific documentation in `graphs/README.md`.
- `tests/`: unit tests for both Shor implementations, diagnostics, and graph
  helpers.

The algorithm-specific packages are intentionally small: `shor_one_qubit/`
contains the iterative phase-estimation flow, while `shor_standard/` contains
the full-control-register phase-estimation flow. Shared pieces live in
`shor_common/`.

## Requirements

- Python 3.10+
- NumPy
- pytest for tests
- matplotlib for graph scripts

Install dependencies in your environment:

```bash
pip install numpy pytest matplotlib
```

## Kitaev / One-Control-Qubit Shor

Run one factoring attempt pipeline with a random coprime base `a`:

```bash
python main.py 21 --seed 282
```

Run a single attempt with a fixed base:

```bash
python main.py 21 --a 11 --bits 10 --seed 282
```

Use Ekera continued-fraction postprocessing for a single quantum shot:

```bash
python main.py 21 --a 11 --bits 11 --postprocess ekera --ekera-frequency-bound 10 --ekera-smoothness-multiplier 10 --seed 282
```

Important options:

- `N`: integer to factor.
- `--a`: optional fixed base for a single attempt.
- `--bits`: number of iterative phase-estimation bits. If omitted, the default
  is `2 * ceil(log2(N)) + 1`.
- `--attempts`: max attempts when `--a` is omitted. Default is `1` for
  `one_shot`/`ekera` and `10` for `rescue`.
- `--postprocess`: `one_shot`, `rescue`, or `ekera`.
- `--ekera-frequency-bound B`: with `--postprocess ekera`, solve the measured
  frequency and its `B` nearest neighbors on each side (default `10`).
- `--ekera-smoothness-multiplier C`: with `--postprocess ekera`, set the
  `c*m` prime-power bound used to recover missing order factors (default `10`).
- `--measurement-bitflip-error [P]`: no value means exactly one random
  measurement bit flip; a value means independent per-detection bit flips with
  probability `P`.
- `--controlled-unitary-depolarizing-error P`: block-level work-register
  depolarizing trajectory error after each controlled-`U` block.
- `--controlled-unitary-per-qubit-depolarizing-error P`: per-work-qubit
  depolarizing trajectory error after each controlled-`U` block.
- `--inverse-qft-coherent-overrotation EPSILON`: replace every inverse-QFT
  rotation angle `theta` by `(1 + EPSILON) * theta` at all `t(t-1)/2`
  logical rotation locations.
- `--inverse-qft-single-qubit-angle-error-stddev SIGMA1Q`: add an independent
  absolute angle error drawn from `N(0, SIGMA1Q^2)`, in radians, to each of
  Kitaev's `t-1` compiled single-qubit inverse-QFT feedback rotations. This
  can be combined with the systematic overrotation option.
- `--seed`: optional RNG seed.

## Standard Shor

Run the textbook phase-estimation version:

```bash
python standard_shor.py 15 --a 2 --control-qubits 8 --seed 2
```

The same Ekera postprocessor can be used with any standard phase-estimation
backend:

```bash
python standard_shor.py 21 --a 11 --bits 11 --standard-backend analytic --postprocess ekera --seed 282
```

The standard simulator uses:

- `t` control qubits, set by `--control-qubits` or its alias `--bits`;
- `L = ceil(log2(N))` work qubits;
- a full control/work state of size `2^t * 2^L`;
- inverse QFT on the control register;
- the same continued-fraction order recovery and factor extraction as the
  Kitaev version.

Important options:

- `N`: integer to factor.
- `--a`: optional fixed base for a single attempt.
- `--control-qubits`, `--bits`: number `t` of control-register qubits. If
  omitted, the default is `2 * ceil(log2(N)) + 1`.
- `--attempts`: max attempts when `--a` is omitted.
- `--standard-backend`: `statevector` (default) stores the full control/work
  state; `analytic` samples a local window of standard-QPE outcomes from the
  classically computed order; `eigenphase` samples the full ideal QPE
  distribution sequentially in `O(t)` time without a work register or a
  sampling window. Both order-based backends are useful for large-`t`
  measurement-error diagnostics.
- `--analytic-window`: number of integer outcomes on each side of a QPE peak to
  include when using `--standard-backend analytic`. Analytic runs report the
  captured QPE probability mass for this truncated window, so you can check
  whether the window is wide enough for the tested order.
- `--postprocess`: `one_shot`, `rescue`, or `ekera`, with the same Ekera
  parameter options as the Kitaev CLI.
- `--measurement-bitflip-error [P]`: final control-register measurement bit
  flips.
- `--controlled-unitary-depolarizing-error P`: statevector backend only;
  block-level work-register depolarizing trajectory error after each
  controlled-`U` block.
- `--controlled-unitary-per-qubit-depolarizing-error P`: statevector backend
  only; per-work-qubit depolarizing trajectory error after each controlled-`U`
  block.
- `--inverse-qft-coherent-overrotation EPSILON`: statevector backend only;
  apply the same fractional calibration error to all `t(t-1)/2` inverse-QFT
  controlled-phase rotations.
- `--inverse-qft-two-qubit-angle-error-stddev SIGMA2Q`: statevector backend
  only; add an independent absolute angle error drawn from
  `N(0, SIGMA2Q^2)`, in radians, to each of the `t(t-1)/2` controlled-phase
  rotations. This can be combined with the systematic overrotation option.
- `--seed`: optional RNG seed.

Controlled-unitary depolarizing error models are implemented for the
one-control-qubit simulator and for the standard simulator's `statevector`
backend. The order-based standard backends support only final measurement
bit-flip errors; they sample ideal QPE outcomes from the classically computed
order, so there is no evolving control/work state or work-register trajectory
on which depolarizing Pauli errors could act.

There are two coexisting coherent inverse-QFT error models:

- The systematic fractional model uses the same `t(t-1)/2` logical rotation
  terms in both implementations and maps every angle as
  `theta -> (1 + epsilon) * theta`.
- The physical Gaussian model uses the actual compiled gates in each
  implementation. Kitaev has `t-1` single-qubit feedback rotations and adds
  independent `delta_j ~ N(0, sigma_1q^2)` errors. Standard QPE retains
  `t(t-1)/2` two-qubit controlled-phase gates and adds independent
  `delta_k ~ N(0, sigma_2q^2)` errors.

When both models are enabled, a standard controlled-phase angle becomes
`(1 + epsilon) * theta_k + delta_k`. For Kitaev, the scaled logical feedback
terms are first combined into one physical rotation for iteration `j`, then
one `delta_j` is added to that compiled angle. New Gaussian errors are sampled
for every physical gate occurrence in every trial. Each sampled error is still
a unitary rotation, so it is a coherent gate error within that trial; averaging
over independently sampled errors produces a stochastic ensemble.

Hadamards, swaps, controlled modular powers, and measurements remain ideal
unless another error model is also enabled. Nonzero inverse-QFT coherent errors
are not available in the order-based standard backends because those backends
do not execute an inverse-QFT circuit.

## Control-Qubit Pauli Errors

Both CLIs accept repeatable, deterministic control-qubit fault specifications:

| Option | Original location in the standard circuit |
|---|---|
| `--control-error-case1 K PAULI` | Pre-SWAP wire K, after preparation H and immediately before its CU |
| `--control-error-case2 K PAULI` | Pre-SWAP wire K, after all CUs and before the SWAP sequence |
| `--control-error-case3 K L PAULI` | Post-SWAP wire K, immediately before its L-th IQFT gate |

Indices start at 1, with `1 <= K <= t` and `1 <= L <= t`. `PAULI` is X, Y,
or Z (case insensitive). L counts **every gate touching the wire**, including
both endpoints of a controlled phase. It excludes SWAPs and measurement.
Rotations in each IQFT block use descending partner order.

All cases can be combined, and options can be repeated:

```bash
python standard_shor.py 21 --a 11 --bits 4 --seed 2 \
  --control-error-case1 2 X --control-error-case1 4 Z \
  --control-error-case2 3 Y \
  --control-error-case3 2 2 Z --control-error-case3 4 3 X
```

Replace `standard_shor.py` with `main.py` to run Kitaev with **exactly the
same standard-circuit indices**. Cases 1 and 2 on wire K map to round
`t + 1 - K`, respectively before CU and after CU/before feedback. Case 3
on post-SWAP wire K maps to round K:

- **3A**, `L <= t-K+1`: the corresponding position before an individual
  feedback rotation or the final H. Feedback slots remain present even when
  the controlling bit is zero.
- **3B**, `L > t-K+1`: after the final H, before measurement. Distinct original
  sites retain separate events, even though they share this Kitaev slot.

Faults execute in circuit order, irrespective of CLI option order. Multiple
faults at the same original site execute in the order supplied. Collapsed
3B faults execute in ascending original L, with input order breaking ties.
Every specified fault occurs once per phase-estimation attempt. Classical
factoring shortcuts do not execute the quantum circuit. No random fault
sampling is implied by these options.

The CLI prints the configured faults separately for **cases 1, 2, 3A, 3B**,
including their standard diagram labels and mapped Kitaev locations. It also
prints `time_taken_seconds` for the elapsed run time. With t controls, case-3
labels are `(K-1)*t+L`, case-1 labels are `t*t+K`, and case-2 labels are
`t*t+t+K`. For t=4, these reproduce labels 1–16, 17–20, and 21–24.

The standard simulator requires `--standard-backend statevector` for control
faults. Case 1 activates the sequential controlled-power path; case 3
activates gatewise IQFT. Runs without these faults retain the existing fast
paths. Quantum faults act before measurement and are separate from the
existing classical measurement-bitflip model.

The same operators are inserted in both circuits; this does not force the
noisy distributions to agree. With otherwise ideal gates, single faults in
cases 1, 2, 3A, and the first 3B site on each wire give equivalent
distributions. Later 3B sites can differ for X/Y: for t=4, these are labels
12, 15, and 16. Single Z faults remain equivalent at every mapped site.

Existing noise options can be combined with these faults. In the expanded
Kitaev path, the single-qubit Gaussian feedback model still draws one angle
per round with feedback (t-1 total); that additive rotation occurs after all
individual feedback slots, before the 3A fault immediately preceding H.
Work-register noise remains immediately after CU, before mapped case-2 faults.

The Python API uses the same specification:

```python
from shor_common import ControlError, ErrorConfig, control_error_locations

config = ErrorConfig(control_errors=(
    ControlError(case=1, k=2, pauli="X"),
    ControlError(case=2, k=3, pauli="Y"),
    ControlError(case=3, k=4, l=3, pauli="X"),
))
# Pass config as error_config=... to either simulator.
sites = control_error_locations(4)  # all 24 original sites and their mapping
```

Location-scan plots live in `graphs/control_error/`. Cases 1/2 produce curves;
case 3 produces `(K,L)` heatmaps for standard, Kitaev, and their difference.
With `--num-errors 2`, cases 1/2 become `(K1,K2)` heatmaps; case 3 uses grouped
site indices to show all four 3A/3B combinations. Use `--pauli X` for XX or
`--paulis X Z` to assign different operators to the two faults. Each pair is
simulated together, and a lookup CSV identifies the vectorized sites.
Both exact numerical probabilities and Monte Carlo estimates support the
`one_shot`, `rescue`, and `ekera` postprocessors. Monte Carlo uses fresh
randomness unless `--seed` is supplied. For example:

```bash
python graphs/control_error/plot_order_recovery_vs_location.py 21 --a 11 --bits 11 --case 3 --pauli X --method exact --postprocess ekera
```

See [the graph documentation](graphs/README.md#control-qubit-error-location-plots)
for region selection, sampling, confidence intervals, and output options.

To compare recovery as a function of independent error probability at every
eligible control site, use the separate Monte Carlo sweep:

```bash
python graphs/control_error/plot_order_recovery_vs_error_probability.py 21 --a 11 --bits 11 --pauli all --min-p 0 --max-p 0.1 --num-points 11 --trials 1000 --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The default expanded model preserves every original standard-numbered error
opportunity in both circuits. All 3B faults map between Kitaev H and measurement,
including multiple independent opportunities at the same gap. All three cases are enabled by
default; `--cases 1 3` selects a subset. Choose `--pauli X`, `Y`, or `Z` for
a fixed operator, or `all` to choose X/Y/Z uniformly and independently at
each faulty site. See [the probability-sweep documentation](graphs/README.md#control-error-probability-sweeps)
for the site convention, outputs, and confidence intervals.

Use `--pauli X Z` to overlay separate pure-X and pure-Z experiments in the
recovery-versus-p plot, with a separate Standard-minus-Kitaev curve for each.
`--pauli all` remains the uniform mixed channel. A single `--pauli X` keeps
the existing X-only plot.

The recovery-versus-p tool also accepts `--kitaev-model compiled` to combine
Kitaev's feedback rotations into one rotation per round and allow one fault
opportunity per eligible gate gap. With all cases enabled this gives
`3*t-1` Kitaev sites, versus `t*(t+2)` in the default `expanded` model.
Zero-angle compiled rotations retain their slots. Compiled mode has no errors
between the final H and measurement, which together represent ideal X-basis
measurement. Expanded retains every mapped 3B fault. See the
[compiled-model details](graphs/README.md#compiled-kitaev-feedback-for-probability-sweeps).

Both control-error plotting tools accept `--base-mode all` in place of `--a`
to average each point over all coprime bases in `2 <= a <= N-2`, with equal
weight per base. Location scans support this in exact and Monte Carlo modes,
including two-error heatmaps; probability sweeps use Monte Carlo. `--trials`
(also `--trials-per-base`) is the count per base, algorithm, and point.
See [base averaging](graphs/README.md#averaging-control-error-plots-over-coprime-bases)
for examples and the exported per-base contributions.

Exact initial recovery-loss slopes at p=0 can be swept automatically over t:

```bash
python graphs/control_error/plot_initial_slope_vs_control_qubits.py 21 --base-mode all --min-bits 6 --max-bits 12 --kitaev-model expanded compiled --pauli X --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

This plots both loss rates `L=-P'(0)` and the standard/Kitaev slope ratios,
with optional model selection and per-base averaging. No p, seed, or trial
count is required. For all-region X noise, the counting references are
`1` (expanded) and `t+1` (compiled); the measured slopes weight
each single-fault site by its actual recovery loss. See the
[slope documentation](graphs/README.md#initial-recovery-slopes-versus-phase-bit-count).

To plot the ratio of standard and compiled Kitaev average X-error losses
per candidate site, use:

```bash
python graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py 21 --base-mode all --min-bits 6 --max-bits 15 --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The plotted quantity is `Q(t) = [L_std(t)/(t^2-1)] / [L_Kit(t)/(t-1)]`,
so the slope ratio is exactly `(t+1)*Q(t)`. Add `--reference-c 0.5` for a
horizontal reference. A common P0 normalization cancels from Q. This replaces
the compiled-loss-per-site plotting script. See
[the average loss ratio diagnostic](graphs/README.md#average-x-error-loss-ratio-versus-phase-bit-count)
for outputs and interpretation.

For larger t, use sequential Monte Carlo with pointwise approximate 95%
confidence intervals:

```bash
python graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py \
  21 --base-mode all --min-bits 10 --max-bits 30 --bits-step 2 \
  --method monte-carlo --trials 20000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The seed is omitted by default; add `--seed 123` to reproduce a run.
Both methods reuse quantum calculations for bases with the same order,
while retaining equal weight and separate postprocessing for every base.
Monte Carlo samples the full circuit distribution without a `2^t`
statevector, so the exact outcome/statevector caps do not apply.

To increase N and set `t=2*ceil(log2(N))+1` automatically, use the new
random-base sweep. Its default
[numbers config](graphs/config/control_error_numbers.json) contains ten
randomly selected semiprimes, with t increasing from 11 to 29:

```bash
python graphs/control_error/plot_average_loss_ratio_vs_number.py \
  --numbers-file graphs/config/control_error_numbers.json --trials 20000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Here `--trials` is the total number of trials **per N**. Each trial draws a
fresh uniform eligible coprime base. Both expanded and compiled curves are
shown by default; choose one with `--kitaev-model expanded` or
`--kitaev-model compiled`. Standard and Kitaev error locations are sampled
independently for both models. See
[the N-sweep documentation](graphs/README.md#average-loss-ratio-across-n-with-random-bases).

The initial-slope plot and both average-loss-ratio plots also accept
`--pauli X Z`, or `--pauli Z` alone. Fixed-N Q supports both `--method exact`
and `--method monte-carlo`; the N sweep uses Monte Carlo, with `--trials`
counted per N **per Pauli**. For all-case Z noise the candidate-site counts
are `t(t+5)/2` for standard/expanded and `3t-1` for compiled Kitaev, giving
`L_std/L_Kit = t(t+5)/(2(3t-1))*Q_Z`. See
[the X/Z workflow details](graphs/README.md#comparing-x-and-z-control-noise)
for commands, normalization, and output conventions.

To compare the phase-estimation distributions themselves for a fixed base,
use the separate Standard/compiled Kitaev distribution plot:

```bash
python graphs/control_error/plot_phase_estimation_distribution.py \
  21 --a 11 --bits 11 --pauli X Z --probabilities 0.01 0.05 --trials 100000
```

It produces one figure per p, with distribution overlays and Standard-minus-
Kitaev differences for each Pauli. The common noiseless reference is exact
for these settings. Add `--phase-window 0.15 0.18` to zoom without changing
normalization, `--bins 256` to aggregate adjacent outcomes, or
`--confidence-bands` for pointwise sampling intervals. These are raw phase
outcomes before Ekerå or continued-fraction postprocessing. See
[the distribution documentation](graphs/README.md#control-error-phase-estimation-distributions).

For a Gaussian-smoothed view, add `--distribution-style smooth --smooth-sigma-bins 2`.
Use `--distribution-style both` to overlay raw and
smoothed curves. Smoothing is circular in phase and affects the figure
only; CSV counts, probabilities, and intervals remain raw.

To see the complete peak at phase zero, add `--phase-window -0.05 1.05`.
The plot repeats the phase distribution modulo 1 across its boundaries;
the exported outcomes and probabilities stay unchanged.

Expanded outputs retain `modelv2` and their complete original mapping.
Compiled outputs use `modelv3`, excluding the H-to-measurement gap; combined
slope figures also use `modelv3` and record the version of each curve.
Expanded results predating modelv2 omitted 3B faults and must be regenerated.
Compiled modelv2 included the measurement gap and represents a different
noise policy; regenerate compiled or combined plots for the current policy.
Error-location plots retain their original, complete mapping.

## Running Tests

From the repository root:

```bash
python -m pytest -q
```

Use `python -m pytest` rather than bare `pytest` if your environment does not
automatically put the repository root on `PYTHONPATH`.

## Generating Graphs

Graphing scripts and their generated outputs live in `graphs/`.
See `graphs/README.md` for the current list of scripts and examples.

## Expected Behavior and Limits

- This project is intended for composite numbers and toy-scale demonstrations.
- Prime inputs are out of scope. In particular, small primes such as `N=3` can
  fail when selecting random `a`.
- Outputs are probabilistic because measurements are sampled; set `--seed` for
  reproducibility.
- `final_work_state` is intentionally omitted from CLI output to keep output
  readable.
- The standard simulator stores the full `2^t * 2^L` state, so it grows much
  faster in memory than the one-control-qubit simulator when
  `--standard-backend statevector` is used.

## Development Notes

- The default post-processing mode is `one_shot`, which accepts only verified
  candidate exponents that occur directly as bounded continued-fraction
  denominators. It does not reduce them, so a returned candidate can be a
  multiple of the true multiplicative order.
- The `rescue` mode additionally searches multiples and reduces candidate
  exponents; it is useful for simulator-side comparison, but is more aggressive
  than a strict one-shot hardware workflow.
- The `ekera` mode implements the continued-fraction postprocessing from
  Ekera's single-run success analysis. It searches `j-B,...,j+B`, takes the
  last convergent denominator below `sqrt(2^t)` for each frequency, filters
  these reduced-order candidates, completes missing `c*m`-smooth factors, and
  returns the minimum verified completion. Here `m` defaults to the least
  integer satisfying `2^m >= N`. This mode is classical and therefore works
  with all standard backends; depolarizing errors still require statevector.
  Reference: Martin Ekera, "On the success probability of quantum order
  finding," arXiv:2201.07791v2.
- Modular multiplication is simulated directly as a permutation of the work
  register basis states. There is not yet a reversible gate-level backend.
- Depolarizing-error studies use trajectory Pauli errors after controlled
  unitary blocks. The one-control-qubit simulator steps through those blocks
  naturally; the standard statevector backend uses a sequential controlled-power
  construction when such errors are enabled.
