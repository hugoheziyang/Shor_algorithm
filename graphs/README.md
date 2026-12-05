# Graph Scripts

The scripts in this directory generate figures and text summaries for Shor
simulator diagnostics. Measurement bit-flip studies live under
`graphs/measurement_error/`; depolarizing-error studies live under
`graphs/depolarizing_error/`; coherent inverse-QFT studies live under
`graphs/coherent_error/`; mapped control-qubit Pauli studies live under
`graphs/control_error/`. Run them from the repository root with:

```bash
python graphs/measurement_error/<script>.py ...
python graphs/depolarizing_error/<script>.py ...
python graphs/coherent_error/<script>.py ...
python graphs/control_error/<script>.py ...
```

All scripts use Matplotlib's non-interactive `Agg` backend and set
`MPLCONFIGDIR` to `/tmp/matplotlib-shor`, so they work in headless terminals.
When `--output` is omitted, figures and summaries are written under the
matching error folder, e.g. `graphs/measurement_error/figures/` plus
`graphs/measurement_error/data/`, or `graphs/depolarizing_error/figures/` plus
`graphs/depolarizing_error/data/`. Custom `--output` paths only change the
figure path.

Unless noted otherwise, the default phase-bit count is
`2 * ceil(log2(N)) + 1`, `--seed` defaults to random sampling, and
`--measurement-bitflip-error` is disabled by default. Passing
`--measurement-bitflip-error` without a value applies exactly one random
measurement bit flip per phase-estimation run; passing a number `P` applies
independent per-bit measurement flips with probability `P`.

When standard Shor uses the statevector backend, plot scripts allow
`--bits < 2 * ceil(log2(N)) + 1` but emit a warning. Analytic standard-backend
configured-instance plots keep the stricter fixed-bit guard.

## Measurement Error Scripts

### Fixed-base initial slopes and average loss ratio versus phase bits

`measurement_error/plot_initial_slope_vs_control_qubits.py` and
`measurement_error/plot_average_loss_ratio_vs_control_qubits.py` are the
measurement-bitflip counterparts of the control-error diagnostics. Supply
one fixed coprime base with `N --a A`. These tools focus on orders that are
not powers of two; they reject power-of-two orders with an explanatory error.
No base averaging is performed.

For `r=ord_N(a)`, define `m=ceil(log2(r))`, `n=min(2m,t)`, and
`Delta_A,i=P0-P_A,i`, where `P_A,i` is the exact-order recovery probability
conditional on exactly readout position i being physically flipped.
Positions are numbered MSB-first, while Kitaev executes rounds t down to 1.
The coefficients are

```text
L_A = -P_A'(0) = sum_i Delta_A,i
H_std = sum_(i<=n) Delta_std,i
T_std = sum_(i>n) Delta_std,i
Q = (L_Kit/t)/(H_std/n)
R = L_Kit/L_std = (t/n)*Q/(1 + T_std/H_std)
```

The last identity requires nonzero denominators. `R` is calculated directly
even when `H_std=0` makes Q undefined. All ratios here use **Kitaev over
standard**, the inverse orientation of the control-error tools. Signed
single-position losses are retained, including flips that improve recovery.
The reference `t/n` assumes Q=1 and a negligible standard tail; tail safety
is tested rather than imposed. At t<2m the head contains all t positions.

For example, N=55, a=2 has r=20 and m=5. An exact calculation over moderate
phase registers is:

```bash
python graphs/measurement_error/plot_initial_slope_vs_control_qubits.py \
  55 --a 2 --min-bits 10 --max-bits 14 --bits-step 1 \
  --method exact --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The slope figure plots both total loss coefficients, the ratio R alongside
`(t/n)*Q` and `t/n`, and the standard/Kitaev tail coefficients. Positive L
means initial degradation. The signed derivatives `P_A'(0)=-L_A` and the
initial standard-minus-Kitaev advantage `L_Kit-L_std` are also exported.

For larger t, use the fast eigenphase Monte Carlo mode:

```bash
python graphs/measurement_error/plot_average_loss_ratio_vs_control_qubits.py \
  55 --a 2 --min-bits 10 --max-bits 30 --bits-step 2 \
  --method monte-carlo --trials 100000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 \
  --ekera-smoothness-multiplier 1 --reference-c 1
```

The same calculation options work for both scripts. Choose `--postprocess
one_shot`, `rescue`, or `ekera`. Ekerå parameters B, c, and the effective
order-bound exponent M stay fixed across t; M defaults to `ceil(log2(N))`.
An explicit `--ekera-order-bit-bound M` only needs to satisfy `2**M > r`.
This M is distinct from the m used to partition positions. Neither a p grid
nor a finite-difference slope fit is required.

Exact mode includes every eigenphase and recorded outcome using conditional
branch probabilities and the actual chosen postprocessor. Its memory scales
as `O(t*2**t)`; the default `--max-exact-outcomes 262144` guards the largest
outcome space. Exact mode rejects sampling options. Monte Carlo samples the
full distribution without a frequency window or full statevector, with
storage polynomial in t and batch size. Floating-point arithmetic limits
numerical precision in both modes.

In Monte Carlo mode, `--trials` means paired samples per t, per circuit, per
nonempty head/tail region. Every trial has a uniform eigenphase and fresh,
independent uniform site draws for standard head, standard tail, Kitaev head,
and Kitaev tail. These paths share the clean trajectory and measurement
uniforms. Standard flips only the final output; Kitaev feeds the corrupted
readout into subsequent rounds. Region size times mean paired loss estimates
each coefficient. The calculation retains full covariance between the
paired estimators. Linear quantities have pointwise approximate 95% normal
intervals; ratios have Fieller intervals. A denominator interval containing
zero produces an unbounded ratio interval, with a notice in the figure and
metadata in the CSV. These are pointwise simulation intervals, not
simultaneous or asymptotic bounds. `--batch-size` defaults to 1024; omitted
`--seed` gives fresh randomness and records the generated seed entropy.

Use `--bits-values 10 14 20 30` instead of the range options. The defaults
match the control-error plots: t from `max(2, default_t(N)-5)` through
`default_t(N)+1`. Axis options are `--loss-y-min/max` and `--ratio-y-min/max`
for the initial-slope figure, and `--q-y-min/max` for the Q figure. Each bound
can be supplied independently. `--reference-c` draws an optional positive
horizontal reference in the Q plot, without asserting an asymptotic bound.

Outputs use filenames starting `initial_slope_measurement_bitflip_` or
`average_loss_ratio_measurement_bitflip_`: PNG in
`graphs/measurement_error/figures/`, plus summary CSV, `_sites.csv`, and JSON
in `graphs/measurement_error/data/`. Override paths with `--output`,
`--data-output`, `--site-data-output`, and `--metadata-output`.
The summary includes P0, head/tail coefficients, signed slopes, per-position
means, Q, R, the standard tail/head ratio, and uncertainties. Exact site
CSVs contain every position's recovery probability and loss. Sampled site
CSVs contain conditional estimates and their counts; unequal site counts
mean their unweighted sum need not equal the main regional estimator.
Unsampled sites have empty estimates. Terminal output reports progress,
coefficients, Q, R, the finite-grid minimum of Q, paths and elapsed time.

### `plot_position_loss_and_cumulative.py`

For fixed N and t, plots both implementations' single-position losses
`Delta_A,i(t)=P0(t)-P_A,i(t)` against i and the cumulative sums
`C_A(n;t)=sum_(i=1..n) Delta_A,i(t)` against n. The phase precision stays at
the designated t throughout; varying n does not run shorter QPE circuits.
The third panel plots `C_Kit(n;t)-C_std(n;t)`: positive values indicate
larger accumulated Kitaev loss. At n=t this difference is `L_Kit-L_std`.
At n=t, the cumulative curve equals `-P_A'(0;t)`. Each term comes from a
separate experiment with exactly one forced physical readout flip, including
its subsequent Kitaev feedback effects. The cumulative curve does not
describe simultaneously flipping all the first n bits.

```bash
python graphs/measurement_error/plot_position_loss_and_cumulative.py \
  55 --a 2 --bits 30 --method monte-carlo --trials 100000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Use `--postprocess one_shot` for ordinary one-shot continued fractions.
The usual Ekerå B, c, and M options are supported. Add
`--ekera-cutoff-exponent ALPHA` to experiment with the strict denominator
cutoff `q < 2**(ALPHA*t)`, for `0 <= ALPHA <= 1`. The default `0.5` retains
Ekerå's square-root cutoff; `1` uses `q < 2**t`. At `0`, the cutoff is
`q < 1`, so there are no candidates and the recovery probabilities and
losses are zero. This parameter affects postprocessing for both standard
and Kitaev and works with every base mode. It is recorded in the figure
title, automatic filenames (`_cut...`), and JSON `ekera_config`. The existing
`q < 2**M` candidate filter still applies after selecting the last convergent.
For example, append `--ekera-cutoff-exponent 0.3` to the command above.
Use the same `--seed` to compare cutoff values with the same sampled paths.
`--bits` defaults to
`2*ceil(log2(N))+1`. For a moderate t, use `--method exact` and omit
`--trials`, `--seed`, and `--batch-size`; the default exact-outcome cap is
262144. By default, a fixed base must be coprime and have a non-power-of-two
order. `--order-filter all` also allows power-of-two orders.

Use `--base-mode fixed --a A` (the default) for one base, `--base-mode all`
to average equally over the complete eligible base set, or `--base-mode
random` to draw a fresh uniform eligible base on each paired trial. Omit
`--a` in either averaged mode. The eligible population is
`2 <= a <= N-2, gcd(a,N)=1`, with `--order-filter non-power-of-two` applied
by default to preserve the earlier restriction. Add `--order-filter all`
to include every eligible coprime base, including power-of-two orders.
JSON records the base filter, accepted population size, and order multiplicities.

For the complete base average with exact outcome probabilities:

```bash
python graphs/measurement_error/plot_position_loss_and_cumulative.py \
  55 --base-mode all --bits 14 --method exact --order-filter all \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

At larger t, either keep all bases and sample the quantum outcomes, or
sample bases and quantum outcomes together:

```bash
python graphs/measurement_error/plot_position_loss_and_cumulative.py \
  55 --base-mode all --bits 30 --method monte-carlo --trials 10000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1

python graphs/measurement_error/plot_position_loss_and_cumulative.py \
  55 --base-mode random --bits 30 --method monte-carlo --trials 100000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

In `all` mode, `--trials` is per base, per position, per implementation.
Every eligible base has equal weight. Calculations for bases sharing an
order are reused, retaining that order's full base multiplicity; this is
equivalent to evaluating the base average, not a uniform average over
distinct orders. The current postprocessors' success masks at fixed N
depend on the base through its order. Independent order groups receive
separate random streams; uncertainty accounts for the complete correlation
between reused samples within an order group.

In `random` mode, `--trials` is the total number of paired base draws per
position and implementation, with replacement. The same selected base is
used at every position and for both implementations within a paired trial.
Bases are sampled uniformly by rejection, including the selected order
filter, without enumerating the full population. Intervals include both
base-selection and measurement randomness. `random` requires
`--method monte-carlo`. JSON retains sampled base counts and order
frequencies for auditing. Explicit Ekerå M must bound every order in the
target population; validation uses the modular group's maximum order.

Monte Carlo evaluates **every position** with the requested number of
paired trials under the base-mode conventions above. Within a batch, all positions
and both implementations share the clean trajectory, eigenphase, and
measurement uniforms. The plotted per-position and cumulative intervals are
pointwise approximate 95% normal intervals. Cumulative uncertainty includes
the covariance between positions by summing the paired losses on each trial
before computing the variance. Difference intervals also retain the covariance
between standard and Kitaev, using each trial's cumulative difference.
This mode costs more than sampling one
random position per region in the slope/Q tools.

The figure retains the boundary after 2m, where `m=ceil(log2(r))`, and marks
the conventional phase precision `t0=2*ceil(log2(N))+1`. The m marker is
omitted. The conventional value is always given in the title; its vertical
line is drawn when t0 is within the plotted range.
For an averaged base ensemble there is no single m: the marker is labelled
`Mean 2m` in complete-average mode or `Sample mean 2m` in random mode.
JSON also records the minimum and maximum m. The curves are averaged
before the cumulative difference or final slope ratio is formed.
All three panels also mark the heuristic transition position `t/2 + m`,
using that same fixed-base m or (sample) mean m, i.e. half the existing
mean 2m value. For a custom Ekerå cutoff exponent `alpha != 0.5`, a separate
`alpha*t + m` reference is shown when within the plot range. With the default
cutoff these references coincide and only one is drawn. These positions are
approximate guides: the reduced phase denominator varies, and the transition
can be shifted or broadened by the recovery rule and feedback propagation.
JSON records both positions, including positions outside the plot range.
The combined legend appears below the panels.
Losses remain signed, so cumulative curves can decrease and can exceed one;
they are loss coefficients rather than probabilities. Axis bounds are
`--loss-y-min/max` for the top panel and `--cumulative-y-min/max` for the
middle panel, and `--difference-y-min/max` for the bottom difference panel.
The PNG, summary CSV, `_sites.csv` and JSON use the prefix
`position_loss_measurement_bitflip_` in the usual figures/data directories.
The site CSV includes each i, P0, Pi, paired loss, cumulative loss, trial
count, standard errors, and intervals, including the cumulative difference.
Output path overrides match the
slope tools above.

### `plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py`

Conditions on **exactly k injected measurement readout flips**, selecting a
uniform k-subset of the t positions without replacement. Kitaev flips enter
feedback immediately; k does not count additional output changes caused by
that feedback. Both implementations use full-distribution eigenphase sampling.

The upper panel defaults to the signed recovery loss `P_A[0] - P_A[k]`, and
the lower panel shows `P_standard[k] - P_Kitaev[k]`. Use `--quantity success`
for raw exact-order recovery probabilities in the upper panel. Zero errors
give identical paired standard/Kitaev outcomes and exactly zero gap.
`--quantity gap --x-axis L` (or `t`) instead produces a single gap panel.

Generate both views using the five-N-per-L config, for all L from 6 to 16:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --x-axis both --error-counts 0 1 2 3 4 5 6 \
  --base-mode random --trials 20000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

- `--x-axis errors` plots against k, with one color per L group (or per N
  with `--no-average-n-within-L`).
- `--x-axis L` plots against L, with one color per requested k.
- `--x-axis t` plots against the actual number of phase-estimation bits,
  which defaults to `t=2L+1`, with one color per k. This requires distinct
  phase-bit counts across work sizes; a common `--bits T` cannot distinguish
  multiple L groups on this axis. `--x-axis both` keeps the errors and L views.
- `--average-n-within-L` is enabled by default: first average uniformly over
  eligible coprime bases at each N, then give every N within L equal weight.
  `--show-individual-n` adds the individual base-averaged N results.
- `--numbers 55 2173` provides numbers directly instead of a JSON file.
  `--work-bits 6 10 16` selects L groups before sampling.
- `--min-L 11` selects `L >= 11`, also before fresh sampling. It is an
  inclusive cutoff: use 11 to plot strictly greater than L=10. This combines
  with `--work-bits` and also filters saved results without resampling.
- `--base-mode random --trials T` draws T uniform bases with replacement per
  N, sharing those trials across all k. `--base-mode all --trials-per-base T`
  gives each eligible base T trials per k. All mode enumerates bases;
  quantum measurements and error positions are still sampled. Bases with
  the same order are pooled with their multiplicities and independent trials.
- Eligible bases satisfy `2 <= a <= N-2` and `gcd(a,N)=1`. The default
  `--order-filter all` matches the recovery-probability plots; optionally use
  `--order-filter non-power-of-two`.
- Default precision is `t=2L+1`; `--bits T` overrides it. Each requested k
  must satisfy `0 <= k <= t` for every selected N.
- Both `--postprocess one_shot` and `--postprocess ekera` are supported,
  including both together. Ekerå options are `--ekera-frequency-bound B`,
  `--ekera-smoothness-multiplier C`, `--ekera-order-bit-bound M` (default L),
  and `--ekera-cutoff-exponent ALPHA` (default 0.5).
- Axis limits: `--loss-y-min/max` (or `--success-y-min/max`) for the upper
  panel and `--difference-y-min/max` for the lower panel.

Each run saves per-N and per-L CSV files and a JSON containing settings,
seed entropy, estimates and paired Monte Carlo standard errors, **before**
rendering PNGs. Default names start with `fixed_error_count_` and contain a
compact settings digest. `--output-prefix PATH` sets a common custom prefix.
Progress messages include elapsed time; a simulation-time summary is printed
after sampling, followed by total elapsed time including saving and plotting.
The approximate pointwise 95% intervals include base sampling in random
mode and use stratified variances in all mode. They condition on the chosen
N set; between-N spread is saved separately. Both implementations share
bases, eigenphases, measurement uniforms and masks; each k still has the
correct uniform-subset marginal distribution. Covariance between different
k values is not exported.

Switch views, select k/L values, or change axes without resampling:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py \
  --load-data PATH_TO_SAVED_JSON --x-axis L --error-counts 1 2 3 \
  --show-individual-n --difference-y-min 0 --difference-y-max 0.08
```

For a log-log gap plot with one curve per designated fixed error count:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --x-axis L --quantity gap --log-log --min-L 11 --error-counts 1 2 3 \
  --base-mode random --trials 100000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

This command runs new simulations for the selected L groups. To replot
existing results, replace `--numbers-file` and the simulation options with
`--load-data PATH_TO_SAVED_JSON`. `--log-log` requires `--quantity gap` and
`--x-axis L` or `t`; it applies logarithmic scales to both axes. A power law
`G(k,L) = A*L**(-beta)` appears as a straight line with slope `-beta`.

The script first computes the usual signed averages over every eligible
base and supplied N, then omits nonpositive plotted means and reports their
L/k values. It preserves their signs in the data, without taking absolute
values. Curves break at omitted points. A cutoff does not guarantee positive
gaps at every retained L. Filtering noisy estimates by sign can bias an
apparent scaling trend; this view does not automatically fit a power law.

Error bars use the original paired Monte Carlo uncertainty. A positive
estimate whose 95% interval reaches zero is marked by a hollow downward
triangle; its lower whisker is omitted and its upper whisker is retained.
Individual-N overlays also omit nonpositive markers while the averaged
curves retain every N's signed contribution. Entirely nonpositive curves
are reported and skipped; an entirely nonpositive selection gives a clear
error. Logarithmic gap-axis bounds must be strictly positive.

Gap-only views save per-L and per-N CSVs ending in `_vs_L_gap.csv` and
`_vs_L_gap_by_number.csv`, with `_gap_loglog` for logarithmic views and
`_vs_t_` for a phase-bit horizontal axis. The CSVs include all selected
signed estimates, errors and intervals, plus `plot_included`,
`plot_exclusion_reason`, and `lower_ci_nonpositive`. Plot files use distinct
names for linear and logarithmic views. Use `--difference-y-min/max` to set
the gap-only vertical limits.

At fixed t, the earlier independent-p model is the binomial mixture
`P_A(p) = sum_k binom(t,k) p^k (1-p)^(t-k) P_A[k]`. The single-error gap is
`G(1,L)=D_L/t`, where `D_L` is the full first-order cumulative loss
difference, using the same bases, N values, t and postprocessing. A fixed k
corresponds to a decreasing fraction `k/(2L+1)` as L grows under the default
precision convention.

To investigate scaling, use `--x-axis L --quantity scaling`, or use
`--x-axis t --quantity scaling` to plot against `t=2L+1`. The upper panel
shows the signed rescaled gap `D[k,L] = t*G(k,L)`, with a curve for each k;
the lower panel shows `D[k,L]/L`. The definition uses the actual QPE bit
count t, and the paired standard errors are multiplied by t and t/L,
respectively. The existing base/N averaging, filters and individual-N
overlays also apply. For example, replot saved results without sampling:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py \
  --load-data PATH_TO_SAVED_JSON --x-axis L --quantity scaling \
  --error-counts 1 2 3 4
```

For k=1, this D is exactly the first-order cumulative difference. For k>1,
it is a diagnostic rescaling of simultaneous-k-error recovery probabilities,
and does not represent a cumulative sum of single-error losses. Under the
default `t=2L+1`, `D[k,L]=o(L)` is equivalent to `G(k,L)->0`; finite-size
plots provide evidence about this condition, not a proof of an asymptotic
limit or eventual monotonicity. With a fixed `--bits T`, `D=o(L)` alone is
insufficient to conclude the gap vanishes, which is noted on the figure.
These conclusions concern the specified N ensemble and postprocessing.

Changing the horizontal axis from L to `t=2L+1` gives the same scaling
evidence under an affine change of coordinates. The normalized vertical
quantity remains `D[k,L]/L`; dividing D by t instead would reproduce the
original recovery gap G.

The scaling view also saves selected per-L (or per-N, if averaging is
disabled) and per-N CSV files ending in `_vs_L_scaling.csv` and
`_vs_L_scaling_by_number.csv` (or `_vs_t_...` for the t axis). They include the original gap and uncertainty,
`rescaled_gap`, `rescaled_gap_over_L`, and their errors and 95% intervals.
The original JSON is preserved. Use `--scaled-gap-y-min/max` for the upper
panel and `--normalized-gap-y-min/max` for the lower panel; these are aliases
for the existing upper/lower axis bounds.

### `plot_mean_log_order_vs_work_bits.py`

Computes the uniform coprime-base mean of `m=log2(r)` for each N, then gives
every supplied N at the same L equal weight. It fits `mean m = alpha*L+beta`
by least squares with equal weight per L, and plots both the means and fit
residuals. The five-moduli example covers every integer L from 6 through 16.
This is a classical order calculation; no QPE or noisy measurements are run.

```bash
python graphs/measurement_error/plot_mean_log_order_vs_work_bits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --base-mode all --show-individual-n
```

The default `--base-mode all` averages exactly over every base
`2 <= a <= N-2, gcd(a,N)=1`. To sample uniformly with replacement instead:

```bash
python graphs/measurement_error/plot_mean_log_order_vs_work_bits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --base-mode random --trials 100000 --seed 123 --show-individual-n
```

For this mean-order fitting script, the separate config
`graphs/config/mean_log_order_numbers_five_per_work_bits_to_30.json` extends
the same selection to five N values at every L from 6 through 30 (125 total).
It retains the updated L=6,...,16 entries and uses the same 10%, 30%, 50%,
70%, and 90% target positions throughout each bit range. For practical
runtimes at L=30, sample bases instead of enumerating all coprime bases:

```bash
python graphs/measurement_error/plot_mean_log_order_vs_work_bits.py \
  --numbers-file graphs/config/mean_log_order_numbers_five_per_work_bits_to_30.json \
  --base-mode random --trials 100000 --seed 123 --show-individual-n
```

`--trials` counts base draws per N and only applies in random mode. The
default `--order-filter all` matches the recovery comparison. To condition
on non-power-of-two orders, add `--order-filter non-power-of-two` and use
the cumulative-difference example config, whose entries all admit such orders.

The default is the real-valued `log2(r)`. Use `--m-definition ceil` to
study `ceil(log2(r))`, matching the m marker in the position-loss plots.
Add `--fit-through-origin` to fit `mean m=alpha*L` with beta fixed to zero.
The fit reports alpha, beta, centered R-squared, RMSE, and maximum absolute
residual; these describe the supplied finite set of moduli.

`--show-individual-n` overlays each N's base mean. In random mode, the
error bars show pointwise approximate 95% base-sampling uncertainty,
combined across N with equal N weights. Exact mode has no Monte Carlo
uncertainty. The exported between-N standard deviation describes the spread
of the supplied N means and is separate from Monte Carlo uncertainty.
Residual-panel bars show the mean's Monte Carlo uncertainty without
fit-parameter uncertainty. Axis bounds are `--y-min` and `--y-max`.

Outputs are a PNG, per-L CSV, `_by_number.csv`, and JSON including the fit,
input numbers, definition of m, base filter, and sampling seeds. Use
`--output`, `--data-output`, `--number-data-output`, and `--metadata-output`
to set paths; default filenames use a short settings hash.
Each per-N progress message includes elapsed time. The terminal also prints
the calculation time after fitting and total elapsed time after saving and
plotting. The existing JSON `time_taken_seconds` records pre-plot elapsed time.

### `plot_cumulative_difference_vs_work_bits.py`

Plots the cumulative Kitaev-minus-standard loss at a designated cutoff,
averaged first over eligible coprime bases of each N and then equally over
the supplied moduli sharing the same work-register size L. In symbols,
`D_L = (1/K_L) sum_(N in group L) E_base[C_Kit(n_L;t_L)-C_std(n_L;t_L)]`.
Every N has equal weight within its L group, regardless of its number of bases.

```bash
python graphs/measurement_error/plot_cumulative_difference_vs_work_bits.py \
  --numbers-file graphs/config/cumulative_difference_numbers_five_per_work_bits_example.json \
  --base-mode random --trials 10000 --seed 123 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The new example JSON has five distinct odd semiprimes for every
`L` from 6 through 16, with the same flat `{"numbers": [...]}` format as the
other number sweeps. Its own N selection ensures every entry admits
non-power-of-two orders and is compatible with the default filter.
Other JSON files may have any positive number of moduli per L. Entries
must be distinct odd composite non-perfect-powers.

The cumulative cutoff n and the QPE precision t are separate settings:

- By default, `n_L=t_L=2L+1`. The plotted value is then the difference
  between the full initial recovery-loss coefficients at that precision.
- `--extra-bits K` uses `t_L=2L+1+K`, while retaining `n_L=2L+1`.
- `--bits T` uses the same QPE precision T for every N, while retaining
  `n_L=2L+1`. It cannot be combined with `--extra-bits`.
- `--cumulative-limit N_MAX` instead uses that same fixed cutoff for every
  modulus. The script rejects a cutoff larger than the QPE precision.

For example, append `--extra-bits 10` to study the first `2L+1` readout
positions of longer QPE circuits. With n<t, this is a prefix of the loss
coefficient for the full t-bit circuit, rather than a shorter-circuit run.

`--base-mode random` (default) uses the requested total paired trials per N
and position. `--base-mode all` averages every eligible base with equal
weight; in Monte Carlo mode, trials are per base, N and position, with
same-order reuse as in the position plot. The default order filter remains
`non-power-of-two`; use `--order-filter all` to include power-of-two orders.
For small t, `--base-mode all --method exact` includes all bases and all
measurement outcomes; omit sampling options. Exact mode checks the outcome
cap for every N before beginning. Monte Carlo is the default for this sweep.

All usual Ekerå B, c and M parameters are supported. Without an explicit M,
the order bound is M=L separately for each N. An explicit M must bound all
orders in every selected base population; this is checked before simulation.
Each N receives an independent random stream keyed by its value and the
saved root seed, so changing input order does not change an N's estimate.

The error bars show pointwise approximate 95% Monte Carlo uncertainty
conditional on the chosen moduli: `SE_L = sqrt(sum_N SE_N^2)/K_L`.
The per-N standard errors retain paired covariance between algorithms and
between bit positions. The summary separately records the observed
between-N sample standard deviation; error bars do not assert population
uncertainty over untested moduli. Use `--show-individual-n` to overlay each
modulus's base-averaged value.

Axis bounds are `--difference-y-min/max` (aliases `--y-min/max`). Output
consists of a PNG, an L-average CSV, a `_by_number.csv` with every N's
precision, cutoff, cumulative values and uncertainty, and JSON with compact
per-N/order audit data and seeds. Default names start
`cumulative_difference_vs_work_bits_` and include a settings digest. Override
paths using `--output`, `--data-output`, `--number-data-output`, and
`--metadata-output`.

### `plot_phase_estimation_distribution.py`

Plots the empirical Kitaev phase-estimation bit-string distribution for one
fixed `(N, a)`.

- Required: `N`, `--a`
- Defaults: `--bits` = `2 * ceil(log2(N)) + 1`, `--trials 1000`,
  `--seed` = random, measurement bit-flip error disabled
- Other options: `--output`, `--y-max`, `--y-format`,
  `--measurement-bitflip-error [P]`

### `plot_one_shot_success_vs_bits.py`

Plots Kitaev one-shot factorization success as the number of phase-estimation
bits varies.

- Required: `N`
- Defaults: `--a` omitted, meaning each trial samples a fresh random coprime
  base; `--min-bits 1`; `--max-bits` = `2 * ceil(log2(N)) + 1`;
  `--trials-per-bits 100`; `--seed` = random
- Other options: `--output`, `--measurement-bitflip-error [P]`

### `plot_one_shot_success_vs_attempts.py`

Plots one-shot factorization success as the allowed number of independent
top-level Shor attempts varies. It can overlay Kitaev and standard Shor curves:

```bash
python graphs/measurement_error/plot_one_shot_success_vs_attempts.py 21 --algorithm kitaev standard
```

- Required: `N`
- Defaults: `--algorithm kitaev`, `--standard-backend statevector`,
  `--analytic-window 100`, `--min-attempts 1`, `--max-attempts 10`,
  `--trials-per-attempt-count 100`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--seed` = random
- Other options: `--output`, `--measurement-bitflip-error [P]`
- `--algorithm` accepts one or more of `kitaev`, `standard`
- `--standard-backend analytic` avoids allocating the full standard-Shor
  state vector by sampling standard-QPE measurement outcomes from the
  classically computed order. This is useful for large control-register counts
  and measurement-error studies.

### `plot_order_recovery_success_vs_order.py`

Plots one-shot order-recovery success versus the true multiplicative order `r`.
In random mode, the script samples odd composite non-perfect-power moduli `N`
and random coprime bases `a`. For controlled experiments, use
`--instances-file` to supply one representative `(N, a)` pair per order. In both
modes, the script computes the true order classically for binning and then runs
one-shot Kitaev and/or standard Shor order finding.

```bash
python graphs/measurement_error/plot_order_recovery_success_vs_order.py --algorithm kitaev standard --standard-backend analytic --bits 29
```

- Required: none
- Defaults: `--algorithm kitaev`, `--bits 11`, `--num-instances 50`,
  `--trials-per-instance 100`, `--min-N 9`, `--max-N` = largest modulus
  satisfying `2 * ceil(log2(N)) + 1 <= --bits`, `--standard-backend statevector`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--measurement-bitflip-error [P]`, `--min-order`,
  `--max-order`, `--instances-file`, `--error-probabilities`, `--log-x`
- `--algorithm` accepts one or more of `kitaev`, `standard`
- `--error-probabilities` overlays independent per-bit measurement flip
  probabilities in one figure. Include `0` for the clean curve. It is mutually
  exclusive with `--measurement-bitflip-error`.
- When multiple probabilities are plotted, color identifies measurement error
  probability. Standard Shor uses a lighter shade of the same probability color,
  while marker/line style identifies the algorithm. A combined legend box is
  placed in the right margin of the figure.
- The x-axis bins by exact true order `r`; all sampled `(N, a)` instances with
  the same `r` contribute to that order's success probability
- Success means one-shot continued-fraction post-processing recovers exactly
  the true order `r`, not merely factors of `N`
- `--bits` is fixed globally, so measurement-error comparisons use the same
  number of measured phase bits for every sampled instance and algorithm
- `--instances-file` accepts JSON, either as a bare list or as an object with an
  `"instances"` list. Each entry needs integer `N` and `a` fields. Optional `r`
  or `order` fields are verified against the computed true order.
- In file mode, the script requires at most one representative pair per true
  order. `--num-instances`, `--min-N`, and `--max-N` only control random mode.
- `--standard-backend analytic` is recommended for larger `--bits`; the
  statevector backend has a safety guard to avoid accidental huge allocations
- When `--standard-backend analytic` is used for standard Shor, the data summary
  reports how much exact standard-QPE probability mass is captured by the
  finite `--analytic-window` for each tested order

### `plot_cf_bound_order_recovery_vs_order.py`

Plots continued-fraction sufficient-bound diagnostics versus true order `r`
for configured representative `(N, a)` pairs. The script generates one figure
per selected measurement bit-flip probability and writes one combined text
summary. It is meant to show whether recovery is happening because the measured
phase remains inside the standard CF guarantee, or because continued-fraction
post-processing still succeeds outside that sufficient bound.

```bash
python graphs/measurement_error/plot_cf_bound_order_recovery_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --error-probabilities 0 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, single-probability
  fallback `--p 0.1`, `--trials-per-instance 100`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--overlay-error-probabilities`, `--log-x`
- `--p P` generates one plot. `--error-probabilities P ...` generates one plot
  per probability and is mutually exclusive with `--p`.
- `--overlay-error-probabilities` also generates four extra plots, one for
  each diagnostic quantity, with all selected measurement probabilities
  overlaid in the same figure.
- The plotted events are:
  `A = 2*r^2*min_s distance_mod_1(y/2^t, s/r) <= 1`,
  `B = recovered_order == r`, `B and not A`, and `B | not A`
- `Pr(B)` is the same one-shot true-order recovery probability plotted by
  `plot_order_recovery_success_vs_order.py`
- In the default one-plot-per-probability figures, color identifies the
  diagnostic quantity. In the optional quantity-overlay figures, color
  identifies measurement error probability. Standard Shor uses a lighter shade
  of the same color, while marker/line style identifies the algorithm.
- With multiple probabilities and a custom `--output`, the probability token is
  appended to the output stem so each figure has a separate file.
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_order_recovery_loss_vs_order.py`

Plots how much measurement bit-flip noise reduces one-shot true-order recovery
for configured representative `(N, a)` pairs. For each selected algorithm and
instance, the script estimates a clean recovery probability once, then estimates
noisy recovery probabilities for each requested measurement bit-flip
probability. The plotted value is:

```text
clean recovery probability - noisy recovery probability
```

```bash
python graphs/measurement_error/plot_order_recovery_loss_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29
```

- Required: `--instances-file`
- Defaults: `--algorithm kitaev`, `--bits 11`, `--error-probabilities 0.001 0.01 0.05 0.1`,
  `--trials-per-instance 100`, `--standard-backend statevector`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`, `--log-x`
- `--instances-file` uses the same JSON format as
  `plot_order_recovery_success_vs_order.py`
- `--error-probabilities` are independent per-bit measurement flip probabilities
- Color identifies measurement error probability. Standard Shor uses a lighter
  shade of the same probability color, while marker/line style identifies the
  algorithm. A combined legend box is placed in the right margin of the figure.
- Negative loss values can occur from finite-trial sampling noise
- For standard Shor with larger `--bits`, use `--standard-backend analytic`
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_phase_hamming_distance_vs_order.py`

Plots average clean/noisy phase-estimation Hamming distance versus true order
`r` for configured representative `(N, a)` pairs. This is intended to compare
measurement-bitflip propagation in Kitaev versus standard Shor before
continued-fraction post-processing.

```bash
python graphs/measurement_error/plot_phase_hamming_distance_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 29 --error-probabilities 0.01 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, single-probability
  fallback `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend analytic`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--normalized`, `--log-x`
- `--p P` plots one measurement error probability. `--error-probabilities`
  overlays multiple independent per-bit measurement flip probabilities in one
  figure and is mutually exclusive with `--p`.
- When multiple probabilities are plotted, color identifies measurement error
  probability. Standard Shor uses a lighter shade of the same probability color,
  while marker/line style identifies the algorithm. A combined legend box is
  placed in the right margin of the figure.
- Kitaev noisy trials store flipped measurement bits, so later feed-forward
  phases can change; standard noisy trials flip only the final measured bit
  string
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_phase_decimal_distance_vs_order.py`

Plots average circular decimal distance between clean and noisy phase estimates
versus true order `r` for the same configured instance format. For adaptive
Kitaev feedback this is a paired-trajectory diagnostic rather than a canonical
distance to the unerrored phase.

```bash
python graphs/measurement_error/plot_phase_decimal_distance_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 29 --error-probabilities 0.01 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, single-probability
  fallback `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend analytic`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--classical-error-correction`, `--log-x`,
  `--include-half-inverse-order-reference`
- `--p P` plots one measurement error probability. `--error-probabilities`
  overlays multiple independent per-bit measurement flip probabilities in one
  figure and is mutually exclusive with `--p`.
- When multiple probabilities are plotted, color identifies measurement error
  probability. Standard Shor uses a lighter shade of the same probability color,
  while marker/line style identifies the algorithm. A combined legend box is
  placed in the right margin of the figure.
- Decimal distance is `min(|x-y|, 1-|x-y|)` after converting the clean and
  noisy bit strings to binary phase fractions
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_nearest_peak_decimal_distance_vs_order.py`

Plots the average circular distance from each phase-estimation bit string to
its own nearest exact order eigenphase. Without classical correction, each
selected measurement error probability overlays:

```text
Kitaev:       d(b, s/r)
Kitaev:       d(tilde b, s'/r)
standard:     d(b, s/r)
standard:     d(tilde b, s'/r)
```

Here `s/r` is the nearest exact order eigenphase to the clean bit string `b`,
and `s'/r` is the nearest exact order eigenphase to the noisy bit string
`tilde b`.

```bash
python graphs/measurement_error/plot_nearest_peak_decimal_distance_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --error-probabilities 0.01 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, single-probability
  fallback `--p 0.1`, `--trials-per-instance 100`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--classical-error-correction`, `--log-x`
- `--p P` generates one plot. `--error-probabilities P ...` generates one plot
  per probability and is mutually exclusive with `--p`.
- The plotted distance is `min_s distance_mod_1(y/2^t, s/r)`, evaluated
  separately for the clean and noisy bit strings.
- With `--classical-error-correction`, the figure is corrected-only: it plots
  `d(b_ec, s_ec/r)` for Kitaev and standard Shor, where `b_ec` is the noisy bit
  string or one of its one-bit-flip candidates with the smallest distance to
  its own nearest exact order eigenphase. The noisy bit string wins ties.
- Each figure includes the continued-fraction sufficient bound `1/(2r^2)`.
  Add `--include-half-inverse-order-reference` to also plot the solid
  half-inverse-order reference `1/(2r)`. In the vs-order plot, reference curves
  are truncated to the distance-derived y-axis so they do not flatten the
  measured curves.
- This avoids interpreting noisy adaptive Kitaev bits as bitwise errors against
  one arbitrary clean string.
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_nearest_peak_decimal_distance_vs_error_probability.py`

For one fixed input number `N` and coprime base `a`, plots the same nearest-peak
distance diagnostic against measurement bit-flip probability `p`. The
continued-fraction sufficient bound `1/(2r^2)` is plotted as a horizontal
reference line. Add `--include-half-inverse-order-reference` to also plot a
solid horizontal `1/(2r)` reference. Without classical correction, the plot
contains clean/noisy distance curves.

```bash
python graphs/measurement_error/plot_nearest_peak_decimal_distance_vs_error_probability.py 21 --a 11 --algorithm kitaev standard --standard-backend analytic --bits 11 --min-p 0 --max-p 0.2 --num-points 11 --trials 100
```

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 100`, `--min-p 0`, `--max-p 1`,
  `--num-points 11`, `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--classical-error-correction`, `--log-p-grid`,
  `--include-half-inverse-order-reference`
- `--log-p-grid` uses logarithmic spacing and requires `--min-p > 0`
- The plotted clean/noisy distances are measured to their own nearest exact
  order eigenphases, as in
  `plot_nearest_peak_decimal_distance_vs_order.py`
- With `--classical-error-correction`, the plot is corrected-only, using the
  same one-bit minimum-distance diagnostic.

### `plot_noisy_cf_membership_bar.py`

For one fixed input number `N`, coprime base `a`, and measurement bit-flip
probability `p`, plots the empirical proportions of noisy outputs `tilde b`
inside and outside the continued-fraction sufficient set:

```text
S = {tilde b : d(tilde b, s'/r) <= 1/(2r^2), where s'/r is nearest to tilde b}
```

The chart has two membership bars, `S^c` and `S`, with Kitaev and standard Shor
overlaid side by side.

```bash
python graphs/measurement_error/plot_noisy_cf_membership_bar.py 21 --a 11 --p 0.05 --algorithm kitaev standard --standard-backend analytic --bits 11 --trials 1000 --seed 123
```

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--p 0.1`, `--trials 1000`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--classical-error-correction`
- The plotted quantity is computed only from the noisy bit string `tilde b`; the
  clean paired bit string is not used for membership.
- With `--classical-error-correction`, additional corrected bars are plotted.
  They use the noisy string or one of its one-bit-flip candidates, whichever has
  the smallest distance to its own nearest exact order eigenphase. The noisy bit
  string wins ties.

### `plot_noisy_cf_membership_vs_order.py`

Plots the empirical outside-CF membership probability `Pr(tilde b in S^c)`
versus true order `r` for a configured instance file. This is useful for
checking whether a forced measurement-error window pushes outputs across the CF
threshold as the order scale changes.

```bash
python graphs/measurement_error/plot_noisy_cf_membership_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --p 0.01 --reference-curves mp 2mp --include-safe-tail-propagation-reference --trials-per-instance 100 --seed 123
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend analytic`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--single-measurement-bitflip-range`,
  `--classical-error-correction`, `--reference-curves`,
  `--include-safe-tail-propagation-reference`, `--log-x`
- `--single-measurement-bitflip-range` accepts one or more choices from `all`,
  `leading`, `dangerous`, and `safe-tail`. For `r = 2^m`, these correspond to
  phase-bit ranges `1..t`, `1..m`, `m+1..2m`, and `2m+1..t` respectively. For
  general `r`, the script uses `m = ceil(log2(r))`. Multiple choices, for
  example `leading dangerous`, mean one bit is sampled uniformly from the union
  of those ranges.
- With `--classical-error-correction`, corrected-min curves are overlaid using
  the same one-bit minimum-distance diagnostic as the distance plots.
- `--reference-curves mp 2mp` overlays `1 - exp(-mp)` and/or
  `1 - exp(-2mp)`, where `m = ceil(log2(r))` and `p` is the value passed with
  `--p`. In forced single-bitflip range mode, `--p` is used for these
  references, while the sampled data still uses exactly one forced bitflip.
- `--include-safe-tail-propagation-reference` additionally overlays
  Kitaev-specific references
  `1 - exp(-alpha*m*p - p*(t-2m)*rho_tail)`, with `alpha` selected by
  `--reference-curves`. The main plotted data can remain the independent-`p`
  `Pr(S^c)` curve; the script estimates `rho_tail` internally from auxiliary
  Kitaev safe-tail one-bitflip runs for each order and correction series.

### `plot_cf_membership_difference_heatmap.py`

Plots a three-panel `(r, p)` comparison of
`Delta P_S = Pr_std(tilde b in S) - Pr_Kitaev(tilde b in S)`: the simulated
difference, the report's semi-analytic safe-tail model, and the
simulation-minus-model residual.

```bash
python graphs/measurement_error/plot_cf_membership_difference_heatmap.py --instances-file graphs/config/order_recovery_instances_3.json --standard-backend eigenphase --bits 29 --min-p 0 --max-p 0.1 --num-points 21 --trials-per-cell 1000 --safe-tail-trials-per-order 1000 --seed 123
```

- `--num-points` includes both `--min-p` and `--max-p`; `--log-p-grid` uses
  logarithmic spacing and requires a positive lower bound.
- For each order, the script estimates
  `rho_tail(r) = Pr_Kitaev(S^c | one uniform safe-tail flip)` from an
  auxiliary forced-flip run. `--safe-tail-trials-per-order` (alias
  `--rho-trials-per-order`) controls its sample count and defaults to `1000`.
- With `m = ceil(log2(r))`, `q(r) = m` for `r = 2^m` and `q(r) = 2m`
  otherwise. The semi-analytic panel uses
  `Delta P_S = exp(-q(r)*p) * [1 - exp(-p*(t-2m)*rho_tail(r))]`, matching
  equations (44), (47), and (48) of the report.
- The simulated and semi-analytic panels share one symmetric diverging color
  scale. The residual has its own symmetric scale to reveal smaller
  discrepancies.
- The text summary records every `rho_tail(r)` estimate and each heatmap cell's
  independent-binomial standard error, prediction, residual, and residual
  divided by the standard error.
- Defaults: `--min-p 0`, `--max-p 0.1`, `--num-points 11`,
  `--trials-per-cell 100`, `--safe-tail-trials-per-order 1000`,
  `--standard-backend analytic`, and `--bits 29`.
- The default `--kitaev-backend eigenphase` samples the exact semiclassical
  inverse-QFT process at a uniformly sampled eigenphase `s/r`. Measurement
  flips immediately enter later adaptive feedback, including in the
  forced-safe-tail auxiliary run, but no work-register state is evolved. Use
  `--kitaev-backend statevector` for slower spot checks.
- `--standard-backend eigenphase` samples the same full clean standard-QPE
  distribution in `O(t)` time, then applies measurement flips only to the
  completed control-register bit string. It has no sampling window. The
  distribution/statevector equivalence checks are tests, not runtime work.
- Exhaustive analytic-window captured-mass diagnostics are opt-in through
  `--analytic-window-diagnostics`, since they can be slow for large orders.
- Other options: `--log-r`, `--analytic-window`, `--output`,
  `--summary-output`.

### `plot_order_recovery_success_difference_heatmap.py`

Plots three empirical `(r, p)` heatmaps for exact-order recovery: standard
Shor success probability, Kitaev success probability, and
`Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r)`.

```bash
python graphs/measurement_error/plot_order_recovery_success_difference_heatmap.py --instances-file graphs/config/order_recovery_instances_3.json --standard-backend eigenphase --kitaev-backend eigenphase --bits 29 --min-p 0 --max-p 0.1 --num-points 21 --trials-per-cell 1000 --postprocess one_shot ekera --ekera-frequency-bound 10 --ekera-smoothness-multiplier 10 --seed 123
```

- `--postprocess` accepts `one_shot`, `ekera`, or both. When both are selected,
  they are evaluated on the same sampled phase-bit strings and the script
  writes one figure and text summary per postprocessor.
- Ekerå parameters are controlled by `--ekera-frequency-bound B`,
  `--ekera-smoothness-multiplier C`, and the optional common
  `--ekera-order-bit-bound M`. An explicit common `M` must satisfy
  `2^M > r` for every `true_order` in the input file; it need not bound `N`.
  Without this option, `M` is derived conservatively from each instance's `N`.
- The default Kitaev backend is `eigenphase`; `statevector` remains available
  for smaller spot checks. Standard Shor supports `eigenphase`, `analytic`,
  and `statevector`. Its `eigenphase` backend samples the full ideal QPE
  distribution without a local-window truncation.
- The text summary records both success counts, both probabilities, their
  difference, its independent-binomial standard error, and `Delta P_R/SE` for
  every cell.
- This script deliberately does not multiply CF-membership probabilities by
  `phi(r)/r` for Ekerå. Ekerå's order completion can recover the exact order
  from non-coprime phase numerators, so that one-shot formula is not its
  success model.

### `plot_base_averaged_order_recovery_difference_vs_error_probability.py`

For one fixed composite `N`, plots the base-averaged exact-order recovery
probabilities of standard and Kitaev Shor and their difference
`Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r)` against independent
measurement bit-flip probability. The upper panel retains both absolute
probabilities, while the lower panel includes a paired 95% Monte Carlo
interval for the difference.

Exhaust every eligible coprime base with equal weight:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_difference_vs_error_probability.py 15 --base-mode all --trials-per-base 1000 --min-p 0 --max-p 0.3 --num-points 31 --standard-backend eigenphase --kitaev-backend eigenphase --postprocess one_shot --seed 123
```

Instead sample one uniform eligible base on every paired trial, evaluating
both postprocessors on the same phase-bit samples:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_difference_vs_error_probability.py 15 --base-mode random --trials 10000 --min-p 0 --max-p 0.3 --num-points 31 --postprocess one_shot ekera --ekera-frequency-bound 3 --ekera-smoothness-multiplier 3 --seed 123
```

- Eligible bases satisfy `2 <= a <= N-2` and `gcd(a,N)=1`; the plot conditions
  on reaching order finding, rather than including bases that reveal a factor
  immediately by a gcd.
- Even composites are accepted for this order-finding diagnostic, although a
  top-level factoring implementation would detect their factor `2` before
  invoking quantum order finding.
- `--base-mode all` gives each eligible base exactly `--trials-per-base` trials
  at every `p`, so the aggregate is the equal-weight finite-base average.
  `--base-mode random` uses `--trials-per-probability` (alias `--trials`) total
  paired trials at every `p`, sampling the base uniformly on each trial. Both
  modes therefore estimate the same uniform-over-base quantity.
- A paired trial uses the same selected base for standard and Kitaev, with
  independent quantum samples and measurement-error masks. In random mode,
  the confidence interval includes base-selection randomness; in all mode it
  conditions on the complete base set and combines within-base Monte Carlo
  variance.
- Success means recovery of the exact true multiplicative order, not merely
  successful factor extraction. `--postprocess` accepts `one_shot`, `ekera`,
  or both, with one figure and summary produced per selected mode.
- Both algorithms default to their `eigenphase` backends. Standard measurement
  flips are applied to its completed output string; Kitaev flips immediately
  enter later adaptive feedback.
- `--success-y-max Y` (also `--y-max Y`) sets the upper limit of the absolute
  success-probability panel. `--difference-y-max D` alone sets the lower panel
  to the symmetric range `[-D,D]`. Add `--difference-y-min L` to use the
  asymmetric range `[L,D]`; otherwise the range is chosen automatically.

### `plot_base_averaged_order_recovery_difference_heatmap_by_number.py`

Plots three base-averaged exact-order-recovery heatmaps with input number `N`
on the categorical x-axis and independent measurement bit-flip probability
`p` on the y-axis: standard success, Kitaev success, and
`Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r)`.

The required JSON input is an object whose list is explicitly named
`"numbers"`; the input order is retained on the x-axis:

```json
{
  "numbers": [15, 21, 33, 55, 143, 4353]
}
```

For a fixed trial budget per `(N,p)` cell with a uniformly sampled coprime
base on every paired trial:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_difference_heatmap_by_number.py --numbers-file graphs/config/numbers.json --base-mode random --trials 10000 --min-p 0 --max-p 0.3 --num-points 31 --postprocess one_shot --seed 123
```

To exhaust all eligible bases with the same number of trials per base:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_difference_heatmap_by_number.py --numbers-file graphs/config/numbers.json --base-mode all --trials-per-base 10 --min-p 0 --max-p 0.3 --num-points 31 --postprocess one_shot ekera --ekera-frequency-bound 3 --ekera-smoothness-multiplier 3 --seed 123
```

- The default phase-bit count is selected separately for every input as
  `t(N)=2*ceil(log2(N))+1`. `--bits T` instead enforces one common `T` across
  the complete heatmap.
- Both odd and even composites are accepted. For even `N`, this is a
  conditioned order-finding diagnostic; a top-level Shor factoring workflow
  would return the factor `2` without running the quantum subroutine.
- Base modes, eligible-base definitions, paired sampling, postprocessing, and
  eigenphase backend defaults match the fixed-`N` curve script. Random mode is
  recommended when the list contains numbers with many coprime bases.
- `--difference-color-max D` fixes the diverging difference scale to
  `[-D,D]`; by default the script spans the largest observed absolute
  difference.
- The combined text summary records each `N`'s phase-bit count and eligible
  base count, plus probabilities, success counts, paired standard errors, and
  95% Monte Carlo intervals for every `(N,p)` cell.

### `plot_base_averaged_order_recovery_vs_work_bits_or_number.py`

At one fixed independent measurement bit-flip probability `p`, plots the
base-averaged standard and Kitaev exact-order-recovery probabilities and their
difference. One script supports two controlled input designs:

- `--x-axis L` requires exactly one supplied `N` per distinct minimal
  work-register size `L=ceil(log2(N))`, then plots against `L`. The upper edge
  of the figure labels which `N` was used at every `L`.
- `--x-axis N` requires every supplied `N` to have the same `L`, then plots
  against `N`. This exposes within-register-size variation between moduli.

Both modes use a JSON object containing a `"numbers"` list. Example files are
provided at `graphs/config/order_recovery_numbers_by_work_bits_example.json`
and `graphs/config/order_recovery_numbers_same_work_bits_example.json`.

Plot one odd semiprime at each `L=4,...,20`:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_work_bits_or_number.py --numbers-file graphs/config/order_recovery_numbers_by_work_bits_example.json --x-axis L --p 0.1 --base-mode random --trials 10000 --postprocess one_shot --seed 123
```

Compare several odd semiprimes that all have `L=7`:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_work_bits_or_number.py --numbers-file graphs/config/order_recovery_numbers_same_work_bits_example.json --x-axis N --p 0.1 --base-mode all --trials-per-base 100 --postprocess one_shot ekera --seed 123
```

Instead summarize the largest observed standard-over-Kitaev difference for
each input across a common measurement-error grid:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_work_bits_or_number.py --numbers-file graphs/config/order_recovery_numbers_by_work_bits_example.json --x-axis L --maximize-over-p --min-p 0 --max-p 0.2 --num-points 21 --base-mode random --trials 10000 --postprocess one_shot --seed 123
```

In this mode, each plotted point is
`max_p [Pr_std(recover r)-Pr_Kitaev(recover r)]` over the supplied finite grid.
The maximizing `p*` is printed beside the point. The upper panel shows both
absolute probabilities at that same selected `p*`, and the text summary keeps
every underlying `(N,p)` grid cell.

To average equally over several moduli at every `L`, supply a flat `"numbers"`
list containing repeated `L` groups and add `--average-n-within-L`:

```bash
python graphs/measurement_error/plot_base_averaged_order_recovery_vs_work_bits_or_number.py --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json --x-axis L --average-n-within-L --maximize-over-p --min-p 0 --max-p 0.1 --num-points 21 --base-mode random --trials 10000 --postprocess one_shot --seed 123
```

For each `(N,p)`, the script first averages uniformly over that `N`'s eligible
bases. It then gives every supplied `N` at the same `L` equal weight. In peak
mode, it maximizes this `L`-level mean difference over `p`, so all five moduli
in a group share the plotted `p*(L)`. The example contains five distinct odd
semiprimes at every integer `L` from 6 through 16.

The recovery example selects the nearest unused odd distinct-prime semiprime
to the 10%, 30%, 50%, 70%, and 90% positions in each interval
`[2**(L-1), 2**L)`, breaking ties toward smaller N. The same deterministic
rule applies at every L; small-L choices are limited by available semiprimes.
For example, L=10 uses `[565, 667, 767, 871, 973]`. This spreads the examples
through each range without claiming uniform random sampling of moduli.

Add `--show-individual-n` together with `--average-n-within-L` to overlay
each N's base-averaged result on both panels. In peak mode, these individual
points use the group's selected `p*(L)`, so their equal mean is the plotted
group value. The overlay legends appear outside the plotting area.

Automatic output filenames are shortened with a settings hash when needed
to stay within filesystem limits. The numerical summary is saved before
rendering the figure. Use `--output` and `--summary-output` to choose paths.

- The default phase-register size is `t(N)=2*ceil(log2(N))+1`. Thus the `L`
  sweep studies the standard Shor scaling where both problem size and phase
  precision increase. Supply `--bits T` to keep phase precision fixed instead.
- `all` and `random` base modes have the same meanings as in the fixed-`N`
  curves. Standard and Kitaev default to their fast eigenphase backends, and
  both receive the same selected base in each paired trial.
- In random mode, bases are sampled uniformly by rejection without enumerating
  the full coprime set. Exact orders are obtained from a cached,
  factorization-assisted modular-order oracle, keeping the examples through
  `L=20` practical. All mode still intentionally enumerates every base and is
  not recommended for the largest entries.
- With eigenphase backends, `L` is a problem-size label derived from `N`; no
  work-register state is evolved. Consequently this plot does not represent
  padding a fixed modulus with additional unused work qubits.
- `--success-y-max`, `--difference-y-min`, and `--difference-y-max` control the
  two panel ranges. The text summary records every point's counts, paired
  standard error, and 95% Monte Carlo interval.
- A peak-over-grid estimate depends on the chosen range and resolution. Since
  it maximizes noisy Monte Carlo estimates, its displayed pointwise interval
  does not correct for upward selection bias; use enough trials and inspect
  the full grid in the summary before interpreting a trend.
- The confidence band for `--average-n-within-L` conditions on the supplied
  finite set of moduli and combines their Monte Carlo variances. The summary
  separately reports the between-`N` standard deviation of `Delta P_R`; the
  band does not treat the five selected moduli as a random population sample.

### `plot_noisy_order_recovery_success_vs_order.py`

Uses the same inputs as `plot_noisy_cf_membership_vs_order.py`, but plots the
empirical one-shot probability of recovering the exact true order. Optional
analytic references convert the CF-complement model according to
`(1 - Pr(S^c)) * phi(r) / r`.

```bash
python graphs/measurement_error/plot_noisy_order_recovery_success_vs_order.py --instances-file graphs/config/order_recovery_instances_3.json --algorithm kitaev standard --standard-backend analytic --bits 29 --p 0.1 --reference-curves mp 2mp --include-safe-tail-propagation-reference --trials-per-instance 1000 --seed 123
```

- The Kitaev and standard-Shor marker curves are measured by applying one-shot
  continued-fraction post-processing and checking whether it returns the exact
  true order.
- `--reference-curves mp 2mp` plots `exp(-mp) * phi(r) / r` and
  `exp(-2mp) * phi(r) / r`. The optional safe-tail propagation references are
  transformed by the same `(1 - Pr(S^c)) * phi(r) / r` rule.
- The figure and its text summary are written to the usual `figures/` and
  `data/` directories unless `--output` overrides the figure path.

### `plot_noisy_cf_complement_fill.py`

For one fixed input number `N`, coprime base `a`, and measurement bit-flip
probability `p`, measures how broadly noisy outputs fill the complement of the
continued-fraction sufficient set. The plotted quantity is:

```text
|unique noisy bitstrings observed in S^c| / |S^c|
```

This is a coverage/occupancy diagnostic, not a probability. It is useful for
checking whether Kitaev feedback error propagation spreads outside-CF outputs
across many possible bitstrings or concentrates them on a small subset.

```bash
python graphs/measurement_error/plot_noisy_cf_complement_fill.py 21 --a 11 --p 0.1 --algorithm kitaev standard --standard-backend analytic --bits 11 --trials 1000 --seed 123
```

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--p 0.1`, `--trials 1000`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--cache-dir`, `--rebuild-cache`,
  `--max-cache-bitstrings`, `--classical-error-correction`,
  `--single-measurement-bitflip`, `--single-measurement-bitflip-range`
- With `--single-measurement-bitflip`, each trial uses exactly one uniformly
  random measurement readout bit flip instead of independent per-bit flips from
  `--p`. For standard Shor this means one final control-register bit is flipped;
  for Kitaev, the one readout error occurs during the adaptive sequence and can
  propagate into later reported phase bits through feedback.
- `--single-measurement-bitflip-range` restricts the forced one-flip mode to
  one or more of `all`, `leading`, `dangerous`, or `safe-tail`, with the same
  range convention as `plot_noisy_cf_membership_vs_order.py`.
- The S/S^c membership universe is cached as a packed bitset under
  `graphs/cache/cf_membership/`, keyed by the true order `r`, phase-bit count
  `t`, and cache version.
- Building the cache enumerates all `2^t` bitstrings. The default guard refuses
  to build caches larger than 5,000,000 bitstrings; use
  `--max-cache-bitstrings 0` only when you intentionally want to disable that
  guard.
- The data summary also reports `Pr(S^c)`, the trial probability of landing
  outside S, so the coverage fraction can be interpreted alongside the amount
  of outside-CF probability mass.
- With `--classical-error-correction`, additional corrected bars are plotted
  using the same one-bit minimum-distance diagnostic as the distance plots.

### `plot_noisy_cf_complement_fill_vs_trials.py`

For one fixed input number `N`, coprime base `a`, and measurement bit-flip
probability `p`, plots the fraction of `S^c` uniquely hit as the number of
trials per algorithm changes. Each requested trial count is estimated with an
independent run for each algorithm, so the plotted curves are not forced to be
monotone.

```bash
python graphs/measurement_error/plot_noisy_cf_complement_fill_vs_trials.py 21 --a 11 --p 0.1 --algorithm kitaev standard --standard-backend analytic --bits 11 --trial-counts 10 20 50 100 200 500 1000 --seed 123 --log-x
```

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--p 0.1`,
  `--trial-counts 10 20 50 100 200 500 1000`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`,
  `--max-cache-bitstrings 5000000`, `--seed` = random
- Other options: `--output`, `--cache-dir`, `--rebuild-cache`,
  `--max-cache-bitstrings`, `--classical-error-correction`,
  `--single-measurement-bitflip`, `--single-measurement-bitflip-range`,
  `--log-x`
- This script uses the same exhaustive packed-bitset cache as
  `plot_noisy_cf_complement_fill.py`: it explicitly determines membership for
  all `2^t` bitstrings when the cache is first built.
- For large bit counts such as `t = 29`, the default guard will refuse to build
  the cache unless `--max-cache-bitstrings` is increased or set to `0`.
- The plotted quantity is coverage,
  `|unique noisy bitstrings observed in S^c| / |S^c|`, not probability mass.
  The text summary also reports `Pr(S^c)` for each trial count.
- With `--single-measurement-bitflip`, each independent run uses exactly one
  uniformly random measurement readout bit flip per trial. This is the mode to
  compare the standard support bound against Kitaev feedback propagation.
- `--single-measurement-bitflip-range` restricts that one-flip mode to one or
  more of `all`, `leading`, `dangerous`, or `safe-tail`.
- With `--classical-error-correction`, additional corrected coverage curves are
  plotted using the same one-bit minimum-distance diagnostic as the distance
  plots.

### `plot_eigenphase_peak_diagnostics_vs_order.py`

Plots clean/noisy nearest-eigenphase diagnostics versus true order `r` for
configured representative `(N, a)` pairs. The script uses paired clean/noisy
phase-estimation trials: `s` is the nearest eigenphase numerator to the clean
bit string and `s'` is the nearest eigenphase numerator to the noisy bit
string. Here `A` means the noisy phase lies inside the continued-fraction
sufficient bound around `s'/r`.

```bash
python graphs/measurement_error/plot_eigenphase_peak_diagnostics_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --error-probabilities 0 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 29`, single-probability
  fallback `--p 0.1`, `--trials-per-instance 100`,
  `--standard-backend analytic`, `--analytic-window 100`,
  `--max-statevector-amplitudes 8000000`, `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--log-x`
- `--p P` plots one measurement error probability. `--error-probabilities`
  overlays multiple independent per-bit measurement flip probabilities in
  every generated figure and is mutually exclusive with `--p`.
- The script generates one figure for each diagnostic:
  `Pr(s' = s)`, `Pr(s' != s and A)`, `Pr(gcd(s', r) = 1)`, and
  `Pr(B | s' != s and A)`, where `B = recovered_order == r`.
- `Pr(gcd(s', r) = 1)` is evaluated for the nearest noisy peak `s'`
  regardless of whether the noisy phase is inside the CF sufficient bound.
- Color identifies measurement error probability. Standard Shor uses a lighter
  shade of the same probability color, while marker/line style identifies the
  algorithm.
- With a custom `--output`, the diagnostic token is appended to the output
  stem so each figure has a separate file.
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_conditional_cf_bound_comparison_vs_order.py`

Directly compares the conditional CF-bound survival probabilities for the same
peak and shifted peak cases. It writes two figures: one for the same-peak
condition and one for the shifted-peak condition.

```text
standard Shor: Pr(A | s' = s)
Kitaev Shor:   Pr(A | s' = s)
standard Shor: Pr(A | s' != s)
Kitaev Shor:   Pr(A | s' != s)
```

Here `s` is the nearest eigenphase numerator to the clean bit string, `s'` is
the nearest eigenphase numerator to the noisy bit string, and `A` means the
noisy phase lies inside the continued-fraction sufficient bound around `s'/r`.

```bash
python graphs/measurement_error/plot_conditional_cf_bound_comparison_vs_order.py --instances-file graphs/config/order_recovery_instances.json --bits 29 --error-probabilities 0.01 0.05 0.1
```

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--bits 29`, single-probability fallback `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend analytic`,
  `--analytic-window 100`, `--max-statevector-amplitudes 8000000`,
  `--seed` = random
- Other options: `--output`, `--min-order`, `--max-order`,
  `--error-probabilities`, `--log-x`
- `--p P` plots one measurement error probability. `--error-probabilities`
  overlays multiple independent per-bit measurement flip probabilities and is
  mutually exclusive with `--p`.
- A conditional curve is undefined when no trials satisfy its condition; those
  points are omitted from the plotted line and reported as `nan` in the data
  summary.
- Color identifies measurement error probability. The standard curve uses a
  lighter shade of the same probability color, while marker/line style
  identifies the algorithm.
- With a custom `--output`, `_same_peak` and `_shifted_peak` are appended to
  the output stem so each figure has a separate file.
- With `--standard-backend analytic`, the data summary includes captured-mass
  diagnostics for the finite `--analytic-window`

### `plot_one_shot_success_vs_order.py`

Groups Kitaev one-shot success by the true multiplicative order of each
admissible base for a fixed `N`.

- Required: `N`
- Defaults: `--trials-per-a 100`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--seed` = random
- Other options: `--output`, `--measurement-bitflip-error [P]`

### `plot_classical_recovery_vs_error_probability.py`

Plots how often the single-bit classical recovery rule reconstructs the clean
phase-estimation bit string as measurement bit-flip probability varies. It can
overlay Kitaev and standard Shor curves:

```bash
python graphs/measurement_error/plot_classical_recovery_vs_error_probability.py 21 --a 11 --algorithm kitaev standard
```

- Required: one or more `N` values, `--a`
- Defaults: `--algorithm kitaev`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--standard-backend statevector`,
  `--analytic-window 100`, `--trials 100`, `--min-p 0.0`, `--max-p 1.0`,
  `--num-points 11`, `--seed` = random
- Other options: `--output`, `--log-p-grid`, `--show-lower-bound`,
  `--show-first-order`
- `--a` accepts one base for all `N` values, one base per `N`, or multiple
  bases for a single `N`
- `--algorithm` accepts one or more of `kitaev`, `standard`
- `--standard-backend analytic` has the same memory-saving behavior described
  above and is intended for ideal or measurement-error standard Shor sampling

### `measurement_error/plot_hamming_distance_vs_error_probability.py`

Plots average Hamming distance between clean and noisy Kitaev phase-estimation
bit strings as measurement bit-flip probability varies.

- Required: one or more `N` values, `--a`
- Defaults: `--error-model measurement-bitflip`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 100`, `--min-p 0.0`, `--max-p 1.0`,
  `--num-points 11`, `--seed` = random, unnormalized distance
- Other options: `--output`, `--log-p-grid`, `--normalized`
- `--error-model` accepts `measurement-bitflip`
- `--a` accepts one base for all `N` values, one base per `N`, or multiple
  bases for a single `N`

### `measurement_error/plot_decimal_distance_vs_error_probability.py`

Plots average circular decimal distance between clean and noisy Kitaev phase
estimates as measurement bit-flip probability varies.

- Required: one or more `N` values, `--a`
- Defaults: `--error-model measurement-bitflip`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 100`, `--min-p 0.0`, `--max-p 1.0`,
  `--num-points 11`, `--seed` = random
- Other options: `--output`, `--log-p-grid`
- `--error-model` accepts `measurement-bitflip`
- `--a` accepts one base for all `N` values, one base per `N`, or multiple
  bases for a single `N`

## Depolarizing Error Scripts

All depolarizing-error scripts default to the minimal work-register size
`L_N = ceil(log2(N))` for each instance. Use `--work-qubits L` to force one
common work register across all analyzed instances, or
`--fixed-work-register` to use `L = ceil(log2(max N))` from the selected
instances. In fixed-`L` runs, modular multiplication still acts as the identity
on padded labels `y >= N`, while per-work-qubit depolarizing noise is sampled on
all `L` work qubits.

The fixed-`(N, a)` phase-distribution, marker, order-recovery-vs-error, and
padding-phase-sweep scripts also support an extended modular-block experiment.
Use `--extra-work-qubits D --work-unitary-extension modular-blocks` to set
`L = ceil(log2(N)) + D`. Writing `2^L = K*N + R`, every complete block evolves
as
`U|k*N + y> = |k*N + (a*y mod N)>` for `0 <= k < K` and `0 <= y < N`.
The final `R` labels remain stationary and receive the selected padding phase.
Controlled powers use `a^power mod N` within every complete block and multiply
the residual-tail phase by `power`. Per-qubit depolarizing noise is sampled on
all `L` work qubits, including the `D` added qubits. `--extra-work-qubits`
cannot be combined with `--work-qubits` or `--fixed-work-register`. The default
`--work-unitary-extension identity` preserves the original behavior exactly.

All depolarizing-error scripts also accept `--depolarizing-region`, which
restricts work-register depolarizing errors to selected controlled-unitary
blocks. The phase-bit convention matches the measurement-error range plots:
for `m = ceil(log2(r))`, `leading` means `b1...bm`, `dangerous` means
`b(m+1)...b(2m)`, and `safe-tail` means `b(2m+1)...bt`. The default is all
controlled-unitary blocks. Multiple choices, for example
`--depolarizing-region dangerous safe-tail`, use the union of those regions.
For both implementations, the controlled `U**(2**(j-1))` block is associated
with phase bit `b_j`. Thus standard control qubit `q`, which controls
`U**(2**(t-1-q))`, is associated with `b_(t-q)`, matching Kitaev.

### `depolarizing_error/plot_hamming_distance_vs_error_probability.py`

Plots average clean/noisy Kitaev phase-estimation Hamming distance as
controlled-unitary depolarizing probability varies.

- Required: one or more `N` values, `--a`
- Defaults: `--error-model` = both depolarizing models, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 100`, `--min-p 0.0`, `--max-p 1.0`,
  `--num-points 11`, `--seed` = random, unnormalized distance
- `--error-model` accepts `block-depolarizing` and `per-qubit-depolarizing`
- Work-register options: `--work-qubits`, `--fixed-work-register`

### `depolarizing_error/plot_decimal_distance_vs_error_probability.py`

Plots average circular decimal distance between clean and noisy Kitaev phase
estimates as controlled-unitary depolarizing probability varies.

- Required: one or more `N` values, `--a`
- Defaults: `--error-model` = both depolarizing models, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 100`, `--min-p 0.0`, `--max-p 1.0`,
  `--num-points 11`, `--seed` = random
- `--error-model` accepts `block-depolarizing` and `per-qubit-depolarizing`
- Work-register options: `--work-qubits`, `--fixed-work-register`

### `depolarizing_error/plot_phase_estimation_distribution.py`

Overlays empirical clean `p=0` and depolarizing-noisy phase-estimation
histograms for a fixed `(N, a)`. With both algorithms selected, the script uses
one subplot for Kitaev and one for standard statevector Shor.

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 1000`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--depolarizing-pauli random`, `--standard-backend statevector`
- `--depolarizing-pauli X`, `Y`, or `Z` restricts every sampled depolarizing
  hit to that Pauli instead of choosing uniformly from `X/Y/Z`.
- `--distribution-style smooth` draws circular-Gaussian-smoothed dotted curves
  instead of empirical stems; `--distribution-style both` overlays both views.
  The smoothing width is controlled by `--smooth-sigma-bins`.
- `--stem-linewidth WIDTH` changes the empirical stem thickness when using
  `--distribution-style stems` or `both`.
- `--y-format scientific` forces scientific-notation probability tick labels;
  the default `auto` switches to scientific notation for very small y-ranges.
- `--padding-phase THETA` gives the stationary phase tail eigenvalue
  `exp(i THETA)`, with `THETA` in radians. In identity-extension mode this tail
  is `y >= N`; in modular-block mode it is only the final `R` labels.
  Controlled powers consistently apply `exp(i * power * THETA)`. The figure
  marks the corresponding eigenphase `THETA / (2 pi)` with a dashed line.
- Other options: `--depolarizing-region`, `--work-qubits`,
  `--fixed-work-register`, `--extra-work-qubits`,
  `--work-unitary-extension`, `--y-max`, `--y-format`, `--output`, `--seed`
- Standard Shor depolarizing runs require `--standard-backend statevector`.

### `depolarizing_error/plot_padding_phase_marker_experiment.py`

Tests whether phase-estimation features follow a deliberately moved padded-state
eigenphase. For each selected algorithm, the left panel overlays the exact clean,
noisy identity-padding, and noisy marker distributions. The right panel plots
`P_noisy,marker(b) - P_noisy,theta=0(b)`, which isolates sensitivity to the
stationary phase tail from the rest of the depolarizing error.

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 1000`, `--marker-count 3`,
  `--error-model block-depolarizing`, `--p 0.1`
- When `--marker-bins` is omitted, the script draws three distinct nonzero bins
  uniformly at random from `1,...,2^t-1`. They are drawn once at startup and
  remain fixed across all shots and algorithms. `--seed` reproduces the draw.
- `--marker-bins p1 p2 ...` selects exact bins manually and overrides random
  selection. Every marker has `theta = 2*pi*p/2^t`. The script computes `r`
  for plot labels, exact-order-phase guides, error-region boundaries, and
  summary diagnostics, but `r` is never used to select marker bins.
- `--random-stream-mode independent` is the default: noisy identity and marker
  distributions use independent error and measurement streams, as separate
  experimental circuit runs would. `--random-stream-mode matched` reuses one
  noisy stream per trial across all marker settings as a lower-variance
  mechanistic diagnostic.
- `--work-register-frame computational` is the existing workflow. With
  `--work-register-frame hadamard`, the work register is initialized as
  `H^n|1>` and every powered modular operation is implemented as the full
  `H^n U^m H^n` block. Physical `X`, `Y`, and `Z` errors are not renamed or
  conjugated in the sampler: they are applied unchanged after that complete
  controlled block. Thus the Hadamard frame exchanges the expected physical
  `X`/`Z` sensitivity while preserving `Y` up to phase. Standard Shor requires
  its statevector backend for this mode.
- The clean `p=0` reference is calculated from the exact ideal order-phase
  probability mass and is not sampled. The noisy identity and marker curves
  still use `--trials` Monte Carlo trajectories. Exact evaluation enumerates
  all `Q=2^t` phase bins, so `--max-statevector-amplitudes` also acts as its
  bin-budget guard.
- `--marker-window-bins` controls the circular marker windows reported in the
  text summary. These statistics use raw empirical probabilities, not the
  smoothed curves.
- Other options: `--depolarizing-pauli`, `--depolarizing-region`,
  `--random-stream-mode independent|matched`,
  `--work-qubits`, `--fixed-work-register`, `--extra-work-qubits`,
  `--work-unitary-extension`, `--distribution-style`,
  `--smooth-sigma-bins`, `--stem-linewidth`, `--y-max`,
  `--difference-y-max`, `--y-format`,
  `--output`, `--seed`

For example, this runs the marker experiment with physical `Z` faults in the
Hadamard work-register frame:

```bash
python graphs/depolarizing_error/plot_padding_phase_marker_experiment.py 21 \
  --a 11 --algorithm kitaev standard --bits 11 --trials 1000 \
  --error-model per-qubit-depolarizing --p 0.1 \
  --depolarizing-pauli Z --work-register-frame hadamard \
  --marker-bins 348 1230 1970 --seed 1234
```

### `depolarizing_error/plot_order_recovery_success_vs_order.py`

Plots exact-order recovery success versus true order under depolarizing
trajectory errors for Kitaev and/or standard Shor.

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev`, `--error-model block-depolarizing`,
  `--error-probabilities 0 0.01 0.05 0.1`, `--bits 11`,
  `--trials-per-instance 100`, `--standard-backend statevector`,
  `--postprocess one_shot`
- `--postprocess one_shot ekera` overlays the original one-shot CF and Ekera
  curves. Both postprocessors receive exactly the same measured bits for each
  trial; they do not rerun the quantum simulation with different noise.
- Ekera parameters are controlled by `--ekera-frequency-bound B` and
  `--ekera-smoothness-multiplier C`, both defaulting to `10`. Automatically
  generated filenames end in `_B10_c10` (or the selected values) whenever an
  Ekera curve is included.
- Standard Shor depolarizing runs require `--standard-backend statevector`.
  The analytic backend samples ideal outcomes from the true order and has no
  evolving control/work state or work-register trajectory to perturb.
- Work-register options: `--work-qubits`, `--fixed-work-register`

### `depolarizing_error/plot_order_recovery_success_vs_error_probability.py`

Plots the probability of recovering the exact true order `r` against
depolarizing error probability for one fixed `(N, a)`. Each algorithm and
error-probability point uses an independent trial ensemble.

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 1000`,
  `--error-model block-depolarizing`, `--min-p 0`, `--max-p 0.1`,
  `--num-points 11`, `--depolarizing-pauli random`,
  `--postprocess one_shot`
- `--postprocess` accepts one or more of `one_shot`, `rescue`, and `ekera`.
  For example, `--postprocess one_shot ekera` overlays both classical
  postprocessors. Within each algorithm/Pauli/D/padding-phase/error-probability
  configuration, every postprocessor replays the same quantum and error RNG
  stream, so the comparison is paired at the measured-bit level.
- Ekera curves use `--ekera-frequency-bound B` and
  `--ekera-smoothness-multiplier C` (defaults `10` and `10`). When multiple
  postprocessors are selected, marker shape identifies the postprocessor;
  line style continues to identify the Pauli selection. Automatically
  generated filenames end in `_B10_c10` (or the selected values) whenever an
  Ekera curve is included.
- The default Pauli mode chooses uniformly from `X`, `Y`, and `Z` for every
  sampled depolarizing hit. One or more restricted Pauli curves can be
  compared directly, for example `--depolarizing-pauli X Z` plots separate
  X-only and Z-only curves for every selected algorithm. The British spelling
  `--depolarising-pauli` is also accepted.
- With both algorithms selected, color identifies the algorithm. With only
  Kitaev or only standard selected, each `D` curve receives a different color.
  Line style identifies the Pauli selection in either case.
- `--extra-work-qubits 0 1 2 ...` overlays several extended-register sizes in
  one figure. Marker shape also identifies `D`, while the summary records both
  `D` and the effective total `L = ceil(log2(N)) + D` for every curve. A
  single value continues to produce one register-size curve. Corresponding
  `D` curves start from matched RNG streams. They remain event-by-event paired
  when their random draw counts agree, as they do for `original` work-qubit
  noise.
- `--depolarizing-work-qubits all|original` controls which physical work
  qubits can receive Pauli hits. `all` is the default and targets all `L+D`
  qubits. `original` targets only qubits `0,...,L-1`, where
  `L = ceil(log2(N))`, leaving the added `D` qubits ideal. The selected Pauli
  still acts on the full statevector, so this is a local-qubit noise
  restriction rather than a projection onto the first `N` basis labels.
  Comparing `D=0`, extended `D>0` with `original`, and extended `D>0` with
  `all` separates the block-extension benefit from the noise cost of the
  additional qubits. `original` holds the noisy qubit locations fixed; it does
  not guarantee that increasing `D` improves recovery, because modular blocks
  change how an errored state evolves under all later controlled unitaries.
- `--padding-phase THETA1 THETA2 ...` compares one or more stationary-tail
  phases. The tail starts at `N` in identity mode and at `K*N` in modular-block
  mode. The default `0` keeps the stationary action phase-free. With multiple
  phases, marker shape identifies the padding phase and the legend reports its
  value.
- `--padding-phase random` automatically compares the zero-phase baseline
  with a phase-averaged curve. At every algorithm/Pauli/error-probability
  point, it draws `--random-padding-phase-samples K` independent phases with
  `theta/(2*pi)` uniform on `[0, 1)`, estimates order-recovery probability
  from `--trials` shots at each phase, and plots the mean of the `K`
  probabilities. The default is `K = 10`; the summary records every sampled
  phase and per-phase estimate.
- An explicit grid can be supplied with `--error-probabilities p1 p2 ...`;
  `--log-p-grid` uses a logarithmic x-axis and logarithmic default grid and
  therefore requires a positive `--min-p`.
- The description below the axes reports `--trials` as the number of trials
  per fixed phase or per random-phase draw. Its experiment metadata is split
  and wrapped across rows so that dense curve comparisons remain inside the
  saved figure.
- Other options: `--depolarizing-region`, `--work-qubits`,
  `--fixed-work-register`, `--extra-work-qubits`,
  `--work-unitary-extension`, `--y-min`, `--y-max`, `--output`, `--seed`
- Standard Shor requires the statevector backend.

### `depolarizing_error/plot_order_recovery_padding_phase_sweep.py`

Plots exact-order recovery against the padded-state eigenphase
`phi = theta/(2*pi)` for one fixed `(N, a)`. It can show either the matched
difference `P(phi) - P(0)` or the absolute probability `P(phi)`.

```bash
python graphs/depolarizing_error/plot_order_recovery_padding_phase_sweep.py 21 --a 11 --algorithm kitaev standard --postprocess one_shot ekera --plot-metric absolute --bits 11 --error-model per-qubit-depolarizing --p 0.1 --depolarizing-pauli X --phase-grid-size 120 --trials 1000 --seed 123
```

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev`, `--bits` =
  `2 * ceil(log2(N)) + 1`, `--trials 1000`, `--p 0.01`,
  `--phase-grid-size 60`, `--depolarizing-pauli random`,
  `--postprocess one_shot`, `--plot-metric excess`
- `--postprocess one_shot ekera` overlays the original one-shot continued-
  fraction recovery and Ekera recovery. Both postprocessors receive the exact
  same measured bit string from each quantum trajectory, so adding a
  postprocessor does not rerun the statevector simulation. Configure Ekera
  with `--ekera-frequency-bound B` and
  `--ekera-smoothness-multiplier C`. Automatically generated filenames end
  in `_B10_c10` (or the selected values) whenever an Ekera curve is included.
- `--plot-metric excess` plots `P(phi) - P(0)` and uses paired confidence
  bands. `--plot-metric absolute` plots `P(phi)` and uses binomial confidence
  bands. The summary always records the absolute, baseline, and excess
  estimates for every postprocessor.
- The uniform grid covers `[0, 1)`. Every coprime true-order phase `s/r` is
  added exactly, so narrow order-recoverable resonances are not missed.
- Every phase replays the same per-trial RNG seeds as the zero-phase baseline.
  This matches depolarizing events and random measurement variates as closely
  as the simulation path permits. The excess view's shaded band uses the
  paired standard error of the trialwise success differences; the absolute
  view uses the binomial standard error of `P(phi)`.
- With multiple algorithms, color identifies the algorithm and marker shape
  identifies the postprocessor. With one algorithm and multiple
  postprocessors, one-shot, rescue, and Ekera instead receive distinct colors
  as well as distinct markers. Pauli selections use line style. Use
  `--hide-confidence-band` to suppress the uncertainty band.
- Other options: `--error-model`, `--depolarizing-region`, `--work-qubits`,
  `--fixed-work-register`, `--extra-work-qubits`,
  `--work-unitary-extension`, `--y-min`, `--y-max`, `--output`, `--seed`
- Standard Shor requires the statevector backend.

### `depolarizing_error/plot_ekera_d1_vs_d0_heatmaps.py`

Generates two diverging heatmaps comparing exact-order recovery with one added
modular-block work qubit against the corresponding `D=0` architecture:

```text
Delta P = P(recover exact r | D=1) - P(recover exact r | D=0).
```

Red cells favor `D=1`, blue cells favor `D=0`, and white cells have little
difference. Columns whose order is a power of two show `(2^k)` on a second line
below the numerical order. An `x`
marks a cell whose paired 95% confidence interval includes zero.

```bash
python graphs/depolarizing_error/plot_ekera_d1_vs_d0_heatmaps.py --config graphs/config/ekera_d0_d1_heatmap_example.json --algorithm kitaev --error-model per-qubit-depolarizing --p 0.01 --depolarizing-pauli X --depolarizing-work-qubits original --trials-per-instance 1000 --seed 123
```

Heatmap configuration files belong under `graphs/config/`. The supplied
`ekera_d0_d1_heatmap_example.json` demonstrates the format:

```json
{
  "description": "D=1 versus D=0 Ekera comparison",
  "fixed_B": 10,
  "fixed_smoothness_bound": 30,
  "smoothness_bounds": [6, 8, 10, 15, 20, 30, 40, 60],
  "B_values": [0, 1, 2, 5, 10, 20],
  "instances": [
    {"N": 15, "a": 2, "r": 4},
    {"N": 21, "a": 11, "r": 6},
    {"N": 51, "a": 2, "r": 8}
  ]
}
```

- Both plots place `r` on the x-axis. The first uses the integer effective
  smoothness bound `S=cm` on the y-axis at `fixed_B`; the second uses `B` on
  the y-axis at `fixed_smoothness_bound`.
- For each instance, `m=L=ceil(log2(N))`; the script derives the possibly
  non-integer multiplier `c=S/m`. Every configured `S` must be at least the
  largest `m` in the file so that the implementation's `c>=1` requirement is
  satisfied.
- Each supplied `r` is verified by recomputing `ord_N(a)`, and the file must
  contain at most one `(N,a)` representative per order.
- Unless `--bits` is supplied, each instance uses `t=2m+1`. Both `D=0` and
  `D=1` use the modular-block extension and the same `t`.
- Quantum phase-estimation samples are generated once for each `(N,a,D)` and
  reused for every `B` and `S` value. Matched trial seeds couple the `D=0` and
  `D=1` estimates. The text summary records both probabilities, their paired
  difference and standard error, the derived `c`, and the 95% interval.
- `--depolarizing-work-qubits original` keeps noise on the original `L`
  qubits for both values of `D`; `all` also exposes the added qubit to noise.
- `--log-r` places columns at their numerical order values on a logarithmic
  x-axis. Without it, every configured order receives an equally wide column.
  Log-scale output filenames include `_log_r`.
- Other options include `--depolarizing-region`, `--padding-phase`,
  `--color-limit`, `--hide-uncertain-markers`, `--smoothness-output`,
  `--frequency-output`, and `--summary-output`.
- Standard Shor requires the statevector backend and can become infeasible
  quickly because it explicitly stores both its `t` control qubits and the
  `L+D` work qubits.

### `depolarizing_error/plot_noisy_cf_membership_bar.py`

Plots `Pr(tilde b in S)` and `Pr(tilde b in S^c)` for one fixed `(N, a)`
under depolarizing trajectory errors. The layout mirrors the corresponding
measurement-error CF-membership bar chart.

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--error-model block-depolarizing`,
  `--p 0.1`, `--trials 1000`, `--standard-backend statevector`
- Other options: `--bits`, `--classical-error-correction`, `--work-qubits`,
  `--fixed-work-register`, `--output`, `--seed`
- Standard Shor depolarizing runs require the statevector backend.

### `depolarizing_error/plot_noisy_cf_complement_fill.py`

Plots the fraction of `S^c` uniquely hit by depolarizing-noisy outputs for one
fixed `(N, a)`, using the same cache format and legend placement as the
measurement-error fill plot.

- Required: `N`, `--a`
- Defaults: `--algorithm kitaev standard`, `--error-model block-depolarizing`,
  `--p 0.1`, `--trials 1000`, `--standard-backend statevector`
- Other options: `--bits`, `--classical-error-correction`, `--cache-dir`,
  `--rebuild-cache`, `--max-cache-bitstrings`, `--work-qubits`,
  `--fixed-work-register`, `--output`, `--seed`

### `depolarizing_error/plot_noisy_cf_complement_fill_vs_trials.py`

Plots independent-run `S^c` fill fraction as the number of trials increases
under depolarizing errors.

- Required: `N`, `--a`
- Defaults: `--trial-counts 10 20 50 100 200 500 1000`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--standard-backend statevector`
- Other options: `--bits`, `--algorithm`, `--classical-error-correction`,
  `--cache-dir`, `--work-qubits`, `--fixed-work-register`, `--log-x`,
  `--output`, `--seed`

### `depolarizing_error/plot_noisy_cf_membership_vs_order.py`

Plots `Pr(tilde b in S^c)` versus true order `r` for configured representative
instances under depolarizing trajectory errors.

- Required: none; `--instances-file` defaults to
  `graphs/config/order_recovery_instances.json`
- Defaults: `--algorithm kitaev standard`, `--bits 11`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend statevector`
- Other options: `--classical-error-correction`, `--work-qubits`,
  `--fixed-work-register`, `--log-x`, `--output`, `--seed`
- Figures and summaries are written under `graphs/depolarizing_error/`.

### `depolarizing_error/plot_noisy_cf_membership_vs_order_by_instance_file.py`

Overlays `Pr(tilde b in S^c)` versus true order `r` for several configured
instance files, using one selected algorithm for all files. This is useful for
comparing different `N`-size groups such as `order_recover_instances_6.json`,
`order_recover_instances_7.json`, and `order_recover_instances_8.json`.

- Required: `--instances-files file1.json file2.json ...`
- Defaults: `--algorithm kitaev`, `--bits 11`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend statevector`
- Other options: `--labels`, `--classical-error-correction`, `--work-qubits`,
  `--fixed-work-register`, `--fixed-work-register-per-file`, `--log-x`,
  `--output`, `--seed`
- `--fixed-work-register-per-file` sizes each instance file by its own largest
  `N`, so files representing different system-size bands keep distinct fixed
  work-register sizes.

### `depolarizing_error/plot_noisy_coprime_cf_membership_vs_order_by_instance_file.py`

Overlays `Pr(tilde b in S_coprime^c)` versus true order `r` for several
configured instance files, where
`S_coprime = {tilde b : exists s with gcd(s,r)=1 and d(tilde b,s/r) <= 1/(2r^2)}`.
This excludes peaks such as phase `0` that can sit inside the ordinary CF
window `S` but cannot recover the full order `r`.

- Required: `--instances-files file1.json file2.json ...`
- Defaults: `--algorithm kitaev`, `--bits 11`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend statevector`
- Other options: `--labels`, `--classical-error-correction`, `--work-qubits`,
  `--fixed-work-register`, `--fixed-work-register-per-file`, `--log-x`,
  `--output`, `--seed`
- With `--classical-error-correction`, the one-bit correction is chosen by
  nearest coprime peak.

### `depolarizing_error/plot_noisy_cf_membership_excess_vs_order_by_instance_file.py`

Overlays the baseline-subtracted complement probability
`Pr_p(tilde b in S^c) - Pr_0(tilde b in S^c)` versus true order `r` for several
configured instance files. By default the script uses `S_coprime`, so the
plotted quantity is `Pr_p(S_coprime^c) - Pr_0(S_coprime^c)`.

- Required: `--instances-files file1.json file2.json ...`
- Defaults: `--algorithm kitaev`, `--membership coprime`, `--bits 11`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--trials-per-instance 100`, `--standard-backend statevector`
- Other options: `--labels`, `--membership ordinary`, `--classical-error-correction`,
  `--work-qubits`, `--fixed-work-register`,
  `--fixed-work-register-per-file`, `--log-x`, `--output`, `--seed`
- The baseline run uses the same trial count with depolarizing probability `0`.
- Filename tokens use `dp` for block depolarizing and `pqdp` for per-work-qubit
  depolarizing; by-file `order_recover_instances_6 ...` groups are shortened to
  `instances_ori_6_...`.

### `depolarizing_error/plot_noisy_cf_membership_normalized_excess_vs_order_by_instance_file.py`

Overlays the baseline-normalized excess complement probability versus true
order `r` for several configured instance files. By default the script uses
`S_coprime`, so the plotted quantity is
`[Pr_p(S_coprime^c) - Pr_0(S_coprime^c)] / Pr_0(S_coprime)`.

- Required: `--instances-files file1.json file2.json ...`
- Defaults: `--algorithm kitaev`, `--membership coprime`, `--bits 11`,
  `--error-model block-depolarizing`, `--p 0.1`,
  `--clean-good-trials 1000`, `--standard-backend statevector`
- Other options: `--labels`, `--membership ordinary`, `--classical-error-correction`,
  `--work-qubits`, `--fixed-work-register`,
  `--fixed-work-register-per-file`, `--max-clean-trials-per-instance`,
  `--scale-error-by-tl`, `--log-x`, `--output`, `--seed`
- The numerator is the same baseline-subtracted excess as
  `plot_noisy_cf_membership_excess_vs_order_by_instance_file.py`.
- With `--scale-error-by-tl`, the command-line `--p` is treated as a total
  error scale and each noisy instance uses per-location probability
  `p_eff = p / (t * L)`, where `t` is `--bits` and `L` is the effective
  work-register size for that instance. In this mode, `--p` may be larger
  than 1 as long as every derived `p_eff` is at most 1.
- For each instance, the clean `p=0` baseline is sampled until it has
  `--clean-good-trials` inside-membership samples. The noisy `p` run then uses
  the same total trial count as that matched clean run.
- The denominator is the clean recoverable probability estimated from that
  matched baseline: `Pr_0(S_coprime) = clean_good_trials / clean_total_trials`.
- `--trials-per-instance` is kept as a deprecated alias for
  `--clean-good-trials`, so older commands request the same clean-good target.

## Examples

Plot an empirical Kitaev phase-estimation distribution:

```bash
python graphs/measurement_error/plot_phase_estimation_distribution.py 21 --a 11 --trials 1000 --seed 123
```

Sweep Kitaev one-shot success over bit counts:

```bash
python graphs/measurement_error/plot_one_shot_success_vs_bits.py 21 --a 11 --min-bits 4 --max-bits 12 --trials-per-bits 200 --seed 123
```

Compare Kitaev and standard Shor one-shot success versus allowed attempts:

```bash
python graphs/measurement_error/plot_one_shot_success_vs_attempts.py 21 --algorithm kitaev standard --standard-backend analytic --bits 11 --trials-per-attempt-count 100 --seed 123
```

Compare Kitaev and standard Shor order recovery versus true order:

```bash
python graphs/measurement_error/plot_order_recovery_success_vs_order.py --algorithm kitaev standard --standard-backend analytic --bits 29 --num-instances 100 --trials-per-instance 100 --measurement-bitflip-error 0.01 --seed 123
```

Use a configured representative pair for each true order:

```bash
python graphs/measurement_error/plot_order_recovery_success_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --trials-per-instance 100 --seed 123
```

Overlay several measurement error probabilities in the success plot:

```bash
python graphs/measurement_error/plot_order_recovery_success_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --error-probabilities 0 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Plot the order-recovery loss caused by several measurement error probabilities:

```bash
python graphs/measurement_error/plot_order_recovery_loss_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --standard-backend analytic --bits 29 --error-probabilities 0.001 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Compare clean/noisy phase-estimation Hamming distance versus true order:

```bash
python graphs/measurement_error/plot_phase_hamming_distance_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 29 --error-probabilities 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Compare clean/noisy phase-estimation decimal distance versus true order:

```bash
python graphs/measurement_error/plot_phase_decimal_distance_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 29 --error-probabilities 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Sweep single-bit recovery for standard Shor measurement errors:

```bash
python graphs/measurement_error/plot_classical_recovery_vs_error_probability.py 15 --algorithm standard --standard-backend analytic --a 2 --bits 8 --trials 100 --num-points 11 --seed 123
```

Compare Kitaev and standard Shor in the same recovery plot:

```bash
python graphs/measurement_error/plot_classical_recovery_vs_error_probability.py 15 --algorithm kitaev standard --standard-backend analytic --a 2 --bits 8 --trials 100 --num-points 11 --seed 123
```

Sweep Hamming distance for measurement bit-flip errors:

```bash
python graphs/measurement_error/plot_hamming_distance_vs_error_probability.py 21 --a 11 --trials 100 --num-points 11 --seed 123
```

Compare multiple `(N, a)` instances in a decimal-distance plot:

```bash
python graphs/measurement_error/plot_decimal_distance_vs_error_probability.py 35 51 65 --a 6 16 2 --bits 29 --trials 100 --seed 123
```

Sweep depolarizing order recovery for Kitaev and standard statevector Shor:

```bash
python graphs/depolarizing_error/plot_order_recovery_success_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 11 --fixed-work-register --error-model block-depolarizing --error-probabilities 0 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Compare ordinary one-shot CF recovery with Ekera postprocessing on matched
depolarizing trajectories:

```bash
python graphs/depolarizing_error/plot_order_recovery_success_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --postprocess one_shot ekera --ekera-frequency-bound 10 --ekera-smoothness-multiplier 10 --bits 11 --error-model per-qubit-depolarizing --error-probabilities 0 0.01 0.05 0.1 --trials-per-instance 100 --seed 123
```

Plot depolarizing CF-complement membership versus order:

```bash
python graphs/depolarizing_error/plot_noisy_cf_membership_vs_order.py --instances-file graphs/config/order_recovery_instances.json --algorithm kitaev standard --bits 11 --error-model block-depolarizing --p 0.05 --trials-per-instance 100 --seed 123
```

Overlay clean/noisy phase-estimation distributions under `X`-only per-qubit
depolarizing errors with smoothed dotted curves:

```bash
python graphs/depolarizing_error/plot_phase_estimation_distribution.py 21 --a 11 --algorithm kitaev standard --bits 11 --error-model per-qubit-depolarizing --p 0.01 --depolarizing-pauli X --distribution-style smooth --smooth-sigma-bins 2 --y-max 0.005 --y-format scientific --trials 1000 --seed 123
```

Repeat that experiment on `L + D` work qubits with modular multiplication
copied into every complete size-`N` block and a phased stationary remainder:

```bash
python graphs/depolarizing_error/plot_phase_estimation_distribution.py 21 --a 11 --algorithm kitaev standard --bits 11 --error-model per-qubit-depolarizing --p 0.01 --depolarizing-pauli X --extra-work-qubits 2 --work-unitary-extension modular-blocks --padding-phase 1.5707963267948966 --trials 1000 --seed 123
```

Plot exact-order recovery probability against per-qubit depolarizing error
probability with a padded-state phase of `pi/2`:

```bash
python graphs/depolarizing_error/plot_order_recovery_success_vs_error_probability.py 21 --a 11 --algorithm kitaev standard --error-model per-qubit-depolarizing --min-p 0 --max-p 0.1 --num-points 11 --padding-phase 1.5707963267948966 --trials 1000 --seed 123
```

Overlay one-shot CF and Ekera recovery for the same measured shots:

```bash
python graphs/depolarizing_error/plot_order_recovery_success_vs_error_probability.py 21 --a 11 --algorithm kitaev standard --postprocess one_shot ekera --error-model per-qubit-depolarizing --depolarizing-pauli random --min-p 0 --max-p 0.1 --num-points 11 --trials 1000 --seed 123
```

Use the same error-probability sweep to compare X-only and Z-only errors for
zero, one, and two additional noisy work qubits:

```bash
python graphs/depolarizing_error/plot_order_recovery_success_vs_error_probability.py 21 --a 11 --algorithm kitaev standard --error-model per-qubit-depolarizing --depolarizing-pauli X Z --depolarizing-work-qubits original --min-p 0 --max-p 0.1 --num-points 11 --extra-work-qubits 0 1 2 --work-unitary-extension modular-blocks --padding-phase 0 --trials 1000 --seed 123
```

Overlay depolarizing CF-complement membership for several instance files:

```bash
python graphs/depolarizing_error/plot_noisy_cf_membership_vs_order_by_instance_file.py --instances-files graphs/config/order_recover_instances_6.json graphs/config/order_recover_instances_7.json graphs/config/order_recover_instances_8.json --labels L7 L8 L9 --algorithm kitaev --bits 11 --fixed-work-register-per-file --error-model per-qubit-depolarizing --p 0.05 --trials-per-instance 100 --seed 123
```

Restrict the same style of plot to depolarizing errors after the dangerous
phase-bit region only:

```bash
python graphs/depolarizing_error/plot_noisy_coprime_cf_membership_vs_order_by_instance_file.py --instances-files graphs/config/order_recover_instances_6.json graphs/config/order_recover_instances_7.json graphs/config/order_recover_instances_8.json --labels L8 L10 L12 --algorithm kitaev --bits 29 --fixed-work-register-per-file --error-model per-qubit-depolarizing --p 0.01 --depolarizing-region dangerous --trials-per-instance 1000 --seed 123
```

Overlay baseline-subtracted coprime CF-complement membership:

```bash
python graphs/depolarizing_error/plot_noisy_cf_membership_excess_vs_order_by_instance_file.py --instances-files graphs/config/order_recover_instances_6.json graphs/config/order_recover_instances_7.json graphs/config/order_recover_instances_8.json --labels L8 L10 L12 --algorithm kitaev --membership coprime --bits 29 --fixed-work-register-per-file --error-model per-qubit-depolarizing --p 0.01 --trials-per-instance 1000 --seed 123
```

Overlay normalized excess coprime CF-complement membership:

```bash
python graphs/depolarizing_error/plot_noisy_cf_membership_normalized_excess_vs_order_by_instance_file.py --instances-files graphs/config/order_recover_instances_6.json graphs/config/order_recover_instances_7.json graphs/config/order_recover_instances_8.json --labels L8 L10 L12 --algorithm kitaev --membership coprime --bits 29 --fixed-work-register-per-file --error-model per-qubit-depolarizing --p 0.01 --clean-good-trials 1000 --seed 123
```

## Coherent Inverse-QFT Error Scripts

The original overrotation scripts use the statevector implementations for both
algorithms. The Gaussian sweep also supports the trajectory backend used by the
new baseline and sensitivity scripts below. The phase-distribution and
overrotation-sweep scripts apply the same systematic
fractional error at all `t(t-1)/2` logical inverse-QFT rotation locations:

```text
theta -> (1 + epsilon) * theta
```

Hadamards and swaps remain ideal. For Kitaev QPE, the rotations are the
semiclassical feed-forward equivalents of the standard controlled-phase gates.
All three coherent-error plots use blue for Standard and orange for Kitaev,
including the recovery uncertainty bands. Phase-distribution overlays use
different line styles for different overrotation values.

All coherent-error scripts support `--order-filter non-power-of-two` to
restrict the multiplicative order `r=ord_N(a)`, rather than the numerical
value of the base a. For example, a=2 modulo 21 is allowed because r=6.
In random-base mode this samples uniformly over qualifying coprime bases in
`2 <= a <= N-2`, with replacement; it does not weight orders equally.
A fixed base with excluded order, or an N with no qualifying bases, gives
an error before simulation. The default `--order-filter all` retains every
eligible base and preserves the existing seeded sampling. The selected
filter is recorded in the saved data and titles.

### Trajectory baselines: `plot_rotation_noise_baselines.py`

Compares independent Gaussian rotation-angle errors with their exactly
equivalent discrete channels, using full-distribution conditional eigenphase
trajectories. It avoids the full Standard control/work statevector and its
amplitude-size limit. Standard retains a CZ opportunity at every physical CP
gate (`t(t-1)/2` gates). Compiled Kitaev retains a Z opportunity at every
physical feedback phase gate (`t-1` gates), including zero-angle feedback
rotations; its first round has no feedback gate. All locations are independent
and multiple faults can occur in a trial.

```bash
python graphs/coherent_error/plot_rotation_noise_baselines.py \
  21 --base-mode random --bits 11 --trials 20000 \
  --min-sigma 0 --max-sigma 0.3 --num-points 31 \
  --noise-representation compare \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

`--noise-representation gaussian`, `discrete`, or `compare` selects the
representation; the dedicated script defaults to `compare`. The left panel
uses blue for Standard, orange for Kitaev, solid lines for Gaussian, and
dashed lines with hollow square markers for discrete noise. The right panel
shows Gaussian minus discrete recovery probabilities with paired, approximate
pointwise 95% intervals (purple for Standard, green for Kitaev).

The conversion is `p=(1-exp(-sigma**2/2))/2`. Independent Gaussian and
discrete trajectories therefore have identical ensemble probabilities, while
finite sampled estimates can differ. The equivalence applies to zero-mean
Gaussian angle noise; fixed systematic overrotation remains a separate model.
The Z/CZ faults here are at rotation gates, rather than the generic control
error gaps used by the control-error scripts.

Plot directly against a per-rotation fault probability:

```bash
python graphs/coherent_error/plot_rotation_noise_baselines.py \
  21 --a 11 --bits 11 --trials 20000 \
  --noise-representation discrete --x-axis p \
  --min-p 0 --max-p 0.2 --num-points 41
```

Use `--sigma ...` or `--probabilities ...` (`--p ...`) for an explicit grid
on the matching axis. Gaussian/compare plots on the p axis require `p < 1/2`;
discrete-only runs support the full interval `[0,1]`. All existing Ekerå
parameters, `--base-mode fixed|random`, `--a`, and `--seed` are supported.
`--trials` is the total per curve/grid point, including in random-base mode.
Base choices, eigenphases and measurement uniforms are shared across the
comparison; each algorithm/representation has its own noise stream. This
coupling is retained in the difference intervals. The CSV stores per-series
estimates; the JSON also stores differences, covariance, bases, true orders,
seed entropy and physical site counts. `--batch-size` controls memory use.
Omitting the seed gives fresh randomness. Progress and total elapsed time are
printed. `--output`, `--data-output`, and `--metadata-output` override paths.

The existing Gaussian sweep can use this backend by adding
`--backend trajectory`, optionally with `--noise-representation compare` and
the axis/grid flags above. Its default remains the existing Gaussian
statevector implementation, preserving existing seeded results and filenames.

### Rotation sensitivity: `plot_rotation_initial_slopes_vs_control_qubits.py`

Plots the signed initial recovery-loss slopes
`S_A(t)=-dP_A/dp at p=0`, where p is the independent physical Z/CZ fault
probability just defined. The estimator samples one gate uniformly per trial:

```text
S_A = n_A * mean(I_clean - I_single_fault)
n_Standard = t(t-1)/2, n_Kitaev = t-1
Gaussian quadratic sensitivity C_A = S_A/4
```

Clean and faulty trajectories share the base, eigenphase and measurement
uniforms; Standard and Kitaev choose their fault locations independently.
Each recovered order is checked against that trial's base-specific true order.
This directly estimates the derivative without a p/sigma grid or finite
differences, and retains signed losses. It uses the same trajectory backend
and has no full-statevector or exact-outcome-count limit.

For scaling with the problem size, the default convention is
`L=ceil(log2(N))`, `t=2L+1`. By default the script reads the existing
five-N-per-L configuration and uses random coprime bases. For example:

```bash
python graphs/coherent_error/plot_rotation_initial_slopes_vs_control_qubits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --min-L 6 --max-L 12 --trials 20000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

This file has five distinct N values for every L from 6 through 16, so each
point at t=13,15,...,33 averages five numbers with equal weight. It is also
the default when no N, number list or numbers file is supplied. The N values
are fixed in the file and screened to admit non-power-of-two orders: N=51
and N=85, whose orders are all powers of two, have been replaced by N=33
and N=87. This restriction applies to N only; by default sampling still
includes every eligible coprime base, including those with power-of-two
order. Add `--order-filter non-power-of-two` to exclude those bases. Bases are
sampled afresh on every trial unless `--a`
or fixed-base mode is selected. `--trials 20000` allocates 20,000 paired trials
to each N, giving 100,000 paired trials across the five N values at each t.
Terminal output lists the number of N values averaged at each t.

Or supply `--numbers 21 55 77 209`. Slopes are averaged over bases within
each N, then equally over the supplied N values sharing the same t; the ratio
is taken after averaging. The left panel shows Standard in blue and Kitaev in
orange. The right shows the raw slope ratio in purple, with a grey dashed
gate-count reference `t/2`. Gate counts alone do not determine the recovery
sensitivity ratio. Intervals are approximate pointwise 95% Monte Carlo
intervals, conditional on the supplied N set. The paired covariance is
retained when averaging and when computing the Fieller ratio interval. An
unresolved Kitaev denominator gives an undefined/unbounded ratio interval,
which is recorded rather than forced to a finite interval.
Hollow ratio markers identify finite point estimates whose Fieller intervals
are unbounded.

For a fixed N with varied phase precision:

```bash
python graphs/coherent_error/plot_rotation_initial_slopes_vs_control_qubits.py \
  21 --a 11 --min-bits 7 --max-bits 31 --bits-step 2 \
  --trials 20000 --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

`--bits 7 11 15 19` provides an explicit t list. These overrides change
precision at fixed N; omitting them retains `t=2L+1`. `--a` selects fixed-base
mode unless a base mode is explicitly supplied; without `--a`, the slope
script defaults to random-base mode. Use `--normalization p0` or `per-gate`
to divide the left-panel slopes by their shared clean success probability or
their respective gate counts. The right panel defaults to the raw slope
ratio (`--ratio slope`). Select `--ratio mean-loss` for the average loss per
gate ratio:

```text
Q(t) = (S_Standard / n_Standard) / (S_Kitaev / n_Kitaev)
     = 2 * (S_Standard / S_Kitaev) / t
```

This scales the Fieller interval by the same factor 2/t. The ratio choice
is independent of the left-panel normalization. The linear mean-loss ratio
panel defaults to y=0 through y=1 with ticks every 0.1, without a Q=1
line by default. Override the limits with `--ratio-y-min` and
`--ratio-y-max` (aliases `--y-min` and `--y-max`), including with
`--load-data`. For example, `--y-min 0.3 --y-max 0.8` selects a narrower
view. These are display limits; all estimates and uncertainty intervals
remain in the saved data. Raw slope ratios and logarithmic plots retain
automatic limits unless bounds are supplied; logarithmic limits must be
positive. Add `--reference-c 0.5`, for example, to draw
a dotted horizontal reference at 0.5 in the ratio panel. It is
supported for both ratio choices and with `--load-data`, and its value is
saved in the JSON metadata. References must be finite and positive.
Use `--count-reference` to include Q=1 explicitly. For the raw slope ratio,
the existing t/2 reference is shown by default; `--no-count-reference`
hides it. References use the same displayed y-range as the data.
To plot both per-gate losses and their ratio
while excluding power-of-two orders:

```bash
python graphs/coherent_error/plot_rotation_initial_slopes_vs_control_qubits.py \
  --numbers-file graphs/config/order_recovery_numbers_five_per_work_bits_example.json \
  --base-mode random --order-filter non-power-of-two --trials 100000 \
  --normalization per-gate --ratio mean-loss \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

`--x-axis L` is supported with the default precision convention.
`--show-individual-n` overlays faint individual N estimates behind the
averaged curves in both panels, including each N's own loss ratio. The
main ratio still uses the averaged slopes, rather than averaging individual
ratios. It also works with `--load-data`. `--log-log` uses log
axes and omits nonpositive plotted estimates, preserving all signed values
in the data; finite-size plots supply scaling evidence rather than an
asymptotic proof.

Each run saves an aggregate CSV, a `_by_number.csv`, and a JSON with raw
means, covariance, Gaussian coefficients, ratio intervals, base/site sampling
records and seeds before rendering the PNG. The same output overrides and
batch-size option are available. Progress includes elapsed time, and the total
program time is printed after saving.

To change a saved slope figure without drawing new trajectories, load its
JSON (rather than its CSV):

```bash
python graphs/coherent_error/plot_rotation_initial_slopes_vs_control_qubits.py \
  --load-data path/to/saved_slopes.json --normalization per-gate --ratio mean-loss
```

This recomputes the plotted quantities and intervals from saved means and
covariance, retaining the original sampling and leaving the source file
unchanged. `--load-data` accepts plotting/output options only: changing the
base filter, trials or postprocessing requires a fresh simulation. The
replot JSON references the source for the original base sampling records.

### `plot_phase_estimation_distribution.py`

Overlays empirical phase-outcome distributions for one fixed `(N, a)` across
one or both algorithms and one or more overrotation values:

```bash
python graphs/coherent_error/plot_phase_estimation_distribution.py 15 --a 2 --algorithm kitaev standard --bits 9 --overrotation 0 0.01 0.05 --trials 1000 --seed 123
```

### `plot_order_recovery_success_vs_overrotation.py`

Estimates the probability of recovering the exact true order versus `epsilon`. By default it
sweeps 21 points from `-0.1` through `0.1`; `--overrotation` supplies an
explicit list instead.

```bash
python graphs/coherent_error/plot_order_recovery_success_vs_overrotation.py 15 --a 2 --algorithm kitaev standard --bits 9 --min-overrotation -0.1 --max-overrotation 0.1 --num-points 21 --trials 1000 --seed 123
```

### `plot_order_recovery_success_vs_gaussian_angle_error.py`

Estimates exact true-order recovery against a physical, absolute angle-error
standard deviation in radians. At each trial and gate occurrence, the error is
sampled independently. The Kitaev curve uses
`delta_j ~ N(0, sigma_1q^2)` at its `t-1` compiled single-qubit feedback
rotations. The standard-QPE curve uses
`delta_k ~ N(0, sigma_2q^2)` at its `t(t-1)/2` two-qubit controlled-phase
rotations.

```bash
python graphs/coherent_error/plot_order_recovery_success_vs_gaussian_angle_error.py 15 --a 2 --algorithm kitaev standard --bits 9 --min-sigma 0 --max-sigma 0.1 --num-points 21 --trials 1000 --seed 123
```

Use `--sigma 0 0.01 0.05` to supply an explicit shared numeric grid; each
value is interpreted as `sigma_1q` for Kitaev and `sigma_2q` for standard QPE.
The CSV records the gate type and number of noisy physical locations for every
curve.

### Coprime-base sampling

All three coherent-error scripts also support `--base-mode random`. For each
trial, this draws a base uniformly with replacement from the integers satisfying
`2 <= a <= N-2` and `gcd(a,N)=1`. Omit `--a` in this mode. For example:

```bash
python graphs/coherent_error/plot_order_recovery_success_vs_gaussian_angle_error.py \
  21 --base-mode random --bits 11 \
  --min-sigma 0 --max-sigma 0.2 --num-points 51 --trials 10000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Here `--trials 10000` means **10,000 total trials per noise-grid point per
algorithm**, each with a random base; it does not mean 10,000 trials per base.
The same base may be selected repeatedly. One base sequence is sampled for the
run and reused for Standard, Kitaev, and every requested noise value, while
each curve retains its own angle-noise and measurement randomness. This keeps
the sampled base ensemble the same throughout the comparison.

Recovery is checked against the true multiplicative order of each trial's own
base. Orders are cached once per distinct sampled base. The success probability
estimates the uniform coprime-base average, including the randomness of base
selection in its per-point Monte Carlo standard error. Different plotted points
are correlated through their shared base choices. In the phase-distribution
script, the histogram is the sampled mixture over bases, which can have
different orders.

Omitting `--seed` samples fresh bases and quantum outcomes. Supplying a seed
reproduces both. Random-base CSVs identify `base_mode=random`, leave `a` and
the recovery CSV's single `true_order` blank, record `sampled_base_count`, and
link to a companion `<data-stem>_bases.json`. This JSON saves the seed entropy,
ordered base sequence, each sampled base's true order and trial count, and
the simulation settings. Default random-base filenames include the trial count
and seed entropy. The metadata path and total elapsed time are printed.

The default remains `--base-mode fixed`: `--a 11` retains the existing fixed-base
workflow, and omitting `--a` in fixed mode still uses `a=2`. Existing fixed-base
filenames and seeded simulation results are preserved. CSVs now also include
`N`, `a`, `base_mode`, `sampled_base_count`, and `base_metadata_file`.

### Postprocessing options

All three coherent-error scripts support `--postprocess one_shot` (the default),
`--postprocess rescue`, and `--postprocess ekera`. Ekerå uses the existing shared
classical implementation for both Standard and Kitaev and for both rotation-error
models. Its options are:

| Option | Meaning | Default |
|---|---|---|
| `--ekera-frequency-bound B` | Search measured frequencies `y-B` through `y+B` | `10` |
| `--ekera-smoothness-multiplier C` | Set the `cm`-smooth missing-factor bound | `10` |
| `--ekera-order-bit-bound M` | Supply an order bound `r < 2**M` | `ceil(log2(N))` |
| `--ekera-cutoff-exponent ALPHA` | Require CF denominator `q < 2**(ALPHA*t)` | `0.5` |

`B` must be a nonnegative integer, `C` must be finite and at least one,
`M` must be a positive integer when supplied, and `ALPHA` must be finite and
between zero and one. Settings are validated before simulation when Ekerå is
selected.

For example:

```bash
python graphs/coherent_error/plot_order_recovery_success_vs_gaussian_angle_error.py \
  21 --a 11 --bits 11 --trials 10000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The same postprocessing flags work with the overrotation sweep and phase
distribution scripts. Postprocessing does not change the quantum circuit,
sampled angle errors, or phase outcomes for a fixed seed. Recovery probabilities
remain Monte Carlo estimates; success means the recovered order equals the
true order. The phase histogram itself is independent of the postprocessor.

Every CSV includes `postprocess_mode`, `ekera_frequency_bound`,
`ekera_smoothness_multiplier`, `ekera_order_bit_bound`, and
`ekera_cutoff_exponent`. Ekerå columns are blank for the other modes; a blank
order-bit bound under Ekerå means the default is inferred from `N`. Recovery
plot titles also identify the postprocessor and Ekerå settings. Default one-shot
filenames are retained; rescue outputs add `_rescue` and Ekerå outputs add
`_ekera_B..._c..._m..._cut...` to distinguish the settings (`mauto` denotes an
inferred order-bit bound).

All scripts write a PNG under `graphs/coherent_error/figures/` and the
underlying CSV rows under `graphs/coherent_error/data/` unless custom paths
are supplied. Terminal output is limited to the output paths and total elapsed
time. Omitting `--seed` uses fresh randomness; supplying it makes a run
reproducible.

## Control-Qubit Error Location Plots

These scans fix `(N, a, t)`, the postprocessor, and Pauli operators (X/Y/Z).
By default they insert one deterministic control error at each scanned
location. `--num-errors 2` instead scans ordered pairs and inserts both faults
in the same circuit run.
Both algorithms receive the same **one-based standard-circuit indices** and
the existing standard-to-Kitaev mapping. Other error models are disabled.
Success means the recovered order **equals the true multiplicative order**;
verified multiples and successful factorization alone do not count.

### Cases 1 and 2: `plot_order_recovery_vs_location.py`

This general entry point accepts `--case 1`, `--case 2`, and `--case 3`.
With one error it produces curves for cases 1/2 and heatmaps for case 3,
including `--region 3A|3B`. With two errors all three cases produce heatmaps.

Select `--case 1` (before CU) or `--case 2` (before SWAPs). The upper panel
shows both algorithms' recovery probabilities and no-error baselines against
the pre-SWAP standard wire index K. The lower panel shows
`P_standard - P_kitaev`: positive values favor standard.

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 11 --case 1 --pauli Z --method exact

python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 11 --case 2 --pauli Y \
  --method monte-carlo --trials 1000 --postprocess ekera
```

### Case 3: heatmaps

The three panels show standard, Kitaev, and standard-minus-Kitaev recovery
probabilities. The horizontal axis is post-SWAP standard wire K, and the
vertical axis is local gate index L. Both probability panels use the same
0–1 color scale; the difference scale is symmetric about zero.

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 11 --case 3 --region all --pauli X --method exact

python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 11 --case 3 --region 3B --pauli Y \
  --method monte-carlo --trials 10000 --postprocess ekera \
  --ekera-frequency-bound 3 --ekera-smoothness-multiplier 2
```

`--case` is required; select `--case 3` for heatmaps. For one error,
`--region all|3A|3B` defaults to all. It is only applicable to case 3.
Excluded cells are grey. L counts
every post-SWAP IQFT gate touching the wire, including either endpoint of a
controlled phase:

- 3A: `L <= t-K+1`, before or immediately before the final Hadamard;
- 3B: `L > t-K+1`, after that Hadamard, mapped before Kitaev measurement.

Every cell has the same thin grid. A thick dotted staircase separates 3A
and 3B; its light outline keeps it visible on dark and light cells. Later 3B
sites, `L >= t-K+3`, are recorded as `potentially_distinguishing` in the CSV;
these are the sites where X/Y faults can distinguish the implementations. The first
post-Hadamard site on each wire remains equivalent. For t=4, all 3B labels
are 8, 11, 12, 14, 15, 16, and only 12, 15, 16 can distinguish them. Z faults
preserve agreement at every mapped site. Equality of recovery probabilities
alone does not imply equality of the entire measurement distributions.

### Two-error heatmaps: `--num-errors 2`

The same script supports two faults in each run, with exactly the same
standard-to-Kitaev mapping. Use `--num-errors 2 --pauli X` for XX, or
`--num-errors 2 --paulis X Z` for X at error 1's location and Z at error 2's
location. `--paulis P1 P2` overrides `--pauli` in two-error mode. The default
remains one error, and existing one-error commands retain their behavior.

For cases 1 and 2, both algorithms and their difference are plotted as heatmaps:
**error 1's wire K1 is horizontal and error 2's wire K2 is vertical**.

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 6 --case 2 --num-errors 2 --paulis X Z \
  --method exact --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

For case 3, each axis indexes a list of original `(K,L)` sites. All 3A sites
come first, followed by all 3B sites; each group is ordered by K, then L.
There are `t*(t+1)/2` sites in 3A and `t*(t-1)/2` in 3B. With t=11, the
axes each contain 121 indices: 1–66 for 3A, 67–121 for 3B. Dotted vertical
and horizontal lines split the four blocks, labelled **error 1 / error 2**:

| | Error 1: 3A | Error 1: 3B |
|---|---|---|
| Error 2: 3B (upper) | 3A–3B | 3B–3B |
| Error 2: 3A (lower) | 3A–3A | 3B–3A |

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 6 --case 3 --num-errors 2 --pauli X \
  --method exact --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1

python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 6 --case 3 --num-errors 2 --paulis X Z \
  --method monte-carlo --trials 1000 --postprocess ekera
```

`--region all` shows all four combinations. `--region 3A` restricts **both**
errors to 3A, while `--region 3B` restricts both to 3B. With two errors,
two region values select the horizontal and vertical locations independently:

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --a 11 --bits 6 --case 3 --num-errors 2 --region 3A 3B \
  --pauli X --method exact --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

- `--region 3A 3B`: error 1 (horizontal) in 3A, error 2 (vertical) in 3B.
- `--region 3B 3A`: the reversed selection.
- `--region all 3B`: error 1 in either region, error 2 in 3B.
- One value still applies to both errors, and the default remains `all`.

Mixed selections produce rectangular maps. Each axis is renumbered from 1
over its own selected sites, retaining K-then-L ordering within each region.
For t=6, 3A–3B has 21 columns and 15 rows; reversing the selection gives
15 columns and 21 rows. Two values require `--case 3 --num-errors 2`.
With a fixed Monte Carlo seed, every retained pair uses the same samples as
in the full scan. Reordering sites for
display does not change their circuit insertion times. Circuit order still
controls execution, and error 1 precedes error 2 if both share exactly one site.

Same-wire and identical-site pairs are included by default. This is a study
of two faults, which can be on one standard wire or on different wires.
In exact mode, identical-site XX/YY/ZZ pairs cancel and recover the clean
distribution. Add `--distinct-qubits` to mask every same-wire pair, including
different L positions on that wire. Masked cells are grey and their numerical
values are empty in the CSV.

In the standard-minus-Kitaev panel, a **thin yellow outline around each block**
identifies plotted 3B–3B cells sharing `K1 == K2`, including both equal and
different L positions. Individual cells retain their ordinary thin grid.
This applies to 3B-only plots and the 3B–3B part of larger or rectangular
selections. Other cells keep the ordinary thin grid. The outline identifies
the same standard wire regardless of the Pauli pair; identical Pauli faults
at these locations cancel in the mapped Kitaev circuit. With
`--distinct-qubits`, these cells are masked instead of highlighted.

For identical Pauli operators, mirrored cells describe the same experiment;
they reuse one calculated probability or one Monte Carlo estimate. The full
matrix is still displayed. Mirrored Monte Carlo counts are thus shared,
while standard and Kitaev samples remain independent. Mixed Pauli assignments
are evaluated separately and are generally not symmetric.

Two-error output names include `errors2_XX`, `errors2_XZ`, etc. Every data
row records `axis_index1/2`, `k1/2`, `l1/2`, `pauli1/2`, `region1/2`, original
site labels and mapped Kitaev locations, plus the probability and uncertainty.
The additional `*_sites.csv` file maps each axis index back to its original
`(K,L)`, region, and diagram label. When the axes select different regions,
this CSV includes `error_number` and `axis` columns to distinguish the two
index lists. JSON metadata always includes separate `site_lookup1` and
`site_lookup2` lists and the `[rows, columns]` pair-grid shape. For equal
selections, the compact shared lookup CSV is retained. Override its path
with `--site-lookup-output`.

Exact mode, Monte Carlo, Ekerå settings, seed behavior, and elapsed-time
reporting apply to pairs as well as single faults. Monte Carlo `--trials`
is the number **per algorithm per pair**, not per individual error. Pair
scans have t² cells for cases 1/2, and t⁴ for case 3; starting with a smaller
t is useful for inspecting the layout before larger calculations. The CSV
contains the full matrix, even when symmetric computations were reused.

### Calculation and postprocessing options

- `--method exact` (default): compute numerical probabilities with no
  measurement sampling. Standard evolves its full joint state once per site;
  Kitaev enumerates all measurement branches with their conditional work
  states. Sum the probabilities of outcomes whose postprocessing returns the
  true order. Identical settings give identical plotted values; seed/trials
  are unused in this mode. No nonzero-probability branches are deliberately
  discarded.
- `--method monte-carlo`: standard evolves once per site and samples its
  resulting distribution; Kitaev samples full trajectories without enumerating
  a `2^t` distribution. `--trials` defaults to 1000 **per algorithm per site**,
  including the separately sampled clean baselines.
- `--seed` defaults to **None**, providing fresh randomness on every sampled
  run. Supply a nonnegative integer for reproducible estimates. Independent
  streams are keyed by algorithm and original fault location, so changing
  the selected region or algorithm ordering does not change a retained site's
  fixed-seed samples. The generated seed entropy is saved and can be supplied
  as `--seed` to reproduce a run that originally omitted it.
- Monte Carlo curves include 95% Wilson confidence bands. CSV data includes
  successes, trials, plug-in standard errors, and interval endpoints. Difference
  intervals use the independent-sample Newcombe construction. For difference
  rows, `trials` is the number **per algorithm**, and `successful_trials` is
  empty. Heatmaps show the point estimates; their uncertainties are in the CSV.
- `--postprocess one_shot|rescue|ekera` defaults to one_shot. Ekerå supports
  `--ekera-frequency-bound B` (default 10),
  `--ekera-smoothness-multiplier C` (default 10), and optional
  `--ekera-order-bit-bound M`. Classical recovery results are cached by outcome
  across all locations and algorithms. Large recovery-search bounds can make
  very different distributions give the same recovery probability.
- `--algorithm standard kitaev` is the default. Select either algorithm alone
  for a single probability plot without a difference panel.
- `--bits` defaults to `2*ceil(log2(N))+1`; it appears in titles, filenames,
  metadata, and terminal output. Use explicit `--bits` for controlled studies.
  Smaller t values are allowed and can have low or zero clean recovery.
- `--work-qubits` optionally pads the work register; the default extension is
  identity on labels at or above N.
- `--max-statevector-amplitudes` defaults to 8,000,000. **Standard Monte Carlo
  still requires the full standard statevector.** Selecting Kitaev alone can
  enable larger-t sampled runs. Exact mode additionally limits `2^t` to
  `--max-exact-outcomes` (default 262,144), which can be raised explicitly.

Figures default to `graphs/control_error/figures/`; numerical CSV and JSON
metadata default to `graphs/control_error/data/`. Override with `--output`,
`--data-output`, and `--metadata-output`. The default metadata path is the CSV
path with a `.json` suffix. Sampled filenames include the generated seed,
avoiding overwriting fresh unseeded runs. PNG and PDF figures are supported.

The CSV contains the original indices, region, diagram label, mapped Kitaev
position, recovery estimate, and uncertainty for every site, plus clean
baseline rows (`case=0`, `is_baseline=True`). JSON records the instance,
true order, t, work size, method, postprocessing parameters, seeds, allocation
limits, and elapsed time. The terminal reports case counts, progress, output
paths, and `time_taken_seconds`.

## Control-Error Probability Sweeps

`control_error/plot_order_recovery_vs_error_probability.py` compares standard
and Kitaev exact-order recovery as a function of independent control-error
probability **p per eligible site**. It runs Monte Carlo trajectories: every
trial draws a new fault configuration, samples the circuit's output, and
applies the selected classical postprocessor. The number of faults per trial
is unrestricted, with expected count `p * number_of_eligible_sites`.

```bash
python graphs/control_error/plot_order_recovery_vs_error_probability.py \
  21 --a 11 --bits 11 --pauli all \
  --min-p 0 --max-p 0.1 --num-points 11 --trials 1000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

The default expanded model uses **the complete original one-to-one mapping**,
as in the location plots. Every standard-numbered fault opportunity is retained
in Kitaev, including every 3B entry after its final H and before measurement:

| Region | Standard sites | Kitaev sites |
|---|---:|---:|
| Case 1: before CU, after preparation H | t | t |
| Case 2: after CU, before IQFT | t | t |
| Case 3A: before IQFT target rotations and final H | t(t+1)/2 | t(t+1)/2 |
| Case 3B: post-H control inputs / mapped before measurement | t(t-1)/2 | t(t-1)/2 |
| Total, with all cases selected | t²+2t | t²+2t |

For t=11, both circuits have 143 independent sampled opportunities. The 55
3B entries retain their original `(K,L)` labels; multiple entries on one
wire all map to its H-to-measurement gap. They are sampled independently
and applied in ascending original L order. Two mapped X faults can cancel;
their labels are not merged or discarded. Feedback rotations retain their individual logical slots, including
slots whose previously measured bit is zero, matching the current error
location convention. This is an expanded feedback model; compiling all
feedback into one rotation per round would define a different site count.
Additional preparation-gate, SWAP, work-register, and classical readout noise
are excluded; the mapped 3B Pauli faults before measurement are included.

- `--cases 1 2 3` is the default. Supply any subset to enable those cases
  together, e.g. `--cases 1 3` or `--cases 3`. `--case` is an alias.
- With case 3 enabled, `--region all|3A|3B` optionally restricts its sites.
  `--cases 3 --region 3B` applies every selected 3B opportunity in both circuits,
  with the original mapping in expanded Kitaev. Other selected cases still receive noise.
- At each site, identity occurs with probability `1-p`. `--pauli X|Y|Z`
  applies that operator with probability p. `--pauli all` instead assigns
  probabilities `p/3` to X, Y, and Z, independently at each site and on each
  trial. It produces one curve for the mixed channel, rather than an average
  of three curves with a globally fixed Pauli.
- The default grid includes 11 values from 0 to 0.1, inclusive. Use
  `--min-p`, `--max-p`, and `--num-points`, or an explicit list such as
  `--probabilities 0 0.001 0.01 0.05`. All p values must lie in [0,1].
- `--trials` defaults to 1000 **per algorithm per p**. A clean sampled
  baseline at p=0 is always included; it reuses the p=0 trials when that
  value is already on the grid. Success means recovering the true order
  exactly. It is not a cumulative success rate over repeated attempts.
- `--postprocess one_shot|rescue|ekera` and all three Ekerå parameters work
  as in the location plots. The default is `one_shot`.
- `--algorithm standard kitaev` compares both, including a lower
  standard-minus-Kitaev panel. Negative values favor Kitaev. Select a single
  algorithm to plot only its recovery curve. Probability bands use 95%
  Wilson intervals; differences use independent-sample Newcombe intervals.
- `--seed` is omitted by default, giving fresh randomness. The generated
  entropy is saved and printed; supplying it as `--seed` reproduces the
  run. Fixed-seed results for a retained p are independent of grid filtering
  and algorithm ordering. Fault and quantum sampling use separate streams,
  and standard and Kitaev trials are independent.

For efficiency, each trajectory draws a uniform modular eigenphase `s/r`
once and retains it throughout the circuit. Starting the work register in
`|1>` and applying only control-register Pauli noise makes this reduction
equivalent to tracing out the full modular work register. It preserves
controlled-phase error propagation and Kitaev's adaptive measurement
history. The true order is computed classically for this diagnostic and for
checking recovery. This is a simulation shortcut, not a factoring procedure.
Standard still evolves `2^t` control amplitudes per trajectory; Kitaev uses
two. `--max-statevector-amplitudes` defaults to 8,000,000, and selecting
Kitaev alone avoids the standard control-statevector memory cost.

The upper panel includes sampled clean baselines. Even when the underlying
distributions agree (p=0, or the pure-Z comparison in the expanded model), the
independently sampled curves can differ within Monte Carlo uncertainty.
Additional sites alone do not guarantee lower recovery: placement, Pauli
type, and multiple-fault cancellation matter.

Figures are saved in `graphs/control_error/figures/`, and CSV/JSON files in
`graphs/control_error/data/`. Override these with `--output`, `--data-output`,
and `--metadata-output`. Default names include the instance, enabled cases,
region, Pauli model, probability grid, postprocessor, trials, and seed.
CSV rows contain counts, estimated probabilities and intervals, eligible
site counts by region, and expected and sampled fault counts. JSON includes
the complete eligible-site lists, noise convention, seed, Ekerå settings,
sampling backend, and elapsed time. The terminal prints counts separately
for cases 1, 2, 3A, and 3B for each circuit, progress, and total elapsed time.

### Compiled Kitaev feedback for probability sweeps

`--kitaev-model expanded|compiled` selects the Kitaev circuit and error-slot
convention. The default `expanded` preserves the complete original mapping,
including separate case-2 and first-3A opportunities and every original 3B
opportunity at its mapped H-to-measurement gap.
The model choice is available in `plot_order_recovery_vs_error_probability.py`
and the initial-slope tool below. The position-scan CLI and circuit mapping
retain their existing behavior.

`--kitaev-model compiled` combines all conditional phase rotations in each
round into a single feedback rotation, using the already measured lower bits.
Each eligible gap receives one independent Bernoulli(p) fault opportunity:

```text
First executed round j=t:
H_prep -- error -- CU -- error -- H_final -- measurement

Remaining rounds j<t:
H_prep -- error -- CU -- error -- R_feedback -- error -- H_final -- measurement
```

No separate error opportunities are added before preparation or between the
final H and measurement in compiled mode. The final H followed immediately
by ideal Z measurement is equivalent to ideal X-basis measurement after
the preceding operations. Expanded mode continues to apply every mapped 3B
fault before measurement. The merged feedback gate is retained in every round
j<t even when its angle is zero. Thus the number of eligible gaps does not
depend on the sampled measurement history. This is a specified compiled-gate
noise model; it does not include pulse durations or idle-time noise.

With all cases selected, the counts are:

| Circuit/model | Eligible sites |
|---|---:|
| Standard (both options) | t(t+2) |
| Kitaev, expanded | t(t+2) |
| Kitaev, compiled | 3t-1 |

For t=11, the counts are 143, 143, and 32 respectively. Choosing `compiled`
changes the Kitaev fault opportunities and their placement around the merged
rotation. It preserves the standard circuit and its noise model.

The case filters select a **union of gaps** in compiled mode:

- Case 1 selects H_prep-to-CU: t gaps.
- Case 2 selects CU-to-feedback, or CU-to-H in the first round: t gaps.
- Case 3A selects CU-to-feedback and feedback-to-H, or CU-to-H in the first
  round: 2t-1 gaps.
- Cases 2 and 3A overlap in t gaps. Selecting both samples each shared gap
  once. Count reports attribute the shared gap to case 2 when enabled;
  metadata retains both labels in `region_aliases`.
- Case 3B has no eligible compiled gaps. Selecting only `--cases 3 --region 3B`
  leaves compiled Kitaev clean. Expanded mode retains all t(t-1)/2 original
  mapped 3B opportunities for the same selection.

For example, compare standard with compiled Kitaev at a fixed base:

```bash
python graphs/control_error/plot_order_recovery_vs_error_probability.py \
  21 --a 11 --bits 11 --pauli X --kitaev-model compiled \
  --min-p 0 --max-p 0.1 --num-points 11 --trials 1000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Use `--base-mode all` in place of `--a 11` to average over bases. X, Y, Z,
uniform mixed noise, Ekerå parameters, confidence intervals, and optional
seeding work in both models. With the same seed, standard's sampled results
remain identical between models. The reduced number of Kitaev faults changes
its noisy distribution, including for pure Z; Z agreement between the two
circuits is a property of the expanded comparison, not a constraint on the
compiled comparison.

Plots identify the selected model. Compiled default filenames include
`kitaev_compiled`, avoiding collisions with expanded runs. CSV rows and JSON
metadata record `kitaev_model`. Compiled Kitaev eligible-site metadata uses
the native round and gap, with an explicit description and any shared case
labels; it does not assign an artificial standard-circuit rotation index to
the merged gate. The terminal prints the model, unique site counts by case,
and elapsed time.

Expanded mode remains at version 2: default filenames include `modelv2` and
CSV/JSON record `noise_model_version: 2`. Its complete 3B mapping is unchanged.
Compiled mode now uses version 3, with `modelv3` filenames and no
H-to-measurement error gap. Compiled version 2 included that gap and represents
a different policy. Combined slope figures use version 3 and metadata
`model_versions` records the version of each curve. Expanded outputs predating
version 2 omitted 3B faults (88 sites at t=11) and must be regenerated for the
original mapping. The deterministic error-location architecture retains its
complete 3B mapping and is unchanged.

## Averaging Control-Error Plots over Coprime Bases

Both control-error tools accept `--base-mode all` to average **every plotted
point** over the finite base set
`A(N) = {a : 2 <= a <= N-2 and gcd(a,N)=1}`. The trivial bases 1 and N-1
are excluded, as in the repository's other base-averaged diagnostics. Every
eligible base has equal weight:

`mean P(point) = sum(P_a(point) for a in A(N)) / len(A(N))`.

For N=21, the ten bases are 2, 4, 5, 8, 10, 11, 13, 16, 17, and 19.
Each base is simulated and postprocessed separately; its own true order
determines whether recovery succeeded. This averages success probabilities,
not measurement bit strings, recovered orders, or circuit states. The
standard-minus-Kitaev panels show the difference of these averages.

Use `--base-mode all` **without `--a`**. The existing default
`--base-mode fixed --a A` retains the single-base behavior. All-base mode
also works for one-error case-3 maps, two-error maps, mixed region selections,
and `--distinct-qubits` masks.

Exact location curves averaged over all bases:

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --base-mode all --bits 6 --case 1 --pauli X --method exact \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

A two-error heatmap with the same averaging:

```bash
python graphs/control_error/plot_order_recovery_vs_location.py \
  21 --base-mode all --bits 4 --case 3 --num-errors 2 --region 3B \
  --pauli X --method exact --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Independent per-site probability sweep averaged over all bases:

```bash
python graphs/control_error/plot_order_recovery_vs_error_probability.py \
  21 --base-mode all --bits 11 --pauli all \
  --min-p 0 --max-p 0.1 --num-points 11 --trials-per-base 1000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

In Monte Carlo mode, `--trials` and its alias `--trials-per-base` specify the
number **per base, algorithm, and point**. Thus N=21 with 1,000 trials per
base uses 10,000 trials per averaged point per algorithm. All bases are
exhausted; the program does not randomly choose a subset of bases. Runtime
therefore grows with the number of eligible bases. Exact location mode
computes every base's numerical recovery probability and takes their
arithmetic mean; the trial count is unused.

Monte Carlo base strata use independent streams. The standard error of the
mean is `sqrt(sum(SE_a^2))/base_count`; this includes within-base measurement
and fault sampling uncertainty. Since the finite base set is exhausted,
between-base heterogeneity does not add base-selection sampling variance.
Wilson interval deviations combine in quadrature (the stratified MOVER
construction) to give approximate 95% intervals, with independent-sample
differences. Fixed-base mode retains its original Wilson/Newcombe intervals.

The optional seed controls the entire averaged run. Each base's stream is
keyed by its value, so it is independent of the other bases and reproducible
from the saved root entropy. Site/pair symmetry, selected-region filtering,
probability-grid filtering, and algorithm ordering retain their seed
behavior. Omit the seed for fresh Monte Carlo randomness.

Titles identify the number of bases averaged. Default output filenames use
`bases_all` in place of `aA`. JSON metadata records the ordered base list,
per-base true orders and seeds in `base_records`, weighting, trial counts,
and confidence-interval construction. Averaged CSV rows leave `a` and
`true_order` empty, add `base_mode`, `base_count`, and `trials_per_base`,
and report the total `trials` and `successful_trials` across bases.
`base_success_probabilities` and `base_successful_trials` are JSON arrays
aligned with the metadata's ordered `bases` list. These retain each base's
contribution, including clean baselines. Exact rows have no sampled counts,
difference rows have no success count, and masked cells retain empty
numerical values.

## Initial Recovery Slopes versus Phase-Bit Count

`control_error/plot_initial_slope_vs_control_qubits.py` sweeps t and computes
the exact initial recovery-loss rate for each circuit:

`L_A(t) = -dP_A(t,p)/dp at p=0 = sum_i [P_clean(t) - P_single_fault_i(t)]`.

Only clean and single-fault circuits are required. There is no p grid,
finite-difference fit, seed, or Monte Carlo trial count. Every nonzero
output probability is included in the numerical calculation. The upper
panel plots L for standard and the selected Kitaev models; the lower panel
plots `L_standard / L_Kitaev`. Larger positive L means stronger initial
degradation. The signed derivative `P'(0)=-L` is also exported.

```bash
python graphs/control_error/plot_initial_slope_vs_control_qubits.py \
  21 --base-mode all --min-bits 6 --max-bits 12 --bits-step 1 \
  --kitaev-model expanded compiled --pauli X \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Use `--a 11` in place of `--base-mode all` for one fixed base. The default
model is `expanded`; select `compiled` alone or supply both values to compare
them in one figure. Standard is calculated once per base and t, and shared
between the model comparisons. The noise opportunities match the probability
sweeps exactly, including expanded duplicate labels, compiled shared gaps,
retained zero-angle compiled rotations, all mapped expanded 3B faults, and
the absence of an H-to-measurement error gap in compiled mode.

Range controls are `--min-bits`, `--max-bits`, and `--bits-step`. The maximum
is included if reached by the step. Defaults use t from
`max(2, default_num_phase_bits(N)-5)` through `default_num_phase_bits(N)+1`;
for N=21 this is 6 through 12. Alternatively use an explicit list such as
`--bits-values 5 7 9 11`, without the range options. Here t means standard
control qubits or Kitaev phase-estimation rounds; N and its work-register
dimension stay fixed.

All-region X noise has the following counting references:

| Circuit/model | Total sites | Guaranteed harmless X slots removed | Remaining candidate X sites |
|---|---:|---:|---:|
| Standard | t(t+2) | 2t+1 | t²-1 |
| Kitaev, expanded | t(t+2) | 2t+1 | t²-1 |
| Kitaev, compiled | 3t-1 | 2t | t-1 |

For t>1, the resulting standard/Kitaev count ratios are
`1` for expanded and `t+1` for compiled. They are overlaid as
**equal-sensitivity references**, not predictions that every candidate X
site causes the same loss. Additional sites may be harmless for a particular
instance or postprocessor, and individual faults can change recovery by
different amounts. Expanded's count ratio is one because the complete
original opportunity set, including 3B multiplicities, is used in both
circuits. Compiled's remaining candidate gaps are the t-1 CU-to-feedback
gaps; its preparation-to-CU and pre-H gaps are harmless for X, and it has
no post-H error gap.

`--cases` and `--region` select the same site sets as in the probability
sweep, and the count reference is recalculated for that selected set. For
example, case-3-only references differ from the all-region formulas. X is
the default; Y, Z, and `--pauli all` are also supported. Mixed-channel slopes
average the three single-Pauli losses at each site. Count-reference overlays
are omitted for these other Pauli models.

With `--base-mode all`, each base's slope is calculated using its own true
order and the chosen postprocessor. The slopes are averaged with equal base
weights before taking their ratio. This is the derivative of the
base-averaged success curve; it is not the mean of per-base ratios. The
finite base set remains `2 <= a <= N-2` with `gcd(a,N)=1`. `--postprocess`
and all Ekerå parameters apply as in the other tools.

Ratios with a Kitaev loss rate within `--zero-slope-tolerance` of zero
(default 1e-10) are left undefined, with empty CSV ratio cells and breaks in
the plotted ratio curves. This includes t=1 and can also occur when the
postprocessor recovers the order from every outcome. The computed loss
rates and the reason for an undefined ratio are retained.

The calculation sums uniformly over the modular eigenphases and evolves
the coherent control register. For a single Kitaev fault before CU, before
feedback, or before final H, deferring intermediate measurements gives an
equivalent coherent insertion. Every mapped expanded 3B fault is represented
at the earliest post-H coherent site on that wire, regardless of its original
L; its multiplicity is retained in the sum. Compiled mode has no post-H
readout fault. These results are cached across the models;
separate expanded opportunities are still counted separately in the sum.
The deferral is checked against full modular-work branch enumeration in
the tests. Guaranteed harmless X faults reuse the clean result exactly.
`--max-statevector-amplitudes` limits the `2^t` control state, and
`--max-exact-outcomes` limits exhaustive outcome classification at the largest
t. The full modular work-register state is not allocated by this tool.

Default outputs use the instance, base mode, t values, Pauli, cases, regions,
models, and postprocessing parameters in their filenames:

- PNG in `graphs/control_error/figures/`;
- slope/ratio CSV in `graphs/control_error/data/`, including clean recovery,
  site counts, counting references, and each region's contribution;
- `_by_base.csv`, retaining individual-base slopes and ratios;
- `_sites.csv`, retaining every single-Pauli site's success probability,
  loss, mixture weight, original index or compiled native gap, and region;
- JSON recording the configuration, base list and orders, exact method,
  reference assumptions, limits, and elapsed time.

Override paths with `--output`, `--data-output`, `--base-data-output`,
`--site-data-output`, and `--metadata-output`. The terminal reports progress,
calculated slopes and ratios, output paths, and `time_taken_seconds`.

## Average X-Error Loss Ratio Versus Phase-Bit Count

`control_error/plot_average_loss_ratio_vs_control_qubits.py` plots

```text
Q(t) = [L_std(t)/(t^2-1)] / [L_Kit(t)/(t-1)]
L_std(t)/L_Kit(t) = (t+1)*Q(t).
```

Here `L=-P'(0)` is the exact initial recovery-loss rate, summed over
single-fault locations. Standard has `t^2-1` candidate X-error sites and
compiled Kitaev has `t-1`, after removing the structurally harmless sites.
The averages include any remaining sites whose loss happens to be zero for
the selected instance or postprocessor. The compiled circuit has merged
feedback gates and excludes the H-to-measurement gap.

```bash
python graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py \
  21 --base-mode all --min-bits 6 --max-bits 15 --bits-step 1 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

Use `--a 11` in place of `--base-mode all` for a fixed base, or use
`--bits-values 6 8 10 12` instead of the range options. Range defaults and
memory/outcome limits in exact mode match the initial-slope tool above. Compiled mode,
X errors, and all cases are fixed by this script, so no `--kitaev-model`,
`--pauli`, or `--cases` argument is needed. No p is required.

The default `--method exact` reuses the exact slope engine for both circuits. It
classifies all `2^t` outcomes and uses coherent control-state deferral;
computation cost grows with t and with the number of standard fault sites.
Quantum distributions are evaluated once per order, eigenphase and fault,
then reduced against each same-order base's own success mask. Only scalar
probabilities are retained; full distribution arrays are discarded after
reduction. This optimization also applies to the initial-slope script.

In all-base mode, each base is evaluated with its own true order, and the
standard and Kitaev loss rates are averaged equally before dividing by
their respective site counts and forming Q. It does not average per-base
ratios or discard bases whose individual Kitaev loss rate is zero. A common
positive `P0(t)` normalization cancels from Q, so no `--normalize-p0` flag is
needed for this plot.

### Sequential Monte Carlo

For larger t, select `--method monte-carlo`:

```bash
python graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py \
  21 --base-mode all --min-bits 10 --max-bits 30 --bits-step 2 \
  --method monte-carlo --trials 20000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

`--trials` defaults to 10000 samples per base. All eligible bases are still
included. Bases sharing an order reuse the same quantum samples, and each
base applies its own postprocessor. The seed defaults to `None`, giving
fresh samples on each run. Add `--seed 123` to reproduce a run; the generated
seed entropy is also saved. `--batch-size` (default 1024) controls how many
trajectories are held at once. Sampling options require Monte Carlo mode.

Each trial draws a uniform eigenphase and one uniform candidate X-error
site for each circuit. Clean, standard-error, and compiled-error outcomes
use shared uniform random numbers to estimate paired recovery losses.
Those mean losses are unbiased estimates of the per-candidate-site losses;
their ratio Q is a consistent estimate with finite-sample ratio bias.
No finite error probability or numerical slope fit is used.

The standard sampler executes the original single-X circuit one measured
bit at a time. A post-H case-3B X changes the bit used only by rotation gates
at/after its actual original slot, and flips the final reported bit. It is
not replaced by Kitaev's post-H mapping. The compiled sampler preserves its
single feedback gate and excluded measurement gap. Conditional path masses
are checked against full coherent circuit distributions at small t.
There is no frequency-window truncation or full `2^t` statevector.
Sampling storage is polynomial in t and batch size, with a bounded cache of
postprocessing results. Exact outcome and amplitude caps do not apply in
this mode; numerical arithmetic still uses floating-point precision.

The plot shows **pointwise approximate 95% Fieller confidence intervals**
for Q. Covariance includes paired clean/error outcomes and shared samples
within each order group. Independent order-group variances are weighted by
the square of their eligible-base fractions; same-order bases are not
counted as independent observations. If the denominator's interval includes
zero, Q's interval is reported as unbounded and no finite error bar is drawn.
These intervals describe Monte Carlo uncertainty, not a simultaneous bound
over all t or an asymptotic proof.

Monte Carlo CSVs include per-site mean standard errors, mean-loss intervals,
the paired covariance, and `q_ci95_low`, `q_ci95_high`, `q_ci_bounded`, and a
reason when the interval is undefined. The `_sites.csv` companion records
sampled candidate-site counts per order group rather than exhaustive
per-site recovery probabilities. Files include method, trial count, seed
selection and batch size in their names so exact and sampled results do not
overwrite one another. Seeded reproducibility assumes the same settings,
including batch size. At t=1, the site-count file contains only its header.

Optionally add `--reference-c 0.5` to draw a horizontal reference for c.
The script prints `minimum_over_plotted_t`, the smallest defined value over
the selected finite grid. This is a finite-range diagnostic; the reference
line and observed minimum do not prove an asymptotic lower bound. If the
Kitaev loss rate is positive and `Q(t) >= c > 0` for all sufficiently large
t, then the slope ratio is at least `c*(t+1)`, establishing an Omega(t)
lower bound. If Q is also bounded above by a constant, the ratio is Theta(t).

At t=1 there are no candidate sites, so Q is undefined. Q is also undefined
when the absolute Kitaev total loss rate is at most
`--zero-slope-tolerance` (default `1e-10`). These points become gaps in the
plot and empty CSV values, with a reason recorded. A zero standard loss
with nonzero Kitaev loss remains a defined zero. Signed losses are preserved;
the lower-bound interpretation requires a positive Kitaev loss rate.

Outputs include a PNG in `graphs/control_error/figures/` and a CSV with Q,
both per-site means, both total loss rates, and the slope ratio. Companion
`_by_base.csv`, `_sites.csv`, and JSON files go in `graphs/control_error/data/`.
Default names start with `average_loss_ratio_` and include the base selection,
t values, postprocessing, optional reference c and nondefault tolerance.
The model version is recorded in metadata and filenames without a version label in the plot.
Override paths with `--output`, `--data-output`, `--base-data-output`,
`--site-data-output`, and `--metadata-output`. The terminal prints each
loss rate, Q, progress, observed minimum, and total elapsed time. This script
replaces the former compiled-loss-per-site plot.

## Average Loss Ratio Across N with Random Bases

`control_error/plot_average_loss_ratio_vs_number.py` reads a fixed JSON list
of N values, then sets `L=ceil(log2(N))` and `t=2L+1` for each point. Integer
arithmetic uses `(N-1).bit_length()`, including the correct value when N is
a power of two. This studies increasing instance size at the usual phase
precision; changing N also changes the order distribution and instance
properties.

```bash
python graphs/control_error/plot_average_loss_ratio_vs_number.py \
  --numbers-file graphs/config/control_error_numbers.json \
  --trials 20000 --postprocess ekera \
  --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1 --reference-c 1
```

The default config contains ten randomly selected distinct-prime semiprimes,
one at each bit length L=5,...,14. The N values are fixed in the file; the
generation seed recorded there is separate from the optional Monte Carlo
seed. To replace the instances, edit the `numbers` array or pass another
`--numbers-file` using the same format:

```json
{"numbers": [21, 55, 77, 209, 481, 917, 1437, 2863, 5095, 10307]}
```

| N | L | t |
|---:|---:|---:|
| 21 | 5 | 11 |
| 55 | 6 | 13 |
| 77 | 7 | 15 |
| 209 | 8 | 17 |
| 481 | 9 | 19 |
| 917 | 10 | 21 |
| 1437 | 11 | 23 |
| 2863 | 12 | 25 |
| 5095 | 13 | 27 |
| 10307 | 14 | 29 |

`--trials` defaults to 10000 **total paired trials per N**, rather than per
base. Each trial independently draws a uniform coprime base with replacement
from `2 <= a <= N-2`. Rejection sampling avoids listing every eligible base.
The base, eigenphase, and measurement uniforms are shared by the clean,
standard-error, and Kitaev-error branches. Error locations are selected
uniformly and **independently** for standard, expanded Kitaev, and compiled
Kitaev, using separate random-number streams. There is no paired original
site draw between standard and expanded.

Both models are included by default. Use `--kitaev-model expanded`,
`--kitaev-model compiled`, or `--kitaev-model expanded compiled` to select
curves. Each original expanded 3B opportunity remains separately selectable,
then maps to its prescribed post-H Kitaev gap. The compiled circuit retains
one merged feedback gate and excludes the H-to-measurement gap. Candidate X
site counts and ratio relations are:

| Model | Standard sites | Kitaev sites | Slope ratio |
|---|---:|---:|---|
| Expanded | `t^2-1` | `t^2-1` | `Q` |
| Compiled | `t^2-1` | `t-1` | `(t+1)*Q` |

All three cases are included, omitting only the structurally harmless X
sites. The ratio is formed after averaging paired recovery losses over all
random-base trials; individual base ratios are not averaged. The estimator
converges to the corresponding uniform all-base-average Q without requiring
every base to appear in a finite run.

The plot shows pointwise approximate 95% Fieller intervals. Here each trial
has a fresh base and independent quantum draws from other trials, so the
sample covariance includes variation in base selection, eigenphase,
measurement and error location. Grouping trials with the same order only
batches computation; it does not duplicate a trajectory as another
independent observation. Clean and standard samples are shared between model
comparisons; error bars are pointwise for each curve, not an interval for
their difference. Ratios with unresolved denominators are explicitly marked
undefined or as having unbounded confidence intervals.

The sampler uses exact reference orders. It factors N and phi(N) once per
point, then finds each sampled base's order by stripping prime factors from
phi(N) with exact modular-power tests. Orders are cached by base. This avoids
repeated multiplication up to r for every base. The factorization routine
uses trial division for moderate-size simulation instances; it does not
remove the classical reference-order cost for arbitrarily large N.

`--seed` is omitted by default. Set it to reproduce a run with the same
settings, including `--batch-size` (default 1024). Adding other N values or
selecting a different subset of models leaves a given seeded point's random
streams unchanged. No p, phase-bit count, or full-statevector limit is needed.
The existing postprocessing modes and Ekerå B, c and m flags are supported.

The horizontal axis defaults to t; `--x-axis N` uses a logarithmic N axis.
One scatter point is retained per N, including when several instances have
the same t. `--reference-c` adds an optional positive horizontal reference.
A finite sample of N values supplies numerical scaling evidence, not a
uniform asymptotic lower-bound proof.

Outputs start with `average_loss_ratio_vs_number_`:

- PNG in `graphs/control_error/figures/`.
- CSV with N, L, t, model, mean losses, Q, slope ratio, uncertainty, eligible
  base count, and number of distinct sampled bases.
- `_bases.csv` with sampled base counts and exact orders; counts sum to
  `--trials` for each N.
- `_sites.csv` with sampled original opportunities and coherent sampling
  equivalents. Counts sum to `--trials` separately for standard and each
  selected Kitaev model; the standard histogram is shared across comparisons.
- JSON with numbers, model settings, seed entropy, factorization and order
  diagnostics, sampling rules, and elapsed time.

Override paths with `--output`, `--data-output`, `--base-data-output`,
`--site-data-output`, and `--metadata-output`. The terminal prints progress,
N/L/t, Q and its interval for each model, sampled-base coverage, and total
`time_taken_seconds`.

## Comparing X and Z Control Noise

Four control-error plotting scripts accept multiple Pauli selections. A
single `--pauli X` keeps the existing X calculation and figure layout;
omitting `--pauli` still defaults to X. `--pauli Z` selects pure Z noise,
and `--pauli X Z` overlays separate X and Z experiments. In the probability
and exact-slope tools, `--pauli all` still means the uniform X/Y/Z channel,
rather than three separate pure-Pauli experiments. Those two tools also
retain individual Y support. Q plots support X and Z.

In the recovery-versus-p plot, Standard curves are blue and Kitaev curves
are orange. For combined X/Z plots, solid lines with circle markers denote
X, and dashed lines with square markers denote Z. The lower difference
panel uses purple for X and green for Z, with the same line styles, so its
colors are distinct from the circuit colors in the upper panel.

The initial-slope plot uses the same circuit colors: blue for Standard and
orange for either Kitaev model. Its slope-ratio panel and both Q plots use
purple for X and green for Z. Combined diagnostic plots use solid lines
for X and dashed lines for Z, with square markers for expanded Kitaev and
triangles for compiled Kitaev. Reference lines in Q plots are gray.

```bash
# Recovery versus p: four curves, plus an X and a Z difference curve.
python graphs/control_error/plot_order_recovery_vs_error_probability.py \
  21 --a 11 --bits 11 --pauli X Z --kitaev-model compiled \
  --min-p 0 --max-p 0.1 --num-points 11 --trials 1000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1

# Exact loss rates at p=0 and their standard/Kitaev ratios, for both Paulis.
python graphs/control_error/plot_initial_slope_vs_control_qubits.py \
  21 --base-mode all --min-bits 6 --max-bits 12 \
  --pauli X Z --kitaev-model expanded compiled \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1

# Fixed-N Q: use --method monte-carlo --trials 20000 for larger t.
python graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py \
  21 --base-mode all --min-bits 6 --max-bits 15 --pauli X Z --method exact \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1

# Configured N values, t=2*ceil(log2(N))+1, and random bases per trial.
python graphs/control_error/plot_average_loss_ratio_vs_number.py \
  --numbers-file graphs/config/control_error_numbers.json --pauli X Z \
  --kitaev-model expanded compiled --trials 20000 \
  --postprocess ekera --ekera-frequency-bound 0 --ekera-smoothness-multiplier 1
```

With all cases and regions enabled, the potentially harmful site counts are:

| Pauli | Standard | Expanded Kitaev | Compiled Kitaev |
|---|---:|---:|---:|
| X | `t^2-1` | `t^2-1` | `t-1` |
| Z | `t(t+5)/2` | `t(t+5)/2` | `3t-1` |

For standard Z, cases 1 and 2 contribute t each and case 3A contributes
`t(t+1)/2`. All `t(t-1)/2` case-3B Z sites are structurally harmless: Z
commutes through the remaining controlled phases to computational-basis
measurement. Every compiled gap is potentially harmful for Z: t before CU,
t directly after CU, and `t-1` additional gaps after feedback. The shared
case-2/3A gap counts once; there is still no H-to-measurement opportunity in
compiled mode. Potentially harmful sites with zero or negative loss for a
particular instance remain in the averages.

For each Pauli separately, define `L=-P'(0)`, `mu=L/n_candidate`, and
`Q=mu_std/mu_Kit`. The exact-slope ratio panel overlays candidate-count
references; these assume equal mean loss per candidate site and do not
replace the calculated slopes. The full-case compiled relations are
`L_std,X/L_Kit,X=(t+1)*Q_X` and
`L_std,Z/L_Kit,Z=t(t+5)/(2(3t-1))*Q_Z`. Both expanded count factors are 1.
Expanded Z has identical standard/mapped single-site distributions, giving
exact Q_Z=1 when the denominator is nonzero. Independent location draws
can produce Monte Carlo fluctuations around 1. In compiled mode the wire
multiplicities differ, so Q_Z need not equal 1.

Z sampling commutes each pre-H error to that wire's H, changes its
conditional measurement probability, and carries the sampled bit through
all subsequent feedback. Post-H Z errors have no probability effect.
The exact calculation reuses each wire's Z propagator across equivalent
opportunities, preserving their multiplicities. As for X, the sequential
Monte Carlo backend uses the full output distribution with no frequency
window or `2^t` statevector. Small complete circuit distributions validate
both the standard and compiled Z samplers.

Trial counts apply separately to each Pauli: per base/circuit/p for the
probability sweep, per base/order-group/t for fixed-N Q, and total per N
for random-base Q. Error locations remain independent between standard
and every Kitaev branch, including expanded. With a fixed seed, each
Pauli's numerical results match running it alone with that seed. Shared
randomness between Pauli series introduces correlation; confidence bands
and intervals describe each curve, not differences between X and Z.

All existing base selection, postprocessing, model selection, bit ranges,
p grids, output overrides, and elapsed-time output remain available. Seeds
are omitted by default. The random-N config file is unchanged.
Combined figures and default filenames identify the selected Paulis.
Every combined CSV table includes a `pauli` column, including sampled-base
and location audits; counts sum to `--trials` per N and Pauli in the
random-base sweep. JSON stores each experiment under `pauli_results`,
its Pauli-specific site counts and ratio relations, plus the saved seed
entropy and total elapsed time. Generic `*_candidate_sites` columns refer
to the selected Pauli. Existing `*_candidate_x_sites` columns keep their
original X counting meaning for compatibility. Undefined ratios and
unbounded Monte Carlo confidence intervals remain explicitly marked.

## Control-Error Phase-Estimation Distributions

`control_error/plot_phase_estimation_distribution.py` compares the raw
measured phase distribution for a fixed N, eligible coprime base a, and t.
It uses the same native Standard error sites and compiled Kitaev gaps as
the recovery-versus-p plots. It is a separate script and does not change
those plotting or sampling modules.

```bash
python graphs/control_error/plot_phase_estimation_distribution.py \
  21 --a 11 --bits 11 --pauli X Z \
  --probabilities 0.01 0.05 --trials 100000
```

The noisy curves always use Monte Carlo. Each trial independently draws
an eigenphase s/r uniformly, samples a Bernoulli fault at every selected
native opportunity, and samples a complete measurement outcome y. Every
active fault receives the chosen Pauli. Multiple faults are allowed in a
trial, and structurally harmless sites remain in the noise catalogue.
Standard and Kitaev use independent random streams, including independent
fault patterns. Trial counts are per circuit, per Pauli, per p. The seed
is omitted by default; add `--seed 123` to reproduce a run. Selecting other
Paulis or p values does not change an existing seeded series.

Both X and Z are selected by default. `--pauli X` or `--pauli Z` selects one
row. `--probabilities` accepts one or more p values and defaults to 0.01.
One figure is produced for each p. Each row has:

| Left panel | Right panel |
|---|---|
| Standard (blue), compiled Kitaev (orange), and a common noiseless reference (gray) | Standard minus Kitaev bin probabilities; purple for X, green for Z |

The horizontal axis is the estimated phase `y/2^t`. The distribution is
the marginal for the modular work input |1>, averaged uniformly over all
s/r. It is not conditioned on successful recovery. Classical postprocessing
does not enter, so this script has no Ekerå B/c/m settings or base averaging.
`--bits` defaults to `2*ceil(log2(N))+1`.

All three cases and both case-3 regions are enabled by default. `--cases`
and `--region` apply the existing native-site filters. With all enabled,
Standard has `t(t+2)` opportunities and compiled Kitaev has `3t-1`. Compiled
feedback rotations retain zero-angle gates; shared case-2/3A gaps count
once. There is no compiled H-to-measurement fault opportunity.

The batched backend evaluates exact conditional path probabilities within
floating-point precision, without constructing a `2^t` noisy statevector.
For Standard X errors, each post-H bit flip acts at its actual original
IQFT slot and affects only the later controlled phases. Multiple flips
retain their intervening gate effects. Before-H Z faults shift the phase;
after-H Z faults have no probability effect. Small complete coherent and
full modular work-register distributions validate multi-fault propagation
for both circuits. The finite histograms still have Monte Carlo error.

The common clean reference defaults to `--reference-method auto`. For at
most `--max-exact-reference-outcomes` outcomes (default `2^18`), an analytic
order-coset geometric sum evaluates the exact noiseless probabilities.
Above that limit, the reference uses a separate clean Monte Carlo sample
of `--trials` outcomes. The legend and JSON identify which method was used.
Choose `--reference-method exact` or `monte-carlo` to require one method.

The default view is raw, with each discrete y in its own bin.
`--bins 256` sums adjacent probabilities into 256 bins using
`bin=floor(y*bins/2^t)`, including all outcomes. Exact integer arithmetic
preserves bin assignments for bit counts beyond machine-word precision.
The vertical axis then shows probability mass per bin. `--max-bins`
(default `2^18`) guards plot/CSV size; for larger t, specify `--bins`.

Gaussian display smoothing is optional:

```bash
python graphs/control_error/plot_phase_estimation_distribution.py \
  21 --a 11 --bits 11 --pauli X Z --probabilities 0.01 0.05 \
  --trials 100000 --distribution-style smooth --smooth-sigma-bins 2
```

`--distribution-style raw` retains the original discrete view (the default).
`smooth` displays smoothed curves and `both` overlays faint raw curves with
the smoothed curves. `--smooth-sigma-bins` is the Gaussian standard deviation
in displayed histogram bins, defaults to 2, and must be finite and positive.
Larger values spread peaks more broadly. If `--bins` is selected, binning
happens before smoothing, so the width refers to those aggregated bins.

Smoothed Standard curves use thick solid blue lines with filled circles;
compiled Kitaev uses thick dashed orange lines with hollow squares. These
styles keep coincident curves identifiable. The noiseless reference is a
faint dotted gray curve behind the circuit curves, and the shared legend
sits below the figure.

The filter sums periodic images of a Gaussian and is normalized to preserve
total discrete probability mass. It wraps between phases 0 and 1. It acts
on the entire histogram before `--phase-window` crops the figure. Standard,
Kitaev, and the noiseless reference use the same filter; the displayed
difference is the difference of the two smoothed distributions. The
vertical scale remains probability mass per bin, rather than a probability
density. Smoothed references remain deterministic when their raw inputs
are exact.

Smoothing changes only the display. CSV counts, original probabilities,
the noiseless reference, and raw confidence intervals are unchanged.
Default filenames include the display style and Gaussian width
when smoothing is enabled; JSON records those display settings.

`--phase-window 0.15 0.18` zooms on a peak without renormalizing or changing
the exported data. Use `--phase-window -0.05 1.05` to move phase zero
inside the visible range, or `--phase-window -0.5 0.5` to center the view
on zero. The curves, reference, and confidence bands repeat modulo 1;
negative displayed phases correspond to outcomes near phase 1. This works
with raw, smoothed, and combined views. Displayed copies are not additional
probability mass, and the CSV retains each original outcome once in [0,1).
Windows must lie within [-1,2] and span at most two periods. The default
window remains [0,1].

`--confidence-bands` displays pointwise 95% Wilson
intervals for bin masses and independent-sample Newcombe intervals for
the raw difference. Smoothed bands use pointwise approximate normal
intervals calculated from kernel-weighted per-trial observations, including
the multinomial covariance between the original bins. Independent circuit
variances add for the smoothed difference. Smoothed bands require at least
two trials. The CSV always exports the original raw intervals, even in a
smoothed display or when bands are hidden.
They describe individual bins, rather than simultaneous coverage of the
whole distribution.

Outputs use the `phase_estimation_distribution_` prefix:

- A PNG per p in `graphs/control_error/figures/`.
- One CSV for all p/Pauli combinations, including zero-count bins, integer
  outcome bounds, phase bounds, counts, probabilities, the common clean
  reference, differences, and sampling intervals.
- A JSON containing parameters, true order, native locations, sampled
  fault totals, reference method, seed entropy, paths, and elapsed time.

Override paths with `--output`, `--data-output`, and `--metadata-output`.
With several p values, `--output plot.png` creates `plot_p0p01.png`, etc.
`--batch-size` controls sampling memory and defaults to 1024. The terminal
prints case-wise opportunity counts, progress, output paths, the reference
method, and `time_taken_seconds`.

## Output Files

Default figure names encode the experiment parameters, for example:

```text
graphs/measurement_error/figures/phase_estimation_distribution_N21_a11_t11.png
graphs/measurement_error/data/phase_estimation_distribution_summary_N21_a11_t11.txt
```

For standard Shor or algorithm comparisons, default names include the selected
algorithm/backend, such as:

```text
graphs/measurement_error/figures/one_shot_success_vs_attempts_compare_algorithms_analytic_N21.png
graphs/measurement_error/data/one_shot_success_vs_attempts_summary_compare_algorithms_analytic_N21.txt
graphs/measurement_error/figures/order_recovery_success_vs_order_compare_algorithms_analytic_t29.png
graphs/measurement_error/data/order_recovery_success_vs_order_summary_compare_algorithms_analytic_t29.txt
graphs/measurement_error/figures/order_recovery_loss_vs_order_compare_algorithms_analytic_instances_order_recovery_instances_default_p_t29.png
graphs/measurement_error/data/order_recovery_loss_vs_order_summary_compare_algorithms_analytic_instances_order_recovery_instances_default_p_t29.txt
```

The text summaries are meant to make the plotted values inspectable without
opening the figure. Generated `data/` folders are ignored by git, while selected
figures may be kept when they are useful reference outputs.
