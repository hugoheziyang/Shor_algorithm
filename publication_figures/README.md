# Thesis publication figures

The figures use an 8.6 cm single-column width or twice that width for multipanel layouts. The PDFs and EPS files are vector artwork. The plots use compact legends, labelled axes, and distinct line styles and markers for grayscale reading. [APS figure guidance](https://journals.aps.org/authors/style-basics#figures)

## Render the figures

Use Python 3.10 or newer with NumPy and Matplotlib 3.7 or newer. Run these commands from the repository root.

```bash
python publication_figures/plot_figures.py --list
python publication_figures/plot_figures.py --figures readout_positions rotation_scaling
python publication_figures/plot_figures.py --figures readout_positions_uniform_orders --formats pdf eps
python publication_figures/plot_figures.py --figures postprocessing_non_power_of_two --formats pdf eps
python publication_figures/plot_figures.py --all --formats pdf eps png
```

The renderer defaults to PDF in `publication_figures/figures/`. PNG export defaults to 600 dpi. Use `--output-dir PATH` to write elsewhere. The numerical inputs in `source_data/` travel with the renderer, so plotting runs without the exploratory data caches or the thesis archive.

## Figure placement

Line numbers refer to `main.tex` in `Master_thesis (4).zip`. The IDs are also the filenames in `figures/`.

| `main.tex` | Figure ID | Caption details |
| --- | --- | --- |
| 756, postprocessing | `postprocessing` | Exact noiseless recovery for the displayed moduli. The dotted curves use square markers for one-shot continued fractions and circular markers for Ekerå. The points average all eligible coprime bases uniformly at each modulus. Both QPE implementations share the clean distribution. |
| 756, postprocessing | `postprocessing_non_power_of_two` | The same comparison, averaging uniformly over eligible coprime bases whose multiplicative orders have an odd factor greater than one. The modulus 15 has an empty eligible set under this filter. |
| 1090, readout bit regions | `readout_positions` | Recovery probability after a single readout flip. One-shot in (a,b) and Ekerå in (c,d), with \(t=13\) on the left and \(t=30\) on the right. |
| 1090, readout bit regions | `readout_positions_uniform_orders` | Recovery probability after a single readout flip, with multiplicative orders \(5,10,20\) drawn with equal probability. One-shot in (a,b) and Ekerå in (c,d), with \(t=13\) on the left and \(t=30\) on the right. |
| 1090, readout bit regions | `readout_positions_ekera_t30` | Recovery probability after a single readout flip, Ekerå at \(t=30\). |
| 1090, readout bit regions | `readout_positions_one_shot_t13` | Recovery probability after a single readout flip, one-shot at \(t=13\). |
| 1090, readout bit regions | `readout_positions_one_shot_t30` | Recovery probability after a single readout flip, one-shot at \(t=30\). |
| 1090, readout bit regions | `readout_cumulative` | Ekerå cumulative recovery gap for \(N=55\) at (a) \(t=13\) and (b) \(t=30\). \(\Delta C(n)=\sum_{k=1}^{n}(P_k^{\mathrm{std}}-P_k^{\mathrm{it}})\) sums the paired single-position effects. The vertical guides mark \(t/2+m\) and \(2L+1\). |
| 1090, readout bit regions | `mean_order` | \(m=\lceil\log_2 r\rceil\) and equal weights over five moduli per \(L\). The dashed line is the descriptive linear fit to the means. |
| 1115, fixed-error scaling | `readout_fixed_count` | (a) Signed recovery gap conditional on \(k\) readout flips and (b) the gap multiplied by \(t=2L+1\). Circles, triangles, and squares denote \(k=1,2,3\), respectively. The base population includes coprime bases with non-power-of-two orders. |
| 1389, control phase distribution | `control_phase` | Phase-outcome probability \(p(y)\) for \(N=55\) at control-fault probability \(p=0.01\). (a) Pauli \(Z\) with \(a=16\). (b) Pauli \(X\) with \(a=16\). (c) Pauli \(X\) with \(a=6\). Blue solid curves denote standard QPE, orange dotted curves denote iterative QPE, and grey dotted curves denote the exact noiseless reference for each base. |
| 1557, control recovery | `control_recovery` | Ekerå recovery for \(N=55\) and \(t=13\) under (a) Pauli \(X\) and (b) Pauli \(Z\) control faults, averaged over coprime bases with non-power-of-two orders. Blue circles denote standard QPE and orange triangles denote iterative QPE, with markers spaced at \(\Delta p=0.005\). The dotted first-order predictions \(P_0-pC_\sigma^A\) extend to \(p=0.20\) or to their zero crossing, whichever comes first. |
| 1559, control scaling | `control_scaling` | (a) \(C_X^A\), (b) \(C_Z^A\), (c) \(\mathcal R_\sigma\), and (d) \(\mathcal Q_\sigma\) with equal weights over five semiprimes at each \(L=6,\ldots,16\). Blue circles denote standard QPE and orange triangles denote iterative QPE. Purple squares denote Pauli \(X\) and green diamonds denote Pauli \(Z\). Bases are drawn uniformly from coprime bases with non-power-of-two orders. The dotted line in (d) marks equal mean loss per potentially harmful site. |
| 1709, rotation channel | `rotation_equivalence` | (a) Gaussian and equivalent discrete rotation-noise recovery, with (b) their paired difference for each implementation. |
| 1824, rotation scaling | `rotation_scaling` | (a) Costs \(C_{\mathrm{rot}}^A\), (b) their ratio \(\mathcal R_{\mathrm{rot}}\), and (c) the per-gate ratio \(\mathcal Q_{\mathrm{rot}}\). Blue circles denote standard QPE and orange triangles denote iterative QPE in (a). Each size uses equal weights over five semiprimes and draws bases uniformly from coprime bases with non-power-of-two orders. |
| 2183, work-register recovery | `work_recovery` | Compiled iterative QPE for \(N=55\), averaged over coprime bases with non-power-of-two orders. Panels (a) and (b) use identity padding with one-shot and Ekerå postprocessing, respectively. Panel (c) uses Ekerå with residual phase \(\chi/(2\pi)=3/8\). Solid purple curves with square markers denote Pauli \(X\) work-register faults. The dotted purple curve in (c) shows the identity-padding \(X\) results from (b). Dashed green curves with diamonds denote Pauli \(Z\) faults, with the curve in (c) shared by both encodings. |
| 2241, residual phases | `work_markers` | Physical \(X\) in (a,b) and physical \(Z\) in (c,d) for \(N=55\), \(a=16\), and \(p=0.05\). The left panels show smoothed phase distributions. The grey dotted curve is ideal, and the blue dashed curve is the independently sampled noisy \(\chi=0\) baseline. The right panels subtract that baseline from each marked distribution. Labels above (b) give the residual phases \(\chi/(2\pi)\) of the color-matched dotted guides in both rows. The phase axis wraps one period from \(-0.02\) to \(0.98\). |
| 2291, Hadamard frame | `work_markers_hadamard_independent` | Physical \(X\) in (a,b) and physical \(Z\) in (c,d) act on the Hadamard-conjugated work register. The panel layout, marker phases, smoothing, and sampling parameters follow `work_markers` at \(p=0.05\). |
| 2291, Hadamard frame | `work_markers_hadamard` | Physical \(Z\) in both frames, with the original-frame differences in grey. Panels (a–c) use \(p=0.01,0.05,0.10\). |

At each readout position, the open circle denotes standard QPE and the filled triangle denotes iterative QPE. Index \(k=1\) is the most significant bit. The green dashed line at \(2m\) marks the one-shot heuristic and the purple dotted line at \(t/2+m\) marks the Ekerå heuristic. Flips to the right of the relevant heuristic line are expected to be less disruptive for standard QPE. The grey dash-dot line at \(2L+1\) shows the conventional phase-register size for \(L=\lceil\log_2 N\rceil\). The boundary labels above each column apply to both rows. For uniform base draws, \(m=4.375\) is the exact mean of \(\lceil\log_2 r\rceil\) across the 32 eligible bases. For uniform order draws, \(m=4\) weights the three distinct orders equally.

For example, copy `readout_fixed_count.pdf` to `figures/publication/` in the LaTeX project and use the following block. Use `width=3.375in` for both postprocessing figures, the single-panel readout-position figures, and `mean_order` to retain their native single-column dimensions.

```latex
\begin{figure}[tbp]
  \centering
  \includegraphics[width=\linewidth]{figures/publication/readout_fixed_count.pdf}
  \caption{(a) Standard minus iterative order-recovery probability conditional
    on exactly $k$ readout flips. (b) The same gap multiplied by $t=2L+1$.
    Circles, triangles, and squares denote $k=1,2,3$, respectively.
    Each point averages five moduli with 100,000 paired trials per modulus
    and error count, sampling uniformly over coprime bases with
    non-power-of-two orders. The bars give pointwise 95\% Monte Carlo intervals.}
  \label{fig:readout-fixed-count}
\end{figure}
```

## Numerical settings

Unless a plot explicitly compares postprocessors or uses phase outcomes directly, recovery uses Ekerå with \(B=0\), \(c=1\), the default order bound \(M=L\), and the strict denominator cutoff \(q<\sqrt Q\). The base population is \(2\le a\le N-2\) with \(\gcd(a,N)=1\). Intervals describe pointwise sampling uncertainty conditional on the selected instances. The cost-ratio intervals use the paired covariance and Fieller's method.

- **Postprocessing.** The comparison sums the exact noiseless outcome probabilities for \(t=2L+1\), using the repository's order-recovery routines. Across these moduli the exact base averages range from 0.385 to 0.500 for one-shot and 0.917 to 1.000 for Ekerå.
- **Readout positions and cutoff.** The four saved model-v3 sweeps use \(N=55\) and 100,000 paired trials at each bit position, drawing uniformly over coprime bases with non-power-of-two orders. The orders \(5,10,20\) occur for 4, 12, and 16 eligible bases, respectively. The recovery probabilities \(P_k\) have pointwise 95% Wilson intervals. At the last bit the Ekerå cumulative gap is 0.338 at \(t=13\) and 0.429 at \(t=30\).
- **Readout positions with uniform order draws.** Each of the 100,000 paired draws per sweep chooses one of the orders \(5,10,20\) with probability \(1/3\). The two implementations share the draw, and outcomes are sampled using a representative base for the chosen order. The conditional eigenphase sampling and modular exponent tests depend on the order at fixed \(N\). The `order_draws` column records the realized counts. The recovery probabilities have pointwise 95% Wilson intervals.
- **Mean order and fixed-error scaling.** The order-exponent plot draws 100,000 bases per modulus uniformly with replacement for \(L=6,\ldots,30\), including all multiplicative orders in the coprime base population. The grey points show between-modulus variation. The linear least-squares fit gives each \(L\) equal weight and uses a free intercept. The fixed-count plot samples coprime bases uniformly with replacement from the bases with non-power-of-two orders. It uses five equally weighted moduli per \(L=6,\ldots,16\), with 100,000 paired trials per modulus and error count. Each trial chooses \(k\) distinct flip positions uniformly. The modulus list uses \(33\) in place of \(51\) and \(87\) in place of \(85\), since \(51\) and \(85\) have only power-of-two orders. The rerun uses the recorded seed from `fb4970b1a8a4`. The per-modulus results record the realized order draw counts.
- **Control phase distribution.** The archived histograms use \(N=55\), \(t=13\), and 100,000 trajectories per implementation in each panel. The multiplicative orders are \(r=5\) for \(a=16\) and \(r=10\) for \(a=6\). Each eligible control location in cases 1–3 has independent fault probability \(p=0.01\). The plots use one bin per outcome across all \(Q=8192\) outcomes and show the distributions before classical postprocessing.
- **Control recovery.** The compiled model-v3 sweep uses \(N=55\), \(t=13\), and 1,000 trials per base, implementation, and channel at each \(p=0.005,0.010,\ldots,0.200\). The 32 retained coprime bases have equal weight, with orders \(5,10,20\) occurring for 4, 12, and 16 bases, respectively. Per-base seeds are \(20261130+a\). Ekerå uses \(B=0\), \(c=1\), \(M=L=6\), and the strict continued-fraction cutoff \(q<2^{13/2}\). The \(p=0\) marker and dotted first-order lines use exact noiseless and single-fault calculations averaged over the same 32 bases. The pointwise 95% intervals combine the per-base Wilson limits using MOVER.
- **Control scaling.** `order_recovery_numbers_five_per_work_bits_example.json` supplies five distinct odd semiprimes spread across each bit-length interval \(L=6,\ldots,16\). The sweep uses \(t=2L+1\) and 100,000 paired trials per modulus and channel, giving 500,000 per size and channel. Each trial draws uniformly with replacement from coprime bases with non-power-of-two orders. Both implementations share the base and eigenphase draws. Costs are averaged with equal modulus weights before forming the ratios. The pointwise 95% intervals describe Monte Carlo uncertainty for the selected moduli and use Fieller's method for ratios. `control_scaling_by_number.csv` records the individual results and their paired covariance.
- **Rotation equivalence.** The 21 noise strengths from 0 to 0.5 rad use independent batches of 100,000 trials on \(N=21\) with \(t=11\). Both representations share bases, eigenphases, and measurement uniforms within each strength. The discrete rate is \(p_Z=(1-e^{-\sigma_{\rm rot}^2/2})/2\). For each implementation zero lies in 20 of 21 pointwise difference intervals.
- **Rotation scaling.** The archived run uses the same five semiprimes per \(L=6,\ldots,16\) as the control scaling plot, with \(t=2L+1\) and 100,000 paired trials per modulus. Each trial draws uniformly with replacement from coprime bases with non-power-of-two orders. The series average costs with equal modulus weights before forming their ratios. The plot uses the cost with respect to \(p_Z\), and the Gaussian quadratic coefficient is \(C_{\mathrm{rot}}^A/4\). The pointwise intervals retain the paired covariance and use Fieller's method for ratios. \(\mathcal Q_{\mathrm{rot}}=\mathcal R_{\mathrm{rot}}/(t/2)\) spans 0.494–0.571 in the plotted data.
- **Work-register recovery.** The curves use \(N=55\), \(L=6\), \(t=13\), and independent faults with probability \(p\) per work qubit after each controlled modular block. The plotted grid is \(p=0,0.01,\ldots,0.20\). Each of the 100,000 compiled iterative QPE trials per nonzero rate and Pauli channel draws uniformly with replacement from the 32 eligible coprime bases with non-power-of-two orders. Orders \(5,10,20\) occur for 4, 12, and 16 of those bases, respectively. Panels (a) and (b) use the same phase outcomes. In (c), the residual eigenphase \(3/8\) applies to work labels 55–63, using the same base draws, work faults, and measurement uniforms as the identity-padding runs. The phase corresponds to \(y=3072\), where the configured Ekerå postprocessor returns 40 for each eligible base. The \(p=0\) points are exact averages over the filtered base population. The bars give pointwise 95% Wilson intervals. The CSVs record the realized order counts and the contribution of \(y=0\) to exact order recovery.
- **Residual-phase diagnostics.** The two four-panel figures use iterative QPE with \(N=55\), \(a=16\), \(r=5\), \(L=6\), and \(t=13\). The plotted rate is \(p=0.05\), and the bundled original-frame data also include \(p=0.01\). Bins 819, 2458, and 5734 out of \(Q=8192\) give marker eigenphases \(\chi/(2\pi)\approx0.100,0.300,0.700\), near midpoints between the order-five peaks. Each encoding, Pauli channel, and rate uses 10,000 independent trajectories per frame. The figures use a periodic Gaussian kernel of width \(\sigma_{\mathrm{sm}}=2\) bins before taking marked-minus-unmarked differences. Hadamard conjugation swaps the roles of physical \(X\) and \(Z\) faults. The three-panel `work_markers_hadamard` comparison uses matched draws with \(N=21\), \(a=11\), \(t=11\), and marker bins 348, 1230, and 1970 out of \(Q=2048\).
- **Larger-semiprime marker check.** `work_markers_large_x` uses \(N=2173=41\cdot53\), \(a=160\), \(r=5\), \(L=12\), and \(t=25\). Physical \(X\) faults occur independently at each work qubit after each controlled modular block with \(p=0.05\). Panels (a) and (b) use the computational and Hadamard-conjugated frames, respectively. Each marked encoding and the \(\chi=0\) baseline use 10,000 independent trajectories per frame. The data retain all 25-bit outcomes. The figure bins them to the nearest of 8,192 display bins and applies the same periodic Gaussian smoothing of two display bins before subtraction. The dotted guides use the same normalized marker phases as `work_markers`.
- **Control-noise marker check.** `control_markers` uses compiled iterative QPE with \(N=55\), \(a=16\), \(r=5\), and \(t=13\) in the computational frame. All 38 compiled control gaps receive independent faults with probability \(p=0.05\) per gap. Panels (a,b) use pure \(X\) faults and (c,d) use pure \(Z\) faults. The work register starts in \(|1\rangle\) and evolves under ideal modular gates. Each Pauli and encoding uses 10,000 independent trajectories of the full work state and one control qubit. The markers, smoothing, and panel layout follow `work_markers`. The control faults preserve the modular subspace, so every residual phase gives the same expected distribution within each Pauli channel.
- **Simultaneous work and control faults.** `joint_markers` uses the same computational-frame circuit and marker phases as `control_markers`. Each of the 38 control gaps and 78 work-qubit locations receives an independent fault with probability 0.05. Work faults act after the controlled modular block in each round. The four rows assign work and control Paulis \((X,X)\), \((X,Z)\), \((Z,X)\), and \((Z,Z)\), respectively. Each Pauli pair and encoding uses 10,000 independent trials. The left panels show the smoothed phase spectra and the right panels show their differences from the corresponding \(\chi=0\) baselines.
- **Control and work marker comparison.** `control_work_markers` shows the smoothed probability differences for ideal work in (a,b) and work \(X\) faults in (c,d). Control \(X\) faults are in the left column and control \(Z\) faults in the right. All panels share the same axes and use the independent samples from `control_markers` and `joint_markers`.
- **Hadamard-frame control and work marker comparison.** `control_work_markers_hadamard` uses the same \(N=55\), \(a=16\), \(t=13\), marker phases, and per-location fault probability 0.05 as `control_work_markers`. The work preparation and controlled modular powers, including the padding phases, are Hadamard-conjugated. Work is ideal in (a,b), and physical work \(Z\) faults occur after the controlled modular block in (c,d). Control \(X\) faults are in the left column and control \(Z\) faults in the right. Each encoding and panel uses 10,000 freshly sampled independent trajectories.
- **Independent control \(X\) repeat.** `control_x_marker_repeat` shows the control-only \(X\) comparison from `control_markers` with 10,000 trials per encoding in (a,b) and an independent repeat with 100,000 trials per encoding in (c,d). The left panels cover one phase period, and the right panels zoom in on zero phase. All panels share the same vertical scale. Both runs use \(N=55\), \(a=16\), \(t=13\), ideal work, and \(p=0.05\) per control gap. The repeat uses master seed `20261204`. The grey band shows \(\pm2\) pointwise standard errors around zero, estimated under a common phase distribution by pooling each run's four histograms. The same independently sampled baseline enters all three differences within each row.

## Rebuild the numerical inputs

`archive_data.py` records the exact source filenames and columns for the saved sweeps. `generate_data.py` uses the existing simulator and postprocessing code to reproduce the supplementary inputs from fixed seeds. Run these commands from the repository root.

```bash
python publication_figures/archive_data.py
python publication_figures/generate_data.py --help
python publication_figures/generate_data.py readout_positions_uniform_orders
python publication_figures/generate_data.py readout_fixed_count --workers 8
python publication_figures/generate_data.py control_recovery
python publication_figures/plot_figures.py --figures control_recovery --formats pdf eps
python publication_figures/generate_data.py control_scaling --workers 8
python publication_figures/plot_figures.py --figures control_scaling --formats pdf eps
python publication_figures/generate_data.py control_markers --workers 4
python publication_figures/plot_figures.py --figures control_markers --formats pdf eps
python publication_figures/generate_data.py control_x_marker_repeat --workers 4
python publication_figures/plot_figures.py --figures control_x_marker_repeat --formats pdf eps
python publication_figures/generate_data.py joint_markers --workers 8
python publication_figures/plot_figures.py --figures joint_markers --formats pdf eps
python publication_figures/plot_figures.py --figures control_work_markers --formats pdf eps
python publication_figures/generate_data.py control_work_markers_hadamard --workers 8
python publication_figures/plot_figures.py --figures control_work_markers_hadamard --formats pdf eps
python publication_figures/generate_data.py work_recovery work_recovery_residual --workers 8
python publication_figures/plot_figures.py --figures work_recovery --formats pdf eps
python publication_figures/generate_data.py work_markers --workers 2
python publication_figures/generate_data.py work_markers_hadamard_independent --workers 2
python publication_figures/plot_figures.py --figures work_markers_hadamard_independent --formats pdf eps
python publication_figures/generate_data.py work_markers_large_x --workers 10
python publication_figures/plot_figures.py --figures work_markers_large_x --formats pdf eps
python publication_figures/generate_data.py control_linear rotation_equivalence --workers 4
```

Calling `generate_data.py` with no dataset names regenerates all supplementary data.

Run `python publication_figures/generate_data.py postprocessing` to recompute the exact averages for both base populations.
