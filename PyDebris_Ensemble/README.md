# PyDebris Ensemble
Historical statistical comparison of SDEEM 2015, MASTER 2009 and ORDEM2000 spatial density, using Python. No model executables or live catalogue required.

## Run (Windows / Linux)
Python 3.10+; open a terminal in this folder:
```
python -m pip install -r requirements.txt
python run_project.py
```
Optional repeat digitization: `python digitize.py "path/to/original_SDEEM_paper.pdf"`.

## Data and sources
- Pang et al. (2017), The Space Debris Environment Engineering Model SDEEM 2015, Figs 5–7, PDF page 5, 2015 reference population. https://conference.sdo.esoc.esa.int/proceedings/sdc7/paper/303/SDC7-paper303.pdf
- Horstmann et al. (2021), MASTER-8 vs ORDEM 3.1, independent comparison, not merged with this dataset: https://conference.sdo.esoc.esa.int/proceedings/sdc8/paper/11/SDC8-paper11.pdf
- Liu et al. (2024), SDEEM2019 comparison with ORDEM 3.1 and MASTER-8, establishes that cross-model comparison is already published: https://doi.org/10.1016/j.cja.2023.12.004

CSV values are approximate graphical digitization, not original model outputs. The digitizer uses calibrated plot coordinates, color masks and median pixel locations at 50 km bin centers. Missing interior points are linearly interpolated and counted in output; missing endpoints are excluded for model comparisons. The ≥1 mm plot has a logarithmic vertical axis. Check curves against the paper before formal research use; overlap, antialiasing and graphical resolution can introduce errors. TLE-derived curve is a limited comparison reference only, not independent truth; catalogue size completeness is imperfect. No current environment forecast is implied.

## Mathematics
Symmetric disagreement = 200 |a-b|/(a+b), undefined when both zero. Ensemble methods: arithmetic, geometric (zero if any zero), median, illustrative weighted mean (0.5 MASTER, 0.25 ORDEM, 0.25 SDEEM). Weight sweep covers the simplex in 0.05 increments; integrated counts use spherical shell volumes and only retained shells. No weights fitted to observations. Model min/max and population SD describe disagreement, not calibrated uncertainty. TLE comparison uses only directly digitized common points. No claim of improved accuracy or novelty.

## Outputs
Comparison, ensemble, pairwise discrepancy and weight sensitivity plots for each threshold; disagreement heatmap; profile and summary CSVs; TLE reference comparison. Numerical checks verify nonnegative inputs and convex ensemble bounds. The flagship plot is comparison_1mm.png. The research question is whether ensemble choice materially changes historical density estimates and where model disagreements concentrate.

## Updated optimization stage
`python run_project.py` regenerates baseline and optimization results. `python run_optimization.py` runs only the new stage. Optimization uses directly digitized common ≥100 mm samples, scaled constrained least squares, regularization selected by inner blocked CV, four outer altitude folds, and 1,000 moving-block bootstrap fits (seed 42). Lambda zero is allowed. Outputs distinguish training fit from held-out agreement. Bootstrap uses contiguous four-bin blocks and may underrepresent isolated bins. No weights are transferred to smaller debris. The original baseline description above applies only to the baseline stage. Results are not distributed in this archive.

## Final extension: bias-corrected nonnegative ensemble (BCNE)
The complete runner now also executes `run_bias_correction.py`, which can be run separately. It calculates pointwise convex-envelope coverage and an RMSE lower bound, then fits nonnegative least squares and closed-form nonnegative scaling of each individual model. All calibrated methods use the same four outer altitude folds; regularization is tuned within training data. Full-data coefficients are reported separately. Outputs are generated in `results/bias_correction/`, including five figures, coefficient tables, envelope diagnostics and held-out metrics. The pointwise bound is optimistic for globally fixed weights. NNLS is an established method, not a new optimization algorithm. No calibration is transferred to smaller debris thresholds. No independent physical validation or guaranteed improvement is claimed.

## Steps 18–23: Multi-objective BCNE
Run `python run_project.py` for all analyses or `python run_multiobjective.py` for this extension alone. No new dependencies. Outputs are created in `results/multiobjective/`.

The nonnegative coefficients are fitted with three objectives: RMSE, absolute mean signed bias, and maximum absolute residual. Linear programming computes bias and minimax anchors; SLSQP minimizes scaled MSE subject to linear epsilon constraints. An 11-by-11 grid spans the anchor-defined bias and maximum-error ranges. Infeasible grid points are recorded; duplicate and dominated candidates are removed with numerical tolerance. This is a sampled front, not an exhaustive Pareto set. The equal-importance normalized ideal-distance compromise is selected independently on each training fold. Full-data results (fold 0) are descriptive only. Four contiguous held-out folds use the same direct common >=100 mm reference samples as the previous BCNE analysis. Pooled held-out metrics are not used to select the compromise. The minimum-bias and minimax anchors use MSE tie-breaking within numerical tolerance. Results include payoff matrices, coefficients, sampled fronts, diagnostics, predictions, metrics and figures 26–30. Historical digitized data cannot establish present-day physical accuracy or independent validation.
