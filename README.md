# Replication code: "Inference on Spillover Effects When the Spatial Weight Matrix Is Chosen from a List"

Pham Anh Tuan (Department of Mathematics and Informatics, Vietnam Military Medical University; tuan.p83@gmail.com).

This repository contains the code and the input data for every table, figure and number in the paper and its online supplement. It does not contain the paper or the results; the scripts write their results to `results/`.

## Requirements and running

- Python 3.9 or later; `pip install -r requirements.txt`.
- Everything runs in a single process on one core: set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (done in `run_all.sh`). All random numbers are seeded, so the results are reproduced exactly.
- `sh run_all.sh` runs all computations in order and then draws the figures. From recorded run times, the whole sequence takes roughly 10 hours on one core, of which the wrong-list grid for Table 3 takes about 3 to 4 hours; most other scripts take from a few minutes to about an hour. Each line of `run_all.sh` can also be run alone from `code/`, e.g. `python table4_vietnam.py > ../results/table4.txt`.
- Quick test with 2% of the replications: `FRAC=0.02 sh run_all.sh`.

## The method

- `calib.py`: class `Cal` computes calibrated averaging; `mixture_list` augments a list with mixtures of the candidates; `Cal.interval(..., nu=)` is the few-cluster version, in which every draw also redraws the covariance matrix.
- `wlib.py`: the statistics; covariance estimators `iid`, `hc`, `cl`, `cr2` (with the effective number of clusters and the degrees of freedom computed from the design) and `shac` (spatial HAC); the best-fit, envelope, test-and-keep and all-candidates intervals; the specification test.
- `vietnam.py`: function `infer`, which returns all intervals for a province panel; its default is the few-cluster version.

## Which script produces what

| Paper | Script (in `code/`) | Output in `results/` |
|---|---|---|
| Table 1, Figure 1 | `table1_fig1_gaussian.py`; plot: `make_figures.py` | `table1.txt`, `fig1.npz` |
| Figure 2 | `fig2_power.py`; plot: `make_figures.py` | `fig2_power.txt`, `fig2_power.npz` |
| Table 2; 20-neighbor wrong-list design | `table3_regression_samples.py` | `table3.txt` |
| Strong spillovers; number of draws | `section42_strong_spillovers.py`, `section42_number_of_draws.py` | `section42_*.txt` |
| Table 3 (list without the true matrix) | `section43_wrong_list_grid.py n h 1000 0.1,0.25`, n in {900, 300}, h in {0, 2, 4, 8, 12} | `section43_wrong_list_grid.txt` |
| Table 4, Table S6 (real lattices) | `section45_real_lattices.py` (`PART=cross` or `panel`, `LATT=states,counties,nuts` run subsets) | `section45_real_lattices.txt` |
| Tables 5, 6, S7 (spatially correlated errors; spatial lag of the outcome) | `section44_spatial_errors_and_lag.py` | `section44_spatial_errors_and_lag.txt` |
| Table 7, Figure 3, Table S5 (Vietnam) | `table4_vietnam.py`; plot: `make_figures.py` | `table4.txt` |
| Table 7, row "Specification test, largest p" (F form); Table 8; Table S5, F-form p-values and the rows for the lagged outcome and the long difference; lagged outcome, long difference and strict-exogeneity checks in the text | `vietnam_checks.py` | `vietnam_checks.txt` |
| Table 7, row theta = 0.25 | `vietnam_mixtures_025.py` | `vietnam_mixtures_025.txt` |
| Effect on a bordering province | `vietnam_bordering_provinces.py` (reads `results/table4.txt`) | `vietnam_bordering_provinces.txt` |
| Correlations between the lags of the Vietnamese lists; Table S4 design | `vietnam_lag_correlation.py`, `tableS4_lag_correlation.py` | `vietnam_lag_correlation.txt`, `tableS4_lag_correlation.txt` |
| Degrees of freedom in the 46-state panel (Table S6) | `tableS6_degrees_of_freedom.py` | `tableS6_degrees_of_freedom.txt` |
| Table S1 (cigarette panel) and the interval lengths quoted in the text | `table5_cigarettes.py` | `table5.txt` |
| Cigarette appendix: coverage with clustered errors; distance-decay exponent; further lists; levels | `appendixB_coverage_clusters.py`, `appendixB_exponent.py`, `appendixB_more_lists.py`, `appendixB_levels.py`, `appendixB_coverage_differences.py` | `appendixB_*.txt` |
| Table S2 (six cross-sections) | `table6_crosssections.py` | `table6.txt` |
| Table S3 (coverage in the Vietnam design) | `section52_coverage.py`; uncorrected columns: `CORR=0 FRAC=0.4 python section52_coverage.py` (400 samples) | `section52_coverage.txt`, `section52_coverage_uncorrected.txt` |
| Table S4 (number of clusters) | `section52_number_of_clusters.py` | `section52_number_of_clusters.txt` |
| Table S8 | `table2_many_regressors.py` | `table2.txt` |
| Table S9 | `section41_many_regressors.py` | `section41.txt` |
| Table S10 (lists with mixtures) | `section43_mixtures.py` | `section43_mixtures.txt` |

Script names keep the numbering of an earlier draft; the table above gives the numbers of the paper. Tables were typeset from these text files. Some scripts label their output in Vietnamese without diacritics (`khoang` = interval, `do dai` = length, `cot` = column, `nu tu thiet ke` = degrees of freedom from the design, `khong hieu chinh` = uncorrected).

## Data (`data/`)

- `provinces_panel.csv`: the 63 provinces of Vietnam (before the 2025 reorganization), 2015–2024. Columns: `id`; `year`; `firms_new`, newly registered enterprises; `pop`, average population (thousand persons); `grdp_pc`, GRDP per capita (million dong, current prices); `pci_1` to `pci_10`, the ten subindex scores of the Provincial Competitiveness Index. Every value is the one printed in the source:
  - `pop` 2015–2019 and `firms_new` 2016–2019: Statistical Yearbook of Vietnam 2019 (General Statistics Office, 2020; tables "Average population by province", pp. 100–101, and "Number of newly registered enterprises by province", pp. 322–323). Publication page: https://www.nso.gov.vn/default/2020/09/nien-giam-thong-ke-day-du-nam-2019/
  - `grdp_pc` 2018–2019: Statistical Yearbook of Vietnam 2022 (General Statistics Office, 2023; pp. 260–261). Publication page: https://www.nso.gov.vn/default/2023/06/nien-giam-thong-ke-2022/
  - `pop`, `grdp_pc` and `firms_new` 2020–2024: Statistical Yearbook of Vietnam 2024, edition released in January 2026 by the National Statistics Office (ISBN 978-604-75-2923-0; pp. 106–107, 254–255, 392–393), https://www.nso.gov.vn/wp-content/uploads/2026/01/NG-TONG-CUC-2024_OKIN_Final.pdf. It is the last edition reporting the 63 provinces. Values for 2024 are preliminary.
  - `pci_1` to `pci_10`: PCI 2015 to PCI 2024 subindex tables of the Vietnam Chamber of Commerce and Industry, https://pcivietnam.vn/du-lieu-pci (downloaded 27 December 2026).
  - `code/verify_sources.py SOURCES_DIR` compares every one of these cells with the downloaded publications (PDF and xlsx files; it needs PyMuPDF and openpyxl). All 1,638 yearbook cells and 6,300 PCI cells agree.
- `provinces_geometry.json`: provincial boundaries, Natural Earth.
- `cigarettes.npz`: 46 U.S. states, 1963–1992, from the R packages plm (`Cigar`) and spData (`us_states`); built by `build_cigarettes.py`.
- `crosssections.npz`: six data sets from the R package spData; see `build_crosssections_source.txt`.
- `nuts2.npz`: 249 contiguous NUTS-2 regions (version 2021, scale 1:20 million): identifiers, centroids in km (EPSG:3035) and contiguity, built by `build_nuts2.py` from the file `pub/v2/2021/3035/20M/nutsrg_2.json` of https://github.com/eurostat/Nuts2json. Source: Eurostat/GISCO; the administrative boundaries are (c) EuroGeographics, and their reuse is subject to the conditions stated by Eurostat.

## License

MIT (see `LICENSE`). The data files keep the terms of their sources.
