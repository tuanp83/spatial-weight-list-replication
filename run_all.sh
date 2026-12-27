#!/bin/sh
# Runs every computation of the paper and its supplement in one process on one core, then draws the figures.
# Outputs go to results/. A quick test with 2% of the replications: FRAC=0.02 sh run_all.sh
# (scripts that do not read FRAC run at full size). Total time on one core: roughly 10 hours (estimated from recorded run times).
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$(dirname "$0")/code"; R=../results; mkdir -p $R
run() { out=$1; shift; echo "$* > $out"; "$@" > $R/$out 2>&1; }
# Main paper
run table1.txt python table1_fig1_gaussian.py                       # Table 1, data of Figure 1 (results/fig1.npz)
run fig2_power.txt python fig2_power.py                             # Figure 2 (results/fig2_power.npz)
run table3.txt python table3_regression_samples.py                  # Table 2; 20-neighbor wrong-list design (row out20)
run section42_strong_spillovers.txt python section42_strong_spillovers.py
run section42_number_of_draws.txt python section42_number_of_draws.py
: > $R/section43_wrong_list_grid.txt                                 # Table 3
for n in 900 300; do for h in 0 2 4 8 12; do
  python section43_wrong_list_grid.py $n $h 1000 0.1,0.25 >> $R/section43_wrong_list_grid.txt 2>&1
done; done
run section45_real_lattices.txt python section45_real_lattices.py    # Table 4, Table S6
run section44_spatial_errors_and_lag.txt python section44_spatial_errors_and_lag.py   # Tables 5, 6, S7
run table4.txt python table4_vietnam.py                             # Table 7, Figure 3, Table S5
run vietnam_checks.txt python vietnam_checks.py                     # Table 8; F-form p-values of Tables 7 and S5; lagged outcome, long difference, strict exogeneity
run vietnam_mixtures_025.txt python vietnam_mixtures_025.py         # Table 7, row theta = 0.25
run vietnam_bordering_provinces.txt python vietnam_bordering_provinces.py   # effect on bordering provinces (reads results/table4.txt)
run vietnam_lag_correlation.txt python vietnam_lag_correlation.py
run tableS6_degrees_of_freedom.txt python tableS6_degrees_of_freedom.py
run table5.txt python table5_cigarettes.py                          # Table S1; interval lengths for the cigarette panel quoted in the text
# Supplement
run appendixB_coverage_clusters.txt python appendixB_coverage_clusters.py
run appendixB_exponent.txt python appendixB_exponent.py
run appendixB_more_lists.txt python appendixB_more_lists.py
run appendixB_levels.txt python appendixB_levels.py
run appendixB_coverage_differences.txt python appendixB_coverage_differences.py
run table6.txt python table6_crosssections.py                       # Table S2
run section52_coverage.txt python section52_coverage.py             # Table S3, corrected columns
run section52_coverage_uncorrected.txt env CORR=0 FRAC=0.4 python section52_coverage.py   # Table S3, uncorrected columns (400 samples)
run section52_number_of_clusters.txt python section52_number_of_clusters.py           # Table S4
run tableS4_lag_correlation.txt python tableS4_lag_correlation.py
run table2.txt python table2_many_regressors.py                     # Table S8
run section41.txt python section41_many_regressors.py               # Table S9
run section43_mixtures.txt python section43_mixtures.py             # Table S10
# Figures 1-3 (results/figures/)
python make_figures.py
echo done
