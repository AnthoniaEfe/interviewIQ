# Analysis figures and tables

Scripts are ready to run. Do not render figures or tables unless asked.

| id | title | script | inputs | output | thesis section | status |
|---|---|---|---|---|---|---|
| F3 | Competency distribution | `analysis/figures/fig_03_competency_distribution.py` | `experiments/<run_id>/analysis/classifier_labels.jsonl`, `configs/metrics.yaml` | `analysis/outputs/fig_03_competency_distribution.png` | Results | ready; main-run labels |
| F4 | Pairwise similarity | `analysis/figures/fig_04_pairwise_similarity.py` | `experiments/<run_id>/analysis/metrics_per_set.csv` | `analysis/outputs/fig_04_pairwise_similarity.png` | Results | ready; baseline metrics |
| F7 | Metric comparison with CIs | `analysis/figures/fig_07_metric_comparison.py` | `experiments/<run_id>/analysis/summary.json` | `analysis/outputs/fig_07_metric_comparison.png` | Results | ready; baseline summary |
| T4 | Main results | `analysis/tables/tbl_04_main_results.py` | `experiments/<run_id>/analysis/summary.json` | `analysis/outputs/tbl_04_main_results.csv` | Results | ready; baseline summary |
