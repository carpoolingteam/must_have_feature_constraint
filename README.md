# Clustering with Must-Have Feature and Capacity Constraints

Code and data for 84 scenarios across 21 datasets. Each cluster must stay within its capacity and contain at least one observation with `constraint = 1`.

## Google Colab

1. Upload [datasets/](datasets/) to Google Drive.
2. [Open the notebook in Colab](https://colab.research.google.com/github/carpoolingteam/must_have_feature_constraint/blob/main/revizyon_2_all_methods.ipynb) and update all Excel and CSV input paths to match your Drive folder.
3. Run all cells and download the Excel results from the Colab working directory.

A separate cell checks all 2,520 initial partitions for empty clusters. Swap runtimes include initialization and repair, excluding this check.

## Gurobi

A Gurobi license is required. The [script](revizyon1_gurobi_run.py) runs 12 datasets by default. For all 21, set `datasets = all_datasets` immediately before the dataset loop.

Run from the repository root.

```bash
python -m pip install gurobipy==12.0.3 numpy pandas scipy scikit-learn openpyxl
cd datasets
python ../revizyon1_gurobi_run.py
```
