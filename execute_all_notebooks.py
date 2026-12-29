"""
Executes all 10 notebooks sequentially and saves them with populated outputs.
"""

import os
import nbformat
from nbclient import NotebookClient

notebooks = [
    "01_data_analysis.ipynb",
    "02_data_cleaning.ipynb",
    "03_baseline_regression.ipynb",
    "04_sparse_matrix.ipynb",
    "05_CWIR.ipynb",
    "06_LREF.ipynb",
    "07_uncertainty_audit_flagging.ipynb",
    "08_emission_aware_consolidation.ipynb",
    "09_fair_emission_allocation.ipynb",
    "10_final_model_comparison.ipynb"
]

for nb_name in notebooks:
    path = os.path.join("notebooks", nb_name)
    print(f"Executing {path}...", flush=True)
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
        
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}})
    client.execute()
    
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Successfully executed and saved {path} with outputs!", flush=True)

print("All 10 notebooks executed successfully with populated outputs.", flush=True)