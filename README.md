# clinical-fl-parity-gate
Code and results for the paper "Does Federated Learning Really Match Centralized Training? A Parity Test for Clinical Tabular Data" by Wasihun Ageru Feleke, Yeabsira Dereje Haile, Tarannum Bloch, Hirak Mazumdar and Sunil Kumar Singh.

Studies often say that federated learning matches centralized training because a significance test found no difference. This repository provides a test that checks whether such a claim is justified, and the experiments behind it.

## Contents
| Path | What it holds |
|---|---|
| `parity_gate/parity_gate.py` | The parity gate: labels a comparison as parity, gap, unresolved or invalid |
| `parity_gate/simulated_studies.py` | The 580 simulated studies that measure how often common parity rules are wrong |
| `parity_gate/outputs/` | Results of those studies and the 64 verdicts in the paper |
| `fedbench.py`, `tune_dev.py`, `run_all_experiments.py`, `analysis.py`, `phase2_rules.py` | The benchmark: nine federated methods against centralized and local-only baselines on seven public clinical cohorts, with leakage checks P1 to P6 |
| `results_v2/` | Per-split and summary results of the benchmark |
| `ANALYSIS_PLAN.md` | Planned comparisons and margins |

## Use the parity gate on your own results
```python
import sys; sys.path.insert(0, "parity_gate")
from parity_gate import parity_gate

# diffs: centralized score minus federated score on each cross-validation split
parity_gate({"C-MLP - FedAvg": diffs}, lift=0.29, delta=0.02, n_eval=202944)
```

## Install
```bash
git clone https://github.com/hirakmaa/clinical-fl-parity-gate.git
cd clinical-fl-parity-gate
pip install -r requirements.txt
```
The pinned `torch` build is for CUDA 13.0. On a machine without a GPU, install the matching CPU build instead.

## Check
```bash
python -m pytest -q parity_gate/test_parity_gate.py     # seconds; reproduces the 64 verdicts in the paper
python -m pytest -q -rs test_fedbench.py                # benchmark suite; downloads the datasets; three tests need a GPU
```

## Reproduce the paper
| Result | Command |
|---|---|
| Verdicts (Fig. 5, Table V) | `python parity_gate/reread_64_comparisons.py` |
| Simulated studies, analysis only (Fig. 3, Table III) | `python parity_gate/analyze_simulated_studies.py parity_gate/outputs/simulated_studies_per_split.csv out out` |
| Figs. 4 to 8 | `python parity_gate/make_figures.py results_v2/csv parity_gate/outputs/verdicts_64_comparisons.csv out` |
| Simulated studies, from scratch | `python parity_gate/simulated_studies.py 0 100 500,1000,2000,5000,10000`, then `0 40 20000` and `0 40 40000` (about 80 minutes on 4 CPU cores) |
| Full benchmark, from scratch | `python run_all_experiments.py --out-dir results_v2 --device cuda` |

`simulated_studies_reference.py` is a slower version that calls the benchmark code directly. It was used to check the fast version.

## Data
The datasets are not included. The benchmark code downloads missing files into `data/` the first time it needs them:
UCI Heart Disease (four sites), Kaggle Stroke Prediction, UCI Diabetes 130-US Hospitals, CDC BRFSS 2015 Diabetes Health Indicators, PIMA Indians Diabetes, Wisconsin Breast Cancer and Chronic Kidney Disease. The expected checksums are in `results_v2/csv/dataset_reproducibility_table.csv`. Running `test_fedbench.py` once fetches them all, including the BRFSS file that the simulated studies need.

## Notes
- `ANALYSIS_PLAN.md` was written before the final analysis. Its content is unchanged except that the target-venue line was removed and the manuscript folder was renamed. The signal cap in the parity gate was added later and is not in that plan.
- The benchmark code and `results_v2/` were first released by Wasihun Ageru Feleke at https://github.com/er-wasihunageru/clinical-tabular-fl-benchmark and archived at https://doi.org/10.5281/zenodo.25192276. The `parity_gate/` folder is new.
- Google Gemini and Anthropic Claude were used to help write the code.

## License
MIT, see `LICENSE`. The datasets are not covered and keep their own terms.
