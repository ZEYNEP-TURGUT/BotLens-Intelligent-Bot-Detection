# BotLens – Intelligent Social Media Bot Detection with Big Data Analytics

An end-to-end, reproducible **Apache Spark (PySpark)** pipeline that detects bot accounts on Twitter
from **1,000,000 user profiles** of the [TwiBot-22](https://twibot22.github.io/) benchmark. The project
combines profile and behavioural features with **NLP (TF-IDF) on profile descriptions**, trains and
compares three **Spark MLlib** classifiers, and measures how the whole pipeline scales with
**CPU cores** and **DataFrame partitions**.

> Term project for **YZM 413 – Big Data**, Kocaeli University (2026–2027 Fall).

---

## Highlights

| | |
|---|---|
| **Data** | TwiBot-22 – 1,000,000 users, 3 source files (~786 MB), no records dropped |
| **Processing** | PySpark DataFrame API + Spark MLlib, single end-to-end notebook |
| **Features** | 31 profile / behavioural features + 20,000-term TF-IDF of the profile description |
| **Best model** | Gradient Boosted Trees – test **macro F1 0.697**, accuracy 0.756, ROC-AUC 0.762 |
| **Scalability** | Full pipeline 104.1 s → 48.2 s from 1 to 10 cores (**−53.7 %**) |
| **Reproducibility** | Two independent runs produce identical metrics, confusion matrices and charts |

---

## Dataset

**TwiBot-22** (NeurIPS 2022 Datasets and Benchmarks Track) is a graph-based Twitter bot detection
benchmark with ~1M users, 88.2M tweets and 170.1M edges (~104.5 GB in total).

- Project site: <https://twibot22.github.io/>
- GitHub: <https://github.com/LuoUndergradXJTU/TwiBot-22>
- Zenodo: <https://zenodo.org/records/7012904>

Access to the full dataset was granted by the authors for academic use. Considering storage and
compute resources, this project uses the **user-level files** only:

| File | Size | Content |
|---|---|---|
| `user.json` | 746.3 MB | Profile information of 1,000,000 users (Twitter API fields) |
| `label.csv` | 20.6 MB | Ground-truth label (`human` / `bot`) |
| `split.csv` | 19.5 MB | Official train / val / test split |

Tweet files (~97 GB) and the relation graph (`edge.csv`, ~6.2 GB) are **not** used.

**Class distribution (official split)**

| Split | Accounts | Human | Bot | Bot ratio |
|---|---:|---:|---:|---:|
| train | 700,000 | 645,414 | 54,586 | 7.80 % |
| val | 200,000 | 144,087 | 55,913 | 27.96 % |
| test | 100,000 | 70,556 | 29,444 | 29.44 % |

The data is imbalanced and the bot ratio differs strongly between train and val/test. A model that
labels every account as human reaches 70.6 % test accuracy while detecting no bots, so
**macro F1** and **bot-class metrics** are used for model selection.

> The dataset is not included in this repository. Place the three files under `data/raw/`.

---

## Pipeline

All steps are implemented as reusable functions in
[`notebooks/BotLens_End_to_End.ipynb`](notebooks/BotLens_End_to_End.ipynb). The same functions are used
both for the analysis and for the performance experiments.

```
load_raw → preprocess → engineer_features → build_text_features → train → evaluate
                                                                    └── run_pipeline(cores, partitions)
```

| Stage | Main operations |
|---|---|
| `load_raw` | Reads JSON / CSV with an explicit schema (avoids a second pass for schema inference) |
| `preprocess` | Inner join on `id`, drops `withheld` (99.99 % null), flattens `public_metrics`, null → empty text, timestamp conversion (UTC), `log1p` transform, text cleaning (URLs → `urltoken`, mentions → `mentiontoken`, numbers → `numtoken`) |
| `engineer_features` | 33 engineered features (31 profile features enter the models: the 6 raw ratio/rate columns are used only in `log1p` form, plus the 4 log-count columns from `preprocess`): follower/following ratios, account age and activity rates, username statistics, profile completeness flags, default profile image, entity counts, invalid-date flag, log-transformed ratios. Invalid creation dates are imputed with the **train-only** median |
| `build_text_features` | `RegexTokenizer` (Unicode letters) → multilingual `StopWordsRemover` (14 languages) → bigrams → deterministic vocabulary (top 20,000 terms by document frequency, `minDF = 20`) → `IDF`; `StandardScaler` for profile features; ANOVA-based `UnivariateFeatureSelector` (500 terms) for tree models. **Fitted on train only** |
| `train` | Class-weighted training (`weightCol`, weights computed from train) |
| `evaluate` | Confusion matrix computed in Spark; per-class, macro and weighted accuracy / precision / recall / F1; exact ROC-AUC and PR-AUC |

**Model selection.** Hyperparameters, the decision threshold (maximising validation macro F1) and the
best model are chosen on the **validation** split. The **test** split is used once, for the final
evaluation.

---

## Results

### Classification (test set, 100,000 accounts)

| Model | Threshold | Accuracy | Macro F1 | Weighted F1 | Bot precision | Bot recall | Bot F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (all human) | – | 0.7056 | 0.4137 | 0.5838 | – | 0.0000 | 0.0000 | – | – |
| Logistic Regression | 0.734 | 0.7161 | 0.6739 | 0.7221 | 0.5153 | 0.6049 | 0.5565 | 0.7362 | 0.5417 |
| Random Forest | 0.738 | 0.7401 | 0.6814 | 0.7376 | 0.5626 | 0.5276 | 0.5446 | 0.7489 | 0.6002 |
| **Gradient Boosted Trees** | 0.828 | **0.7559** | **0.6969** | **0.7519** | **0.5952** | 0.5343 | **0.5631** | **0.7615** | **0.6117** |

**Ablation (Logistic Regression, test macro F1):** profile only 0.6684 · text only 0.6619 ·
profile + text **0.6739**.

![Confusion matrices](results/charts/test_confusion_matrices.png)
![Per-class, macro and weighted metrics](results/charts/test_metrics_per_class.png)
![ROC and PR curves](results/charts/test_roc_pr_curves.png)
![Feature importance and indicative terms](results/charts/feature_importance_and_terms.png)

### Performance experiments

Whole pipeline (raw JSON → test evaluation), Logistic Regression, Apple Silicon (arm64, 10 logical
CPUs, 24 GB RAM), PySpark 3.5.10. A warm-up run is discarded, configurations run in randomised order
and each run uses a fresh `SparkSession`. Test macro F1 is identical (0.6739) in all 38 runs.

**A. CPU cores** (5 runs each, 16 partitions)

| Configuration | Mean time | Std | Time reduction | Speedup |
|---|---:|---:|---:|---:|
| `local[1]` | 104.1 s | 2.9 s | – | 1.00× |
| `local[2]` | 70.6 s | 1.1 s | 32.1 % | 1.47× |
| `local[4]` | 58.2 s | 1.8 s | 44.1 % | 1.79× |
| `local[10]` | 48.2 s | 3.1 s | 53.7 % | 2.16× |

The JSON loading stage does not speed up (0.92×) because a single multi-line JSON file is read by one
task, which limits the overall speedup (Amdahl's law). TF-IDF vectorisation scales best (2.84×).

**B. Partitions** (`repartition(n, "id")`, `local[10]`, 3 runs each)

| Partitions | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Mean time (s) | 74.1 | 57.3 | 48.8 | **45.0** | 48.2 | 51.1 |

Too few partitions leave cores idle; too many add task-scheduling overhead. The 8–16 range performs
best on this machine.

![Core benchmark](results/charts/benchmark_cores.png)
![Partition benchmark](results/charts/benchmark_partitions.png)

---

## Reproducibility

- Deterministic partitioning: `repartition(n, "id")` + `sortWithinPartitions("id")`
- Deterministic vocabulary (document frequency, ties broken alphabetically)
- Exact median (`relativeError = 0`) and exact AUC (`numBins = 0`)
- Fixed seeds and fixed Java locale (`en_US`) for case conversion

Two independent end-to-end runs produced byte-identical confusion matrices, per-class metrics,
feature importances and charts. Remaining differences are floating-point noise from Spark's
distributed aggregation order (≤ 10⁻¹⁰) and do not affect any reported value.

---

## Repository structure

```
BotLens-Intelligent-Bot-Detection/
├── notebooks/
│   ├── BotLens_End_to_End.ipynb      # final end-to-end pipeline (submission notebook)
│   └── development/                  # development notebooks (exploration and prototyping)
│       ├── 00_colab_setup.ipynb
│       ├── 01_data_exploration.ipynb
│       ├── 02_preprocessing.ipynb
│       └── 03_feature_engineering.ipynb
├── app/
│   └── streamlit_app.py              # Streamlit demo: single-account prediction with the saved model
├── results/
│   ├── charts/                       # figures generated by the notebooks
│   └── metrics/                      # metric tables and raw benchmark measurements (CSV)
├── data/                             # not tracked – raw and processed data
├── models/                           # not tracked – saved Spark ML models
├── requirements.txt
└── README.md
```

---

## How to run

**Requirements:** Python 3.11, Java 17 (OpenJDK), ~10 GB free RAM for the Spark driver.

```bash
git clone https://github.com/ZEYNEP-TURGUT/BotLens-Intelligent-Bot-Detection.git
cd BotLens-Intelligent-Bot-Detection
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Download `user.json`, `label.csv` and `split.csv` of TwiBot-22 into `data/raw/`.
2. Open `notebooks/BotLens_End_to_End.ipynb` with the `.venv` kernel and run all cells
   (about 10 minutes on the machine above).
3. Figures are written to `results/charts/`, tables to `results/metrics/` and models to `models/`.

The performance experiments take about 40 minutes, so they are disabled by default
(`RUN_BENCHMARKS = False`) and the notebook reads the recorded measurements from
`results/metrics/benchmark_runs_logistic_regression.csv`. Set `RUN_BENCHMARKS = True` to repeat them.

The notebook includes Google Colab support: it detects Colab, mounts Google Drive and uses
`MyDrive/BotLens/` as the project root. The final notebook has not been re-tested on Colab.

The executed notebook, all result files and the performance experiments in this repository were
produced on the Apple Silicon machine described above (Python 3.11.18, PySpark 3.5.10, Java 17,
10 GB driver memory). The notebook was also run on Windows (16 logical CPUs, Python 3.11.9); it
produced the same test confusion matrices and decision thresholds, while training times and some AUC
values differ slightly (below the fourth decimal for the test AUCs).

### Streamlit demo

`app/streamlit_app.py` is a small demo that scores a single, manually entered profile with the
best model saved by the notebook and shows the recorded test results.

1. Run the notebook once, so that `models/feature_pipeline` and `models/best_model_*` exist
   (the `models/` folder is not tracked in Git).
2. Start the app from the project root:

   ```bash
   streamlit run app/streamlit_app.py
   ```

Limitations: inputs are entered by hand and no live account data is collected; account age is
computed relative to 15 March 2022 (the dataset reference date); hashtag, mention, URL and cashtag
counts are extracted from the description with regular expressions, whereas the model was trained
on Twitter's `entities` field, so individual predictions may differ. Single-account predictions have
not been evaluated separately. On Windows, loading saved Spark models may require `winutils.exe` /
`HADOOP_HOME`.

---

## Limitations

- Only profile information and the profile description are used; tweet content and the social graph
  of TwiBot-22 are not included.
- The train split (7.8 % bots) and the val/test splits (28–29 % bots) have different class
  distributions; the validation-selected decision threshold partially compensates for this.
- No bot account in the training data is verified, so the model relies strongly on `is_verified`.
- Performance experiments use Logistic Regression; results for heavier models (e.g. GBT) may differ.

---

## Citation

Feng, S., Tan, Z., Wan, H., et al. *TwiBot-22: Towards Graph-Based Twitter Bot Detection.*
Advances in Neural Information Processing Systems (NeurIPS) 2022, Datasets and Benchmarks Track.
