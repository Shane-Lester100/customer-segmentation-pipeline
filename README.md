<div align="center">

# Customer Segmentation Pipeline

**Pinpoints which population segments are over-represented among customers, from messy survey data**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Context](https://img.shields.io/badge/built-2026-555555)

</div>

In my original course project, this pipeline took 891,221 people described by 85 messy demographic features, reduced them to 40 principal components that kept 89.1% of the variance, and found 4 segments. Mapping 191,652 customers onto those segments showed the business over-indexes on a wealthier, event-oriented, pragmatic group that returns fewer products. This repo is a clean, tested rewrite: every step is fitted once on the general population and reused on customers without refitting. Because the real data can't be shared, the repo ships a seeded synthetic data generator instead.

## At a glance
| | |
|---|---|
| **Problem** | A mail-order company wants to know which parts of the general population its customers come from, using demographic data full of "unknown" codes, near-empty columns and careless survey answers. |
| **Approach** | Spec-driven cleaning (unknown codes to NaN, Tukey-fence column and row filters), categorical and mixed-code encoding, median imputation and scaling, PCA, k-means, then each cluster's share of customers against its share of the population. |
| **Result** | Original run: 6 sparse columns and about 16% of rows dropped, 40 components kept 89.1% of variance, k = 4. Synthetic demo: the over-represented cluster holds 46.1% of customers against 15.2% of the population (3.0x). |
| **Stack** | Python 3.10+, pandas, scikit-learn, pytest |
| **Context** | Built in 2026 during Udacity's "Introduction to Machine Learning with PyTorch" program. No course code, notebook text or data is included; the demo runs on synthetic data. |

## How it works
```mermaid
flowchart LR
    A[Population and<br/>customer tables] --> B[Unknown codes to NaN<br/>from the feature spec]
    B --> C[Drop sparse columns<br/>Tukey fence, fixed at fit]
    C --> D[Drop sparse rows<br/>fence recomputed per dataset]
    D --> E[Encode categoricals,<br/>split mixed codes]
    E --> F[Median impute<br/>and standardize]
    F --> G[PCA]
    G --> H[k-means]
    H --> I[Customer vs population<br/>share per cluster]
```
1. A feature spec ([`feature_spec.csv`](src/segmentation/config/feature_spec.csv)) gives each column's type and the codes that mean "unknown". Those codes become NaN.
2. Columns whose missing count is above the Tukey upper fence (Q3 + 1.5 x IQR) are dropped. The list is fixed when the pipeline is fitted, so the model always sees the same features.
3. Rows are filtered with the same kind of fence, recomputed on each dataset.
4. Nine redundant or noisy columns named in [`pipeline.json`](src/segmentation/config/pipeline.json) are dropped. Multi-level categoricals are mode-filled and one-hot encoded, two packed codes are split into decade plus movement and wealth band plus life stage, and two-level codes are mapped onto 0/1.
5. Remaining gaps are filled with medians and every column that isn't two-level is standardized.
6. PCA reduces the features (40 components by default).
7. k-means groups the population (k = 4 by default; every run prints the elbow table).
8. Customers go through the same fitted steps, and each cluster's share of customers is compared with its share of the population.

## Results

### Original course project (2026, real data, not included)
| Step | Result |
|---|---|
| Input | 891,221 people x 85 features; 191,652 customers |
| Sparse columns | 6 dropped using Tukey's fences |
| Sparse rows | Rows with 8 or more missing values dropped (about 16%); they showed signs of random survey answering |
| PCA | 40 components, 89.1% of variance |
| First three components | Wealth and urban density; age and traditional values; personality traits |
| k-means | k = 4, chosen with the elbow method |
| Over-represented customer cluster | Wealthier, event-oriented, less likely to return products, pragmatic |
| Peak traced memory | 3.67 GB |

Source: outputs of my original 2026 notebook. Exact cluster percentages were only shown in a chart there, so they are left out.

### Synthetic demo (re-run in this repo)
Default settings, seed 42, from the Quick start commands below.

| Step | Result |
|---|---|
| Input | 40,000 population rows x 75 columns; 10,000 customers |
| Sparse columns | 6 dropped, exactly the 6 planted ones (fence: 10,576.75 missing values) |
| Sparse rows | More than 5 missing values: 15.6% of the population and 19.0% of customers dropped |
| Features | 90 after encoding (50 standardized, 40 two-level kept as 0/1) |
| PCA | 40 components, 88.0% of variance |
| Elbow | Mean squared distance falls 23.8%, 11.3% and 6.9% up to k = 4, then about 2.7% or less per extra cluster |
| Peak traced memory | 117.5 MB |

| Cluster | Population | Customers | Ratio | Planted segment behind it |
|---|---|---|---|---|
| 3 | 15.2% | 46.1% | 3.03 | affluent_event_seekers (87.5% of its rows) |
| 1 | 26.9% | 20.7% | 0.77 | family_mainstream (87.8%) |
| 2 | 30.1% | 21.9% | 0.73 | established_savers (89.9%) |
| 0 | 27.7% | 11.3% | 0.41 | young_urban (96.4%) |

The over-represented cluster sits well above the population average on wealth band (+1.16 SD), household income (+1.08), event orientation (+0.96) and rarely returning products (+0.95), and below it on dreaminess (-1.00). The generator planted that profile on purpose, mirroring the original finding, so this shows the pipeline recovering known structure from noisy, gappy data. It is not new evidence about real customers.

Rewrite check: before publishing, I ran my original notebook functions and this package side by side on the same synthetic data with the same seeds. All 30 stage-by-stage comparisons matched, from the NaN conversion to the k-means labels and the customer vs population shares: 27 bit-for-bit and 3 within 1e-9, a gap that comes from multithreaded k-means summation. Single-threaded, all 30 were bit-for-bit. The check stays local because it runs the course notebook.

## Data
The original project used a general-population sample and a mail-order company's customer data, provided for the course under the provider's terms. Those terms don't allow sharing, so none of that data, its documentation or its column names appear here.

[`synthetic.py`](src/segmentation/synthetic.py) generates a stand-in with the same kinds of structure, deterministic from a seed:
- four planted segments driving eight latent traits, with customers drawn from a skewed segment mix
- categorical, ordinal, numeric, interval and mixed-type columns with generic names such as `age_band`, `decade_movement` and `wealth_life_stage`
- scattered "unknown" codes, six mostly-empty columns, and blocks of rows that are mostly blank: careless respondents who answer mid-scale and skip a lot, and people whose neighbourhood data couldn't be matched

## Quick start
```bash
git clone https://github.com/Shane-Lester100/customer-segmentation-pipeline.git
cd customer-segmentation-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m segmentation generate --out data      # 40,000 population + 10,000 customer rows, seed 42
python -m segmentation run --data data --out results
pytest                                          # 38 offline tests, a few seconds
```
`run` prints the summary above and writes `summary.json`, cluster shares, the elbow table, explained variance, cluster profiles and per-row assignments to `results/`.

To use your own tables, write a spec and a config in the same format as the bundled ones, then use the command line (`--spec`, `--config`) or Python:
```python
from segmentation import FeatureSpec, PipelineConfig, SegmentationPipeline, compare_segments
from segmentation.datasets import load_table

spec = FeatureSpec.from_csv("my_spec.csv")
config = PipelineConfig.from_json("my_pipeline.json")
population = load_table("population.csv", spec)
customers = load_table("customers.csv", spec)

pipeline = SegmentationPipeline(spec, config).fit(population)
scored = pipeline.predict(customers)  # reuses every fitted step
print(compare_segments(pipeline.population_.labels, scored.labels, config.n_clusters))
```

## Project structure
```text
customer-segmentation-pipeline/
├── src/segmentation/
│   ├── spec.py            # feature spec: column types and "unknown" codes
│   ├── cleaning.py        # unknown codes to NaN, Tukey-fence column and row filters
│   ├── features.py        # one-hot, mixed-code splits, 0/1 binaries, impute and scale
│   ├── pipeline.py        # fit on the population, apply anywhere; elbow curve
│   ├── compare.py         # customer vs population shares, cluster profiles
│   ├── synthetic.py       # seeded synthetic population and customers
│   ├── report.py          # run the analysis, summarize, save tables
│   ├── memory.py          # tracemalloc peak-memory tracking
│   ├── datasets.py        # consistent CSV loading
│   ├── cli.py             # generate and run commands
│   └── config/
│       ├── feature_spec.csv   # spec for the 75 synthetic columns
│       └── pipeline.json      # column drops, mixed-code rules, PCA and k-means settings
├── tests/                 # offline pytest suite
└── pyproject.toml
```

## Design decisions
- I fit every step once on the general population and only transform the customers. Refitting on customers would move the cluster definitions and make the comparison meaningless.
- Dropped columns are fixed after fitting, but the row fence is recomputed for each dataset. The model needs the same features every time, while row positions can't carry over, so I reuse the method rather than the cut-off.
- I used Tukey's fences rather than a hand-picked missingness threshold, so the rule is explainable and travels to new data. On the course data, the rows it flagged looked like random answering, with an unnatural pile-up in the middle of the scale.
- I chose median imputation because outliers barely move it, and standardization because PCA and k-means are driven by variance and distance. Two-level columns stay as 0/1.
- Dataset-specific choices live in a spec CSV and a JSON config rather than in code, so pointing the pipeline at a new survey means editing two files.
- I kept the original PCA and k-means settings and seeds so the rewrite could be checked against my notebook stage by stage.

## What I'd do next
- Report the rows dropped for missingness as their own group next to the clusters, so the share of customers who couldn't be scored is visible.
- Back the elbow choice with silhouette scores and a stability check across seeds.
- Try a method built for mixed data types, such as k-prototypes, and compare segment quality.
- Save the fitted pipeline with joblib and add a scoring command for new customer files.

---
<sub>Built by <b>Shane Lester</b>, data analytics director building AI products for pricing, billing and data quality. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>
