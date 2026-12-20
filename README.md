<div align="center">

# Customer Segmentation with PCA and K-Means

**Unsupervised learning on demographic data for about 890,000 people: find which population segments a mail-order company's customers over-index on**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Methods](https://img.shields.io/badge/methods-PCA%20%C2%B7%20k--means-555555)

</div>

A mail-order company wants to know who its customers are compared with the general population, so it can aim marketing at the people most likely to buy. This project cleans a large, messy demographic dataset with more than 80 features, compresses it with PCA, clusters the population with k-means, and maps the company's customers into the same clusters to see which segments they're over- and under-represented in.

## At a glance
| | |
|---|---|
| **Problem** | Find the population segments that make up a company's core customer base, from high-dimensional survey data with heavy missingness. |
| **Approach** | Data-driven cleaning of missing values, feature re-encoding, median imputation and scaling, PCA to 40 components (90% of variance), k-means on the population, then cluster-by-cluster comparison with the customer base. |
| **Result** | Customers over-index on a segment that is wealthier, more event-oriented, far less likely to return products, and pragmatic rather than dreamy: a conservative, low-maintenance buyer. |
| **Stack** | Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter |

## How it works
1. **Clean the data.** Drop the six columns with the most missing values, using Tukey's fences to set the cutoff instead of an arbitrary threshold. Drop rows with too many missing values (about 16% of the data) after checking that they show signs of random survey answers.
2. **Re-encode features.** One-hot encode the categorical columns, drop one with 44 categories as too noisy, and split two mixed-type features into separate variables: generation and movement from `PRAEGENDE_JUGENDJAHRE`, and wealth and life stage from `CAMEO_INTL_2015`.
3. **Scale and reduce.** Fill remaining gaps with the median, standardize every feature, and keep 40 principal components, which explain 90% of the variance.
4. **Interpret the components.** For example, the first component tracks lower wealth and denser, more urban areas.
5. **Cluster.** Run k-means on the population and choose 4 clusters where the average distance levels off.
6. **Compare.** Put the customers through the same pipeline and compare their cluster shares with the population's.

## Findings
Compared with the general population, the company's customers over-index on a segment that is:
- **wealthier,** by household income and wealth scores
- **more drawn to sensual and event-oriented experiences**
- **much less likely to return products**
- **pragmatic rather than dreamy:** a conservative, low-maintenance buyer profile

That points marketing toward affluent, practical buyers and suggests return-related costs in this segment will be low.

## Design decisions
- **Missingness handled with statistics, not guesses.** Tukey's fences set the column cutoff, and dropped rows were inspected before removal.
- **Median imputation.** It's robust to the skewed distributions in survey data.
- **Standardization before PCA and k-means.** Both rely on distance and variance, so unscaled features would dominate.
- **Simplicity in k.** Four clusters, where the elbow flattens, keep the segments interpretable for a marketing team.

## About the notebook
The demographic and customer data belong to Bertelsmann Arvato Analytics and can't be shared, so they aren't included. The notebook keeps every chart (missing-data distributions, PCA explained variance, cluster selection, and customers vs. population), which summarize the data rather than show individual records. Tables and printed outputs were removed so no data rows appear.

## What I'd do next
- Validate the choice of k with silhouette scores, and compare with a Gaussian mixture model.
- Turn the segment profile into a supervised response model that scores new prospects.

## Files
| File | What it is |
|---|---|
| `customer_segmentation.ipynb` | Cleaning, PCA, clustering and the customer comparison, with charts |

Originally a Udacity course project (Machine Learning program, August 2026); Udacity provided the base notebook, and Bertelsmann Arvato Analytics provided the data. I wrote this README in collaboration with Claude.

---
<sub>Built by <b>Shane Lester</b>. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>
