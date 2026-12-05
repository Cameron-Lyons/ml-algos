# ML algorithms library

This repository provides a C++26 machine learning library for numeric tabular pipelines, built with Bazel. The library is the primary API, and the CLI wraps it. Input data uses headered CSV files, and saved models use the binary `MLALGOS` bundle format.

## Build and test

```sh
bazel build //app:ml-algos
bazel test //...
```

## CLI

```sh
./bazel-bin/app/ml-algos fit \
  --task regression \
  --algorithm ridge \
  --data data/regression.csv \
  --target target \
  --model /tmp/ridge.bundle

./bazel-bin/app/ml-algos eval \
  --task classification \
  --algorithm logistic \
  --data data/classification_binary.csv \
  --target label \
  --transformers standard_scaler

./bazel-bin/app/ml-algos tune \
  --task classification \
  --algorithm logistic \
  --data data/classification_binary.csv \
  --target label \
  --transformers standard_scaler \
  --cv-folds 4

./bazel-bin/app/ml-algos eval \
  --task anomaly \
  --algorithm isolation_forest \
  --data data/regression.csv \
  --target target \
  --transformers standard_scaler

./bazel-bin/app/ml-algos eval \
  --task clustering \
  --algorithm kmeans \
  --data data/clustering.csv \
  --target cluster \
  --transformers standard_scaler

./bazel-bin/app/ml-algos inspect --model /tmp/ridge.bundle

./bazel-bin/app/ml-algos predict \
  --model /tmp/ridge.bundle \
  --input data/regression_features.csv

# List supported algorithms
./bazel-bin/app/ml-algos list --task regression
```

Commands support `--json` for machine-readable output.

## Data contract

- Training, evaluation, and tuning CSV files must include a header row and numeric values.
- `--target` names the target column.
- Prediction CSV files must include a header row. Prediction matches feature columns by name against the saved model schema.
- Prediction ignores extra columns and returns an error if a required feature column is missing.

## Supported pipelines

### Regression

- `linear`
- `ridge`
- `lasso`
- `elasticnet`
- `linear_svr`
- `sgd_regression`
- `mlp`
- `knn`
- `kernel_knn`
- `decision_tree`
- `random_forest`
- `gradient_boosting`
- `voting`
- `stacking`

### Anomaly detection

- `isolation_forest` (scores in `[0, 1]`)
- `lof` (local outlier factor; scores near `1` indicate inliers, and larger scores indicate anomalies)

Higher scores indicate more anomalous points. The fitted threshold follows the configured contamination. Binary `--target` labels (`0` for normal, `1` for anomaly) enable precision, recall, and F1 during evaluation and tuning.

### Clustering

- `kmeans` (k-means++ initialization with restarts)
- `dbscan` (density-based; new points map to the nearest in-range core point, and `-1` marks noise)
- `gaussian_mixture` (diagonal-covariance EM)
- `agglomerative` (hierarchical with `single`, `complete`, or `average` linkage; new points map to the nearest training point's cluster)

Predictions return cluster assignments. Evaluation reports the cluster count, silhouette score, and noise ratio. Integer-like `--target` labels also enable the adjusted Rand index. Tuning selects candidates by silhouette score.

### Classification

- `logistic`
- `one_vs_rest_logistic`
- `softmax`
- `gaussian_nb`
- `linear_svm`
- `rbf_svm`
- `sgd_classification`
- `mlp`
- `knn`
- `kernel_knn`
- `decision_tree`
- `random_forest`
- `gradient_boosting`
- `adaboost`
- `voting`
- `stacking`

### Transformers

- `standard_scaler`
- `minmax_scaler`
- `pca` (optional `n_components`; keeps all components by default)

## Library layout

- `ml/core`: dense matrix, linear algebra, and metrics
- `ml/io`: headered CSV loading and binary model bundles
- `ml/preprocess`: transformer specs and implementations
- `ml/models`: typed estimator specs and model factories
- `ml/pipeline`: dataset types, splitters, evaluation, grid search, and `Pipeline`

## Model bundles

Each saved model is a binary bundle with these fields:

- a fixed `MLALGOS` magic header
- a version field
- a task ID
- an estimator ID and typed estimator spec
- a feature schema and target name
- class labels for classifiers
- transformer specs and fitted transformer state
- fitted estimator state
- checksum validation
