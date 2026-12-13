# Experimental contextual selection

Start with the calibrated fixed configuration as a baseline. To explore workflow overrides, exact nearest-neighbor (KNN) selection or composite adaptive recovery paths in the optimizer, set `allow_experimental=True`. KNN also requires a positive `neighbors` setting large enough for `min_cases`, a versioned local embedding and supported paired outcomes. A workflow, KNN or adaptive recovery plan remains exploratory even after holdout replay. Serving such a plan requires `adoption_mode="exploratory"` as well as `allow_experimental=True`. The holdout compares the frozen policy to the declared reference. An independently evaluated calibrated-fixed arm would be needed to establish incremental gain over that simpler strategy. Fixed selection needs no embeddings or vector database.

## Workflows and neighborhood coverage

A workflow label comes from trusted host context. Use an encoder/version as the embedding `space` and maintain consistent dimensionality. Exact cosine retrieval compares compatible vectors within the workflow, subject to `min_similarity`. The host pays for encoding and retrieval, so give the policy `knn_overhead_ms` and `knn_overhead_microusd`. An unfamiliar workflow or sparse, incompatible neighborhood supplies no positive evidence for a contextual downgrade. Inspect the decision reason and fallback; hard eligibility checks still apply.

During calibration, leave the query and related members of its cluster out of its neighborhood. Similar language can occur on tasks with different difficulty or failure risk. Compare the resulting choices to the eligible fixed reference, calibrated fixed choice and simpler workflow rules on fresh clusters.

## Lower-level hybrid estimator

`parion.experimental.NeighborhoodGain` estimates a difference in paired outcomes, keyed by the registered deployment pair, workload and rubric. It returns neighbor IDs, missing paired measurements, effective sample size and any fallback reason. Weight concentration reduces effective support even when many neighbors are present. Its optional `hybrid=True` combines cosine similarity with shared declared signals. The module estimates gain; selection, qualification and dispatch require their respective application controls.

## Composite recovery

A separately registered recovery path represents the *whole trajectory*. Include validation time, switching overhead, all attempts and unresolved charges in paired outcomes and quotes. Calibrate the composite against simpler eligible fixed choices. The host still decides whether a particular failed operation may safely be repeated, whether a deadline is enforceable and how to meter the retry. Deterministic post-validation recovery checks can also be used independently of adaptive policy fitting.
