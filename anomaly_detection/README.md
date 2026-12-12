# Low-compute anomaly detection baselines

These three modules start at the frozen DINO patch embeddings. They accept arrays shaped `(images, patches, feature_dimensions)` and use the NumPy and FAISS dependencies already in the root `requirements.txt`.

| Module | Purpose |
| --- | --- |
| [`calibration.py`](calibration.py) | Split normal images by category, aggregate patch scores, and select a threshold from held-out normal images. |
| [`patch_knn.py`](patch_knn.py) | Score patches against a capped, randomly sampled FAISS bank for one category. |
| [`spatial_gaussian.py`](spatial_gaussian.py) | Score patches against normal feature statistics at the same grid position. Use this baseline for consistently aligned images. |

## Update `Testing/mainpipeline.ipynb`

Cell numbers count from the first cell, including Markdown cells.

| Cells | Update |
| --- | --- |
| 2 and 7, imports and paths | Import the modules from the repo root. If the kernel starts in `Testing`, add its parent to `sys.path` before importing. Resolve `Dataset` and `Testing/patch_embeddings` from that same root. |
| 5, 7, 15, 32–33, dataset and patch cache | Carry the product category, defect label, and image path relative to `Dataset` alongside each embedding row. Use a dedicated patch loader or update the existing loader's consumers together. Sort categories and defect directories for reproducible extraction. For the configured `timm` model's tensor output, select patch tokens with `features[:, model.num_prefix_tokens:, :]` and validate their count against the actual grid height times width. Store that grid in the cache. Apply token slicing once before saving new caches. |
| 36–45, global PCA, FAISS bank, and kNN distances | Replace this block with the per-category loop below. Split whole normal images before fitting either scorer. Score calibration and test images against the fitted detector. The existing kNN distance caches represent the original global bank, so rebuild scores for this protocol. |
| 48–54, maps and image scores | Reshape the scorer output with the saved grid. Match anomalous test rows to masks by category, defect directory, and filename stem (MVTec adds `_mask` to the stem). Use `image_scores` for both calibration and test images. |
| 57–58, Optuna threshold search | Set the false-positive target before evaluating. Compare recall and observed false-positive rate at the calibrated threshold, and compute AUROC and average precision from continuous test scores. Report results per category and the equal-weight Global average across all 15 categories. Small calibration sets limit the precision of low false-positive targets. |

The current patch caches store embeddings and defect labels. They lack category IDs and image paths. For the first comparison, reuse them if you can verify the exact original row-to-image order and attach a manifest. Otherwise, regenerate the patch cache once with row metadata. The existing patch cache has 200 tokens per image after CLS removal, so that legacy format needs four register tokens stripped when read. A new cache written after all prefix tokens are removed should load with the existing loader's `n_register_tokens=0`.

If you compare against `GMM_study.ipynb`, update cells 11–17 to fit and calibrate using separate normal images. The current pooled tuning folds expose every test row to threshold selection.

## Example replacement for the scoring and threshold cells

This example assumes the dataset and cache changes above made `train_categories` and `test_categories` available as arrays aligned to `train_patches` and `test_patches`. Training rows come from `train/good`. Run both scorers on the same split. `top_k=1` reproduces max aggregation. Use `top_k=3` for a separate comparison with the same calibration and test aggregation.

```python
import numpy as np

from anomaly_detection.calibration import image_scores, normal_threshold, split_normal_images
from anomaly_detection.patch_knn import CappedPatchKNN
from anomaly_detection.spatial_gaussian import SpatialPatchGaussian

results = {}
top_k = 1
false_positive_target = 0.05  # Example operating point, set before evaluation.

for category in np.unique(test_categories):
    normal_rows = np.flatnonzero(train_categories == category)
    test_rows = np.flatnonzero(test_categories == category)
    fit_rows, calibration_rows = split_normal_images(len(normal_rows))

    for detector in (CappedPatchKNN(), SpatialPatchGaussian()):
        detector.fit(train_patches[normal_rows[fit_rows]])
        calibration_maps = detector.score_patches(train_patches[normal_rows[calibration_rows]])
        threshold = normal_threshold(
            image_scores(calibration_maps, top_k=top_k),
            false_positive_target=false_positive_target,
        )

        test_maps = detector.score_patches(test_patches[test_rows])
        scores = image_scores(test_maps, top_k=top_k)
        results[category, type(detector).__name__] = {
            "test_rows": test_rows,
            "patch_scores": test_maps,
            "image_scores": scores,
            "threshold": threshold,
            "predictions": scores > threshold,
        }
```

Start with `bottle` and `grid` by restricting the category loop. Time feature extraction and scoring separately, and compare both scorers on the same normal calibration splits before running the full dataset.
