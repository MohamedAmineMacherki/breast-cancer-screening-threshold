# Breast cancer from cell nuclei: accuracy is easy, the threshold is the real decision

The Wisconsin Diagnostic Breast Cancer data describes 569 breast masses by 30 measurements of the cell nuclei in a fine-needle aspirate (size, shape, texture). Almost any model reaches an AUC above 0.99. This project asks the clinically relevant question instead: where do you put the decision threshold when a missed cancer is far worse than an unnecessary biopsy, and does a threshold chosen on training data keep its promise on new patients?

![ROC curves and the sensitivity–specificity trade-off](figures/screening_1_roc_threshold.png)

## Results

569 tumours, 212 malignant (37%). Every number below is out-of-fold (5-fold stratified cross-validation). The 98%-sensitivity threshold is chosen inside each training fold with an inner cross-validation, and then applied unchanged to the test fold.

| Model | AUC | Threshold | Sensitivity | Specificity | Cancers missed | Benign tumours flagged |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression, 30 features | 0.995 | 0.5 | 95.8% | 99.7% | 9 | 1 |
| | | for 98% sensitivity | 97.2% | 93.6% | 6 | 23 |
| Random forest, 30 features | 0.991 | 0.5 | 92.9% | 97.5% | 15 | 9 |
| | | for 98% sensitivity | 97.6% | 92.2% | 5 | 28 |
| Logistic regression, 3 features | 0.993 | 0.5 | 94.8% | 98.0% | 11 | 7 |
| | | for 98% sensitivity | 98.1% | 95.2% | 4 | 17 |

- **The default threshold of 0.5 misses 9 to 15 cancers** out of 212, despite an AUC of 0.99.
- **Lowering the threshold to about 0.14** (logistic regression) cuts missed cancers to 4–6, at the price of 17–28 extra biopsies of benign masses.
- **The 98% target is not fully kept on new data:** sensitivities of 97.2–98.1% were measured on the held-out folds. A threshold must be checked on data it was not chosen on.
- **Three features** (worst concave points, worst radius, worst texture) do almost as well as 30. They were picked by hand, not selected inside the cross-validation, so this row is slightly optimistic.

![Calibration and the largest model weights](figures/screening_2_calibration_features.png)

Logistic regression is also the best calibrated model (Brier score 0.020 vs 0.030 for the random forest): when it says 80%, about 80% of those tumours are malignant. The features are strongly correlated (radius, perimeter and area measure nearly the same thing), so the weights show what the model uses, not which biology matters most.

## Run it

```bash
pip install -r requirements.txt
python screening.py
```

The data ships with scikit-learn (`load_breast_cancer`), so nothing needs downloading.

## Data

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository, CC BY 4.0. Wolberg WH, Street WN, Mangasarian OL. Street WN, Wolberg WH, Mangasarian OL, "Nuclear feature extraction for breast tumor diagnosis", Proc. SPIE 1905:861-870 (1993).

## Limitations

One hospital, data from the early 1990s, and a cancer prevalence (37%) much higher than in screening. Positive predictive values would be far lower in a screening population. Not a diagnostic tool.

## Next steps

- [ ] Report the threshold's sensitivity with a confidence interval (bootstrap over patients)
- [ ] Decision-curve analysis to compare thresholds by net benefit
- [ ] Repeat the threshold experiment with a realistic screening prevalence

## Licence

Code under the MIT licence. See [LICENSE](LICENSE).
