# Breast cancer from cell-nucleus measurements: accuracy is easy, choosing the operating point is the real question
# Wisconsin Diagnostic Breast Cancer data (ships with scikit-learn)
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, RED, GREY = "#2f6fd6", "#d1495b", "#8a8a8a"

d = load_breast_cancer()
X, y = d.data, 1 - d.target                     # y = 1 for malignant
names = list(d.feature_names)
print(f"{len(y)} tumours, {y.sum()} malignant ({y.mean():.0%}), {X.shape[1]} features")

models = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, max_iter=5000)),
    "Random forest": lambda: RandomForestClassifier(n_estimators=300, random_state=0),
}
three = [names.index(n) for n in ["worst concave points", "worst radius", "worst texture"]]

def sens_spec(y, pred): return np.mean(pred[y == 1]), np.mean(1 - pred[y == 0])

outer = StratifiedKFold(5, shuffle=True, random_state=0)
res = {}
for name, make in list(models.items()) + [("Logistic, 3 features", models["Logistic regression"])]:
    cols = three if "3 features" in name else slice(None)
    p = np.zeros(len(y)); thr_used = np.zeros(len(y))
    for tr, te in outer.split(X, y):
        m = make().fit(X[tr][:, cols], y[tr])
        # threshold for >= 98% sensitivity, chosen on the training fold only (inner cross-validated scores)
        p_tr = cross_val_predict(make(), X[tr][:, cols], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
        t = np.sort(p_tr[y[tr] == 1])[int(np.floor(0.02 * (y[tr] == 1).sum()))]
        p[te] = m.predict_proba(X[te][:, cols])[:, 1]; thr_used[te] = t
    res[name] = (p, thr_used)
    se5, sp5 = sens_spec(y, p >= 0.5); se98, sp98 = sens_spec(y, p >= thr_used)
    print(f"\n{name}: AUC {roc_auc_score(y, p):.3f}, Brier {brier_score_loss(y, p):.3f}")
    print(f"   threshold 0.5:                        sensitivity {se5:.1%}, specificity {sp5:.1%}, missed cancers {np.sum((p < 0.5) & (y == 1))}, benign flagged {np.sum((p >= 0.5) & (y == 0))}")
    print(f"   threshold set for 98% sens. on train: sensitivity {se98:.1%}, specificity {sp98:.1%}, missed cancers {np.sum((p < thr_used) & (y == 1))}, benign flagged {np.sum((p >= thr_used) & (y == 0))}")

# most influential features in the full logistic model (standardised coefficients)
lr = models["Logistic regression"]().fit(X, y)
coef = lr[-1].coef_[0]; top = np.argsort(-np.abs(coef))[:8]
print("\nlargest standardised coefficients (positive = more likely malignant):")
for i in top: print(f"   {names[i]:25s} {coef[i]:+.2f}")

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for (name, (p, t)), col in zip(res.items(), [BLUE, GREY, RED]):
    fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, color=col, lw=1.5, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
p, t = res["Logistic regression"]
for thr_pred, mk, lab in [(p >= 0.5, "o", "threshold 0.5"), (p >= t, "s", "threshold for 98% sensitivity")]:
    se, sp = sens_spec(y, thr_pred); ax[0].plot(1 - sp, se, mk, color="black", ms=7, mfc="white", label=f"Logistic, {lab}")
ax[0].set_xlim(-0.01, 0.3); ax[0].set_ylim(0.7, 1.005)
ax[0].set_xlabel("1 − specificity (benign tumours flagged)"); ax[0].set_ylabel("Sensitivity (cancers found)")
ax[0].set_title("ROC curves, out-of-fold (zoomed)"); ax[0].legend(frameon=False, fontsize=8, loc="lower right")
grid = np.linspace(0.01, 0.99, 99)
se_g = [np.mean(p[y == 1] >= g) for g in grid]; sp_g = [np.mean(p[y == 0] < g) for g in grid]
ax[1].plot(grid, se_g, color=RED, lw=1.8, label="Sensitivity"); ax[1].plot(grid, sp_g, color=BLUE, lw=1.8, label="Specificity")
ax[1].axvline(0.5, color=GREY, ls="--", lw=1); ax[1].axvline(np.median(t), color="black", ls=":", lw=1)
ax[1].text(0.51, 0.82, "0.5", color=GREY); ax[1].text(np.median(t) + 0.01, 0.78, f"{np.median(t):.2f}\n(98% target)", fontsize=8)
ax[1].set_xlabel("Decision threshold on predicted probability"); ax[1].set_ylim(0.75, 1.01); ax[1].legend(frameon=False)
ax[1].set_title("Logistic regression: the threshold trades cancers missed\nfor benign tumours sent to biopsy", fontsize=10)
fig.tight_layout(); fig.savefig("figures/screening_1_roc_threshold.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for (name, (p, t)), col in zip(res.items(), [BLUE, GREY, RED]):
    fp, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fp, "o-", color=col, ms=4, label=f"{name} (Brier {brier_score_loss(y, p):.3f})")
ax[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1); ax[0].set_xlabel("Predicted probability of cancer"); ax[0].set_ylabel("Observed fraction malignant")
ax[0].set_title("Calibration (out-of-fold)"); ax[0].legend(frameon=False, fontsize=8)
ax[1].barh(range(len(top))[::-1], coef[top], color=[RED if c > 0 else BLUE for c in coef[top]])
ax[1].set_yticks(range(len(top))[::-1], [names[i] for i in top], fontsize=8); ax[1].axvline(0, color="black", lw=.6)
ax[1].set_xlabel("Standardised coefficient"); ax[1].set_title("Logistic regression: largest weights\n(red: pushes towards malignant)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/screening_2_calibration_features.png"); plt.close(fig)
