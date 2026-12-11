"""Train SVM, Random Forest, XGBoost, and MLP with 5-fold CV."""

import json, warnings, pickle
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                              classification_report)
import xgboost as xgb

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR  = BASE_DIR / "results" / "conventional"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHORT = lambda s: s.replace("Tomato___", "").replace(" Two-spotted_spider_mite", "")


def load_data():
    with open(DATA_DIR / "features.pkl", "rb") as f:
        d = pickle.load(f)
    X = np.array(d["X"], dtype=np.float32)
    y = np.array(d["y"], dtype=int)
    names  = d["feature_names"]
    classes = [SHORT(c) for c in d["class_names"]]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, names, classes


def build_pipelines():
    pipelines = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=0.95, random_state=42)),
            ("clf",    SVC(kernel="rbf", C=10, gamma="scale",
                          probability=True, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(n_estimators=300,
                                              max_depth=None,
                                              random_state=42,
                                              n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    xgb.XGBClassifier(n_estimators=300,
                                          max_depth=6,
                                          learning_rate=0.1,
                                          use_label_encoder=False,
                                          eval_metric="mlogloss",
                                          random_state=42,
                                          n_jobs=-1,
                                          verbosity=0)),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=0.95, random_state=42)),
            ("clf",    MLPClassifier(hidden_layer_sizes=(512, 256, 128),
                                     activation="relu",
                                     max_iter=500,
                                     random_state=42,
                                     early_stopping=True,
                                     validation_fraction=0.1)),
        ]),
    }
    return pipelines


def run_cv(pipelines, X, y, class_names, n_splits=5):
    skf     = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {}

    for name, pipe in pipelines.items():
        print(f"\n  Running {name} ({n_splits}-fold CV)...")
        fold_preds, fold_trues = [], []
        fold_accs, fold_f1s   = [], []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_val)

            fold_accs.append(accuracy_score(y_val, y_pred))
            fold_f1s.append(f1_score(y_val, y_pred, average="macro"))
            fold_preds.extend(y_pred.tolist())
            fold_trues.extend(y_val.tolist())
            print(f"    Fold {fold+1}: acc={fold_accs[-1]:.4f}  F1={fold_f1s[-1]:.4f}")

        cm = confusion_matrix(fold_trues, fold_preds)
        cr = classification_report(fold_trues, fold_preds,
                                   target_names=class_names, output_dict=True)
        results[name] = {
            "fold_accs":  fold_accs,
            "fold_f1s":   fold_f1s,
            "mean_acc":   float(np.mean(fold_accs)),
            "std_acc":    float(np.std(fold_accs)),
            "mean_f1":    float(np.mean(fold_f1s)),
            "std_f1":     float(np.std(fold_f1s)),
            "cm":         cm.tolist(),
            "report":     cr,
            "preds":      fold_preds,
            "trues":      fold_trues,
        }
        print(f"    ► Mean acc={results[name]['mean_acc']:.4f} ± {results[name]['std_acc']:.4f}"
              f"  |  Mean F1={results[name]['mean_f1']:.4f} ± {results[name]['std_f1']:.4f}")

    return results


def get_feature_importance(pipelines, X, y, feature_names, class_names):
    importance_dict = {}

    for name in ["Random Forest", "XGBoost"]:
        print(f"\n  Feature importance: {name}...")
        pipe = pipelines[name]
        pipe.fit(X, y)
        clf = pipe.named_steps["clf"]

        if hasattr(clf, "feature_importances_"):
            fi  = clf.feature_importances_
            top_idx  = np.argsort(fi)[::-1][:30]
            top_names = [feature_names[i] for i in top_idx]
            top_vals  = fi[top_idx]
        else:
            fi        = np.ones(len(feature_names))
            top_names = feature_names[:30]
            top_vals  = fi[:30]

        importance_dict[name] = {
            "names": top_names,
            "values": top_vals.tolist(),
        }

    return importance_dict


def plot_confusion_matrix(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(12, 10))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-7)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True",      fontsize=11)
    ax.set_title(title,        fontsize=13)
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_comparison_bars(results, out_path):
    names  = list(results.keys())
    accs   = [results[n]["mean_acc"]  for n in names]
    f1s    = [results[n]["mean_f1"]   for n in names]
    acc_sd = [results[n]["std_acc"]   for n in names]
    f1_sd  = [results[n]["std_f1"]    for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w/2, accs, w, yerr=acc_sd, capsize=5, label="Accuracy",
                color="#4C72B0", alpha=0.85)
    b2 = ax.bar(x + w/2, f1s,  w, yerr=f1_sd,  capsize=5, label="Macro F1",
                color="#DD8452", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Conventional ML — 5-fold CV Performance", fontsize=13)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", alpha=0.3)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_feature_importance(importance_dict, out_path):
    n_models = len(importance_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 8))
    if n_models == 1:
        axes = [axes]

    for ax, (mname, imp) in zip(axes, importance_dict.items()):
        top_n  = 20
        names  = imp["names"][:top_n][::-1]
        values = imp["values"][:top_n][::-1]
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
        ax.barh(names, values, color=colors)
        ax.set_title(f"{mname} — Top {top_n} Features", fontsize=11)
        ax.set_xlabel("Feature Importance", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle("Feature Importance Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 60)
    print("Step 3: Conventional ML Classifiers")
    print("=" * 60)

    X, y, feature_names, class_names = load_data()
    print(f"  Loaded: {X.shape[0]} samples × {X.shape[1]} features, {len(class_names)} classes")

    pipelines = build_pipelines()
    results = run_cv(pipelines, X, y, class_names)
    importance = get_feature_importance(pipelines, X, y, feature_names, class_names)

    print("\n  Generating plots...")

    for name, res in results.items():
        cm_arr = np.array(res["cm"])
        plot_confusion_matrix(
            cm_arr, class_names,
            f"{name} — Confusion Matrix (5-fold CV)",
            OUT_DIR / f"cm_{name.replace(' ','_')}.png"
        )

    plot_comparison_bars(results, OUT_DIR / "comparison_bars.png")
    plot_feature_importance(importance, OUT_DIR / "feature_importance.png")

    summary = {name: {
        "mean_acc": r["mean_acc"],
        "std_acc":  r["std_acc"],
        "mean_f1":  r["mean_f1"],
        "std_f1":   r["std_f1"],
        "fold_accs": r["fold_accs"],
        "fold_f1s":  r["fold_f1s"],
    } for name, r in results.items()}

    with open(OUT_DIR / "ml_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(OUT_DIR / "ml_full_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print("\n  ═══ Summary ═══")
    print(f"  {'Model':<18} {'Acc':>8} {'±':>5} {'F1':>8} {'±':>5}")
    print(f"  {'-'*50}")
    for name, r in results.items():
        print(f"  {name:<18} {r['mean_acc']:>8.4f} {r['std_acc']:>5.4f} "
              f"{r['mean_f1']:>8.4f} {r['std_f1']:>5.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
