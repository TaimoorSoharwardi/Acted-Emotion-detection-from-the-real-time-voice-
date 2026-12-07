import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CACHE_PATH = ARTIFACTS_DIR / "feature_cache_3bb.npz"
MODEL_PATH = ARTIFACTS_DIR / "RealTime_SER_Model.joblib"

CLASSES = ["anger", "disgust", "fear", "happiness", "sadness"]
CLASS_COLORS = {
    "anger": "#ef4444",
    "disgust": "#84cc16",
    "fear": "#a855f7",
    "happiness": "#f59e0b",
    "sadness": "#3b82f6",
}


def l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


def compute_and_save_results() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE_PATH, allow_pickle=False)
    model_pkg = joblib.load(MODEL_PATH)
    temperature = float(model_pkg["temperature"])

    X = np.hstack([
        l2_normalize_rows(cache["X_msp"]),
        l2_normalize_rows(cache["X_wavlm"]),
        l2_normalize_rows(cache["X_w2v"]),
        l2_normalize_rows(cache["X_adv"]),
    ]).astype(np.float32)
    y = cache["labels"]
    c2i = {c: i for i, c in enumerate(CLASSES)}
    y_int = np.array([c2i[v] for v in y])

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = make_pipeline(StandardScaler(), RidgeClassifier(alpha=500.0))

    oof_probs = np.zeros((len(y), len(CLASSES)), dtype=np.float64)
    oof_preds = np.empty(len(y), dtype=object)
    fold_metrics = []

    for fold_idx, (tr, va) in enumerate(cv5.split(X, y), start=1):
        pipe.fit(X[tr], y[tr])
        tr_dec = pipe.decision_function(X[tr])
        va_dec = pipe.decision_function(X[va])

        tr_probs = softmax(tr_dec / temperature, axis=1)
        va_probs = softmax(va_dec / temperature, axis=1)

        tr_preds = np.array(CLASSES)[tr_probs.argmax(axis=1)]
        va_preds = np.array(CLASSES)[va_probs.argmax(axis=1)]

        oof_probs[va] = va_probs
        oof_preds[va] = va_preds

        fold_metrics.append({
            "fold": fold_idx,
            "train_acc": round(float(accuracy_score(y[tr], tr_preds)), 4),
            "val_acc": round(float(accuracy_score(y[va], va_preds)), 4),
            "train_loss": round(float(log_loss(y_int[tr], tr_probs, labels=list(range(len(CLASSES))))), 4),
            "val_loss": round(float(log_loss(y_int[va], va_probs, labels=list(range(len(CLASSES))))), 4),
        })

    # Overall & per-class metrics
    overall_acc = float(accuracy_score(y, oof_preds))
    prec, rec, f1, sup = precision_recall_fscore_support(y, oof_preds, labels=CLASSES, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y, oof_preds, average="macro", zero_division=0)
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(y, oof_preds, average="weighted", zero_division=0)
    mean_val_loss = float(np.mean([m["val_loss"] for m in fold_metrics]))
    mean_train_acc = float(np.mean([m["train_acc"] for m in fold_metrics]))
    mean_train_loss = float(np.mean([m["train_loss"] for m in fold_metrics]))

    # Multi-class ROC-AUC
    y_bin = label_binarize(y_int, classes=list(range(len(CLASSES))))
    roc_data = {}
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], oof_probs[:, i])
        roc_data[cls] = {"fpr": fpr, "tpr": tpr, "auc": float(auc(fpr, tpr))}

    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), oof_probs.ravel())
    roc_micro_auc = float(auc(fpr_micro, tpr_micro))
    roc_macro_auc = float(np.mean([roc_data[c]["auc"] for c in CLASSES]))

    # Regularization-path Validation Accuracy & Validation Loss curve
    alphas = [50000.0, 20000.0, 10000.0, 5000.0, 2500.0, 1000.0, 500.0, 250.0, 100.0]
    reg_curve = []
    for alpha in alphas:
        m_reg = make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha))
        tr_accs, va_accs, tr_losses, va_losses = [], [], [], []
        for tr, va in cv5.split(X, y):
            m_reg.fit(X[tr], y[tr])
            tp = softmax(m_reg.decision_function(X[tr]) / temperature, axis=1)
            vp = softmax(m_reg.decision_function(X[va]) / temperature, axis=1)
            tr_accs.append(accuracy_score(y[tr], np.array(CLASSES)[tp.argmax(1)]))
            va_accs.append(accuracy_score(y[va], np.array(CLASSES)[vp.argmax(1)]))
            tr_losses.append(log_loss(y_int[tr], tp, labels=list(range(len(CLASSES)))))
            va_losses.append(log_loss(y_int[va], vp, labels=list(range(len(CLASSES)))))
        reg_curve.append({
            "alpha": alpha,
            "train_acc": round(float(np.mean(tr_accs)), 4),
            "val_acc": round(float(np.mean(va_accs)), 4),
            "train_loss": round(float(np.mean(tr_losses)), 4),
            "val_loss": round(float(np.mean(va_losses)), 4),
        })

    # Confusion Matrix
    cm = confusion_matrix(y, oof_preds, labels=CLASSES)

    # 1. Save Confusion Matrix figure
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES).plot(cmap="Blues", ax=ax)
    ax.set_title(f"5-Fold CV Confusion Matrix (Accuracy: {overall_acc*100:.2f}%)")
    plt.tight_layout()
    cm_path = ARTIFACTS_DIR / "Enhanced_Confusion_Matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    # 2. Save Multi-Class ROC Curve figure
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for cls in CLASSES:
        d = roc_data[cls]
        ax.plot(d["fpr"], d["tpr"], lw=2.2, color=CLASS_COLORS[cls], label=f"{cls.capitalize()} (AUC = {d['auc']:.4f})")
    ax.plot(fpr_micro, tpr_micro, linestyle="--", lw=2.2, color="#0f172a", label=f"Micro-Average (AUC = {roc_micro_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle=":", lw=1.5, color="#94a3b8", label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"One-vs-Rest Multi-Class ROC Curve (Macro AUC = {roc_macro_auc:.4f})")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    roc_path = ARTIFACTS_DIR / "ROC_Curve.png"
    plt.savefig(roc_path, dpi=150)
    plt.close(fig)

    # 3. Save Val Acc & Val Loss figure (Per-Fold + Regularization Curve)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    folds = [f"Fold {m['fold']}" for m in fold_metrics]
    va_acc_pct = [m["val_acc"] * 100 for m in fold_metrics]
    va_loss_vals = [m["val_loss"] for m in fold_metrics]

    ax1 = axes[0]
    bars = ax1.bar(folds, va_acc_pct, color="#2563eb", alpha=0.88, width=0.52, label="Val Accuracy (%)")
    ax1.axhline(overall_acc * 100, color="#059669", linestyle="--", lw=1.8, label=f"Mean Val Acc ({overall_acc*100:.2f}%)")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_title("5-Fold Validation Accuracy & Loss")
    for b, v in zip(bars, va_acc_pct):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.plot(folds, va_loss_vals, color="#ef4444", marker="o", lw=2.2, label=f"Val Loss (Mean {mean_val_loss:.4f})")
    ax1_r.set_ylabel("Validation Log-Loss", color="#ef4444")
    ax1_r.set_ylim(0, max(va_loss_vals) * 1.45)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5)

    ax2 = axes[1]
    x_labels = [f"{int(r['alpha'])}" for r in reg_curve]
    ax2.plot(x_labels, [r["train_acc"] * 100 for r in reg_curve], marker="s", lw=2, color="#0284c7", label="Train Acc (%)")
    ax2.plot(x_labels, [r["val_acc"] * 100 for r in reg_curve], marker="o", lw=2.4, color="#16a34a", label="Val Acc (%)")
    ax2.axvline("500", color="#64748b", linestyle=":", lw=1.6, label="Selected alpha=500")
    ax2.set_xlabel("Ridge Regularization (alpha: High -> Low Complexity)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(75, 103)
    ax2.set_title("Train/Val Accuracy & Log-Loss vs. Complexity")
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(x_labels, [r["train_loss"] for r in reg_curve], marker="^", linestyle="--", lw=1.8, color="#f97316", label="Train Loss")
    ax2_r.plot(x_labels, [r["val_loss"] for r in reg_curve], marker="d", linestyle="--", lw=2.0, color="#dc2626", label="Val Loss")
    ax2_r.set_ylabel("Log-Loss", color="#dc2626")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="center left", fontsize=8)

    plt.tight_layout()
    val_curve_path = ARTIFACTS_DIR / "Val_Acc_Val_Loss.png"
    plt.savefig(val_curve_path, dpi=150)
    plt.close(fig)

    per_class_rows = []
    for i, cls in enumerate(CLASSES):
        per_class_rows.append({
            "class": cls,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1_score": round(float(f1[i]), 4),
            "roc_auc": round(float(roc_data[cls]["auc"]), 4),
            "support": int(sup[i]),
        })

    summary = {
        "overall": {
            "accuracy": round(overall_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(w_p), 4),
            "weighted_recall": round(float(w_r), 4),
            "weighted_f1": round(float(w_f1), 4),
            "val_accuracy": round(overall_acc, 4),
            "val_loss": round(mean_val_loss, 4),
            "train_accuracy": round(mean_train_acc, 4),
            "train_loss": round(mean_train_loss, 4),
            "roc_auc_macro": round(roc_macro_auc, 4),
            "roc_auc_micro": round(roc_micro_auc, 4),
            "n_samples": int(len(y)),
            "cv10_accuracy": round(float(model_pkg["metrics"].get("cv10_accuracy", 0.0)), 4),
            "mean_holdout_accuracy": round(float(model_pkg["metrics"].get("mean_holdout_accuracy", 0.0)), 4),
        },
        "per_class": per_class_rows,
        "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
        "fold_metrics": fold_metrics,
        "reg_curve": reg_curve,
        "roc_curves": {
            cls: {
                "fpr": [round(float(v), 5) for v in roc_data[cls]["fpr"]],
                "tpr": [round(float(v), 5) for v in roc_data[cls]["tpr"]],
                "auc": round(float(roc_data[cls]["auc"]), 4),
            }
            for cls in CLASSES
        },
    }

    summary_path = ARTIFACTS_DIR / "results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def print_terminal_report(summary: dict) -> None:
    ov = summary["overall"]
    print("\n" + "=" * 72)
    print("REAL-TIME SPEECH EMOTION RECOGNITION — EVALUATION RESULTS (5-FOLD CV)")
    print("=" * 72)

    summary_df = pd.DataFrame([{
        "Val Acc": f"{ov['val_accuracy']*100:.2f}%",
        "Val Loss": f"{ov['val_loss']:.4f}",
        "Macro Precision": f"{ov['macro_precision']*100:.2f}%",
        "Macro Recall": f"{ov['macro_recall']*100:.2f}%",
        "Macro F1": f"{ov['macro_f1']*100:.2f}%",
        "Macro ROC-AUC": f"{ov['roc_auc_macro']:.4f}",
    }])
    print("\n[1] Overall Summary:")
    print(summary_df.to_string(index=False))

    cls_df = pd.DataFrame(summary["per_class"])
    for col in ["precision", "recall", "f1_score"]:
        cls_df[col] = (cls_df[col] * 100).map(lambda v: f"{v:.2f}%")
    print("\n[2] Per-Class Metrics Table:")
    print(cls_df.to_string(index=False))

    fold_df = pd.DataFrame(summary["fold_metrics"])
    fold_df["train_acc"] = (fold_df["train_acc"] * 100).map(lambda v: f"{v:.2f}%")
    fold_df["val_acc"] = (fold_df["val_acc"] * 100).map(lambda v: f"{v:.2f}%")
    print("\n[3] 5-Fold Validation Accuracy & Validation Loss:")
    print(fold_df.to_string(index=False))

    cm_info = summary["confusion_matrix"]
    cm_df = pd.DataFrame(cm_info["matrix"], index=[f"true:{c}" for c in cm_info["labels"]], columns=[f"pred:{c}" for c in cm_info["labels"]])
    print("\n[4] Confusion Matrix:")
    print(cm_df.to_string())

    print("\nSaved charts & JSON:")
    print(f"  - {ARTIFACTS_DIR / 'Enhanced_Confusion_Matrix.png'}")
    print(f"  - {ARTIFACTS_DIR / 'ROC_Curve.png'}")
    print(f"  - {ARTIFACTS_DIR / 'Val_Acc_Val_Loss.png'}")
    print(f"  - {ARTIFACTS_DIR / 'results_summary.json'}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    data = compute_and_save_results()
    print_terminal_report(data)
