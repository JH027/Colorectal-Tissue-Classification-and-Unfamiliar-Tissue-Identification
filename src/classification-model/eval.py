import numpy as np
import torch
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import random
from PIL import Image

def plot_roc_auc_curve(is_unknown, conf_score, dist_score):
    """Given the whether each sample is unknown, and the score calculated using
    confidence and distance from center strategy. Comput auc_roc scores and plot the 
    auc_roc curve"""
    fig, ax = plt.subplots()
    conf_fpr, conf_tpr, conf_thresholds = roc_curve(is_unknown, conf_score.numpy())
    dist_fpr, dist_tpr, dist_thresholds = roc_curve(is_unknown, dist_score.numpy())

    # Area Under Curve of ROC graph using the confusion score metric and distance from center metric
    conf_auc = auc(conf_fpr, conf_tpr) # these migh be same as roc_auc_score above
    dist_auc = auc(dist_fpr, dist_tpr)

    ax.plot(conf_fpr, conf_tpr, label = f"Confusion Score Predictions (AUC {conf_auc:3f})")
    ax.plot(dist_fpr, dist_tpr, label = f"Distance Prediction (AUC {dist_auc:3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance (AUC 0.5)")
    ax.set(
      xlabel="False Positive Rate",
      ylabel="True Positive Rate",
      title="ROC Curve For Prediction of Unknown Class"
    )
    ax.set_aspect("equal")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()

def plot_unknown_confidence_matrix(labels, scores, preds, threshold, method_name):
  """Plot confidence matrix where `positive` means identifying a unknown sample correctly"""

  final = preds.clone()
  final[scores > threshold] = -1

  known_mask = labels != -1
  unknown_mask = ~known_mask

  true_unknown =  (labels == -1).cpu().numpy()
  pred_unknown = (scores > threshold).cpu().numpy()

  cm = confusion_matrix(
      true_unknown, pred_unknown,
      labels=[False, True]
  )

  ConfusionMatrixDisplay(
      confusion_matrix=cm,
      display_labels=["Known", "Unknown"]
  ).plot(cmap="Blues", values_format="d", colorbar=False)
  plt.title(f"Unknown Dectection Confusion Matrix using {method_name}")
  plt.show()

  # threshold score below which `percentile` of known validation imgs fall
  print("threshold:", threshold.item())

  #of known test imgs, what % are both accepted and correctly classified
  print("known accuracy (with rejection):", (final[known_mask] == labels[known_mask]).float().mean().item())

  #correclty identified unknowns
  print("unknown detected:", (final[unknown_mask] == -1).float().mean().item())

  print("known wrongly rejected:", (final[known_mask] == -1).float().mean().item())
  print("overall accuracy (9 outcomes):", (final == labels).float().mean().item())

def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def plot_score_histogram(score, labels, threshold, xlabel="Distance to nearest class center"):
    """overlapping histograms of a score for known vs unknown images"""
    score, labels = _np(score), _np(labels)
    thr = float(threshold)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(score[labels != -1], bins=60, alpha=0.6, density=True, label="Known")
    ax.hist(score[labels == -1], bins=60, alpha=0.6, density=True, label="Unknown")
    ax.axvline(thr, color="k", linestyle="--", label=f"Threshold {thr:.1f}")
    ax.set(xlabel=xlabel, ylabel="Density", title="Score distribution: known vs unknown")
    ax.legend()
    plt.show()


def plot_confusion_matrix(labels, final, class_names):
    """9-outcome confusion matrix: known classes plus an Unknown/Rejected row and column"""
    labels, final = _np(labels), _np(final)
    order = list(range(len(class_names))) + [-1]
    cm = confusion_matrix(labels, final, labels=order)
    disp = ConfusionMatrixDisplay(cm, display_labels=list(class_names) + ["Unknown"])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion matrix (rows: true, columns: predicted)")
    plt.show()


def plot_unknown_assignments(preds, labels, class_names):
    """which known class the classifier picks for the unknown images before rejection."""
    preds, labels = _np(preds), _np(labels)
    counts = np.bincount(preds[labels == -1], minlength=len(class_names))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(class_names, counts)
    ax.set(ylabel="Unknown images", title="Closest known class assigned to unknown images")
    plt.show()


def plot_threshold_tradeoff(df, chosen=None):
    """df columns: percentile, unknown_detected, known_rejected, known_acc_with_rejection, overall_acc."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for col in ["unknown_detected", "known_rejected", "known_acc_with_rejection", "overall_acc"]:
        ax.plot(df["percentile"], df[col], marker="o", label=col)
    if chosen is not None:
        ax.axvline(chosen, color="k", linestyle="--", label=f"chosen {chosen}")
    ax.set(xlabel="Validation percentile for threshold", ylabel="Rate", title="Threshold tradeoff")
    ax.invert_xaxis()
    ax.legend(fontsize=8)
    plt.show()

def show_examples(test, labels, final, known, mask, title, n=4, seed=42):
    """Show up to n random test images where `mask` is True, with true and predicted names."""
    def name(i):
        return "UNKNOWN" if i == -1 else known[i]

    idx = mask.nonzero().flatten().tolist()
    if not idx:
        print(f"{title}: no examples")
        return
    idx = random.Random(seed).sample(idx, min(n, len(idx)))

    fig, axes = plt.subplots(1, len(idx), figsize=(3 * len(idx), 3.4), squeeze=False)
    for ax, i in zip(axes[0], idx):
        ax.imshow(Image.open(test[i][0]))
        ax.axis("off")
        ax.set_title(f"true: {name(labels[i].item())}\npred: {name(final[i].item())}", fontsize=9)
    fig.suptitle(title)
    plt.show()