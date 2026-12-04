from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt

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