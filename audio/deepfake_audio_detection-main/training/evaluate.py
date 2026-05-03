"""
Evaluation Metrics for Deepfake Detection
==========================================

Implements standard metrics for speaker verification/spoofing detection:
- Equal Error Rate (EER)
- Accuracy, Precision, Recall, F1
- ROC and DET curves
- tandem Detection Cost Function (t-DCF)

Standard Metrics in Anti-Spoofing:
---------------------------------
1. EER (Equal Error Rate): The point where FAR = FRR
   - Lower is better
   - Standard metric for ASVspoof
   - Typical values: 1-10% for good systems

2. t-DCF: Application-dependent cost function
   - Combines CM (countermeasure) and ASV (speaker verification) errors
   - Used in ASVspoof challenge

3. AUC-ROC: Area under ROC curve
   - Threshold-independent metric
   - Higher is better (0.5 = random, 1.0 = perfect)
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import (
    roc_curve, 
    roc_auc_score, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import logging

logger = logging.getLogger(__name__)


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER).
    
    EER is the point where False Acceptance Rate equals False Rejection Rate.
    
    Args:
        y_true: Ground truth labels (0=bonafide, 1=spoof)
        y_scores: Predicted probabilities of spoof
        
    Returns:
        Tuple of (EER, threshold at EER)
    """
    # Get ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    
    # FRR = 1 - TPR (False Rejection Rate)
    frr = 1 - tpr
    
    # Find the point where FAR = FRR
    # FAR is FPR for the positive class (spoof)
    
    # Find intersection
    abs_diff = np.abs(fpr - frr)
    min_index = np.argmin(abs_diff)
    
    eer = (fpr[min_index] + frr[min_index]) / 2
    eer_threshold = thresholds[min_index]
    
    return float(eer), float(eer_threshold)


def compute_metrics(
    y_true: np.ndarray, 
    y_scores: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: Ground truth labels
        y_scores: Predicted probabilities
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    # Binary predictions
    y_pred = (y_scores > threshold).astype(int)
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # EER
    eer, eer_threshold = compute_eer(y_true, y_scores)
    
    # AUC-ROC
    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = 0.5  # Default if only one class present
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # FAR and FRR at given threshold
    far = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Acceptance Rate
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Rejection Rate
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'eer': float(eer),
        'eer_threshold': float(eer_threshold),
        'auc': float(auc),
        'far': float(far),
        'frr': float(frr),
        'threshold': float(threshold),
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn)
    }


def compute_min_dcf(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
    p_target: float = 0.01
) -> Tuple[float, float]:
    """
    Compute minimum Detection Cost Function.
    
    DCF = C_miss * P_miss * P_target + C_fa * P_fa * (1 - P_target)
    
    Args:
        y_true: Ground truth labels
        y_scores: Predicted probabilities
        c_miss: Cost of miss (false rejection)
        c_fa: Cost of false alarm (false acceptance)
        p_target: Prior probability of target (spoof)
        
    Returns:
        Tuple of (min_DCF, threshold)
    """
    # Get ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    # Compute DCF for each threshold
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    
    # Find minimum
    min_idx = np.argmin(dcf)
    min_dcf = dcf[min_idx]
    min_threshold = thresholds[min_idx]
    
    # Normalize by best constant system
    dcf_default = min(c_miss * p_target, c_fa * (1 - p_target))
    normalized_dcf = min_dcf / dcf_default
    
    return float(normalized_dcf), float(min_threshold)


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "ROC Curve"
) -> None:
    """
    Plot ROC curve with EER point.
    
    Args:
        y_true: Ground truth labels
        y_scores: Predicted probabilities
        save_path: Path to save the figure
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping ROC plot")
        return
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    eer, _ = compute_eer(y_true, y_scores)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # ROC curve
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    
    # Diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    # EER point
    eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
    ax.scatter([fpr[eer_idx]], [tpr[eer_idx]], c='r', s=100, 
               zorder=5, label=f'EER = {eer:.2%}')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_det_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "DET Curve"
) -> None:
    """
    Plot Detection Error Tradeoff (DET) curve.
    
    DET curves use deviate (probit) scale for both axes,
    making them appear more linear than ROC curves.
    
    Args:
        y_true: Ground truth labels
        y_scores: Predicted probabilities
        save_path: Path to save the figure
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        from scipy.stats import norm
    except ImportError:
        logger.warning("matplotlib/scipy not installed, skipping DET plot")
        return
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    # Convert to probit scale
    fpr_det = norm.ppf(np.clip(fpr, 1e-4, 1-1e-4))
    fnr_det = norm.ppf(np.clip(fnr, 1e-4, 1-1e-4))
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.plot(fpr_det, fnr_det, 'b-', linewidth=2)
    
    # EER line
    eer_line = np.linspace(-3, 3, 100)
    ax.plot(eer_line, eer_line, 'k--', linewidth=1, alpha=0.5)
    
    # Custom ticks
    ticks = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4]
    tick_labels = [f'{t*100:.1f}%' for t in ticks]
    tick_values = norm.ppf(ticks)
    
    ax.set_xticks(tick_values)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_values)
    ax.set_yticklabels(tick_labels)
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('False Negative Rate', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
) -> None:
    """
    Plot training curves.
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping training plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training & Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['val_accuracy'], 'g-')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Validation Accuracy')
    axes[0, 1].grid(True, alpha=0.3)
    
    # EER
    axes[1, 0].plot(epochs, history['val_eer'], 'm-')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('EER')
    axes[1, 0].set_title('Validation EER')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning Rate
    axes[1, 1].plot(epochs, history['learning_rate'], 'c-')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def print_metrics_table(metrics: Dict[str, float]) -> None:
    """Print metrics in a formatted table."""
    
    print("\n" + "=" * 50)
    print("EVALUATION METRICS")
    print("=" * 50)
    
    print(f"\n{'Metric':<25} {'Value':>15}")
    print("-" * 40)
    
    metric_order = [
        ('EER', 'eer', lambda x: f'{x:.2%}'),
        ('AUC-ROC', 'auc', lambda x: f'{x:.4f}'),
        ('Accuracy', 'accuracy', lambda x: f'{x:.2%}'),
        ('Precision', 'precision', lambda x: f'{x:.2%}'),
        ('Recall', 'recall', lambda x: f'{x:.2%}'),
        ('F1 Score', 'f1', lambda x: f'{x:.2%}'),
        ('FAR', 'far', lambda x: f'{x:.2%}'),
        ('FRR', 'frr', lambda x: f'{x:.2%}'),
        ('Threshold', 'threshold', lambda x: f'{x:.3f}'),
        ('EER Threshold', 'eer_threshold', lambda x: f'{x:.3f}'),
    ]
    
    for name, key, fmt in metric_order:
        if key in metrics:
            print(f"{name:<25} {fmt(metrics[key]):>15}")
    
    print("\n" + "=" * 50)
    print("CONFUSION MATRIX")
    print("=" * 50)
    
    tp = metrics.get('true_positives', 0)
    tn = metrics.get('true_negatives', 0)
    fp = metrics.get('false_positives', 0)
    fn = metrics.get('false_negatives', 0)
    
    print(f"\n{'':>15} {'Predicted':>20}")
    print(f"{'':>15} {'Bonafide':>10} {'Spoof':>10}")
    print(f"{'Actual':>8} {'Bonafide':>7} {tn:>10} {fp:>10}")
    print(f"{'':>8} {'Spoof':>7} {fn:>10} {tp:>10}")
    
    print("\n" + "=" * 50)
