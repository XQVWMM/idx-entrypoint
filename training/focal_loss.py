import torch


def focal_loss(logits, target, class_weight, gamma, sample_weight=None):
    """Focal cross-entropy berbobot kelas (pers. 9), dibagi jumlah sampel atau jumlah bobot sampel."""
    logp = logits.log_softmax(-1).gather(-1, target[:, None])[:, 0]
    loss = -class_weight[target] * (1 - logp.exp()) ** gamma * logp
    return loss.mean() if sample_weight is None else (loss * sample_weight).sum() / sample_weight.sum()
