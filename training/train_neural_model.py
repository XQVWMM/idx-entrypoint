import copy
import random

import numpy as np
import torch

from training.focal_loss import focal_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False  # hanya mengisi memori kosong; tidak mengubah hasil


def to_grid(data, split, n_days):
    """Kelas dan bobot sampel per (hari, saham); kelas -1 = tidak dipakai."""
    r, c, y = data.samples(split)
    target = np.full((n_days, len(data.tickers)), -1, "int64")
    target[r, c] = y
    weight = data.uniqueness if split == "train" else np.ones_like(data.uniqueness)
    put = lambda a, t: torch.as_tensor(a, dtype=t, device=data.device)
    return put(target, torch.int64), put(weight, torch.float32)


def forward(model, data, days):
    """Logit float32 [hari, saham, 3], nol untuk saham di luar jendela; di GPU bagian dalam model memakai bf16 agar memori cukup."""
    *inputs, stocks = data.inputs(days)
    with torch.autocast("cuda", torch.bfloat16, enabled=stocks.is_cuda):
        out = model(*inputs).float()
    return out.new_zeros(len(days), len(data.tickers), 3).scatter(1, stocks[..., None].expand_as(out), out)


@torch.no_grad()
def predict(model, data, split, batch_days=8):
    """Logit untuk sampel `split`, urut seperti data.samples(split)."""
    model.eval()
    days = data.days(split)
    grid = torch.cat([forward(model, data, d) for d in np.array_split(days, -(-len(days) // batch_days))]).cpu().numpy()
    r, c, _ = data.samples(split)
    return grid[r - days[0], c].astype(float)


def fit(model, data, config, seed):
    """Latih dengan early stopping pada loss validasi (label raw). Mengembalikan log per epoch."""
    o, gamma = config["optimizer"], config["loss"]["gamma"]
    order = np.random.default_rng(seed)
    target, weight = to_grid(data, "train", len(data.dates))
    class_weight = torch.as_tensor(data.class_weights(), dtype=torch.float32, device=data.device)
    y_val = torch.as_tensor(data.samples("val")[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    best, best_state, log = np.inf, None, []
    for epoch in range(1, o["max_epochs"] + 1):
        model.train()
        total = count = 0
        days = order.permutation(data.days("train"))
        for d in np.array_split(days, -(-len(days) // o["batch_days"])):
            y, w = target[d], weight[d]
            use = y >= 0
            loss = focal_loss(forward(model, data, d)[use], y[use], class_weight, gamma, w[use])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            total, count = total + loss.item(), count + 1
        val = focal_loss(torch.as_tensor(predict(model, data, "val")), y_val, class_weight.cpu().double(), gamma).item()
        log.append(dict(epoch=epoch, train_loss=total / count, val_loss=val))
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        elif epoch - int(np.argmin([e["val_loss"] for e in log])) - 1 >= o["patience"]:
            break
    model.load_state_dict(best_state)
    return log
