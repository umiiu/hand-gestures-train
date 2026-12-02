from pathlib import Path

import numpy as np

from augment import mirror_feat


def build_reference(X, y, groups, is_dup, n_per_class=300, pct=99, seed=0):
    """Chọn tối đa n_per_class mẫu gốc mỗi class làm "mẫu tham chiếu", và tính ngưỡng khoảng cách mỗi class.
    Ngưỡng được tính TRÊN CHÍNH tập tham chiếu này (đúng cách app đo khi chạy):
    với mỗi mẫu, khoảng cách đến mẫu GẦN NHẤT của cùng class nhưng ở video/đoạn KHÁC, rồi lấy phân vị `pct`."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    n_classes = int(y.max()) + 1
    ref_X, ref_y = [], []
    thr = np.full(n_classes, np.nan, dtype=np.float32)
    for c in range(n_classes):
        idx = np.where((y == c) & ~is_dup)[0]
        if len(idx) == 0:
            continue
        ref = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False)
        R = X[ref]
        ref_X.append(R)
        ref_y += [c] * len(ref)
        Rg = groups[ref]
        D = np.linalg.norm(R[:, None, :] - R[None, :, :], axis=2)
        D[Rg[:, None] == Rg[None, :]] = np.inf          # chỉ so với mẫu ở video/đoạn khác
        d_best = D.min(axis=1)
        d_best = d_best[np.isfinite(d_best)]
        if len(d_best):
            thr[c] = np.percentile(d_best, pct)
    return {"X": np.concatenate(ref_X).astype(np.float32), "y": np.array(ref_y), "thr": thr}


class Rejector:
    """Từ chối kết quả khi đặc trưng quá xa mọi mẫu đã học của class được đoán (gesture lạ)."""

    def __init__(self, path="reject.npz", margin=1.3):
        d = np.load(path)
        self.X, self.y, self.thr = d["X"], d["y"], d["thr"]
        self.margin = margin
        self.by_class = {int(c): self.X[self.y == c] for c in np.unique(self.y)}

    def check(self, k, feat):
        """Trả về (chấp nhận?, khoảng cách, giới hạn)."""
        ref = self.by_class.get(int(k))
        t = self.thr[int(k)] if int(k) < len(self.thr) else np.nan
        if ref is None or np.isnan(t):
            return True, 0.0, float("inf")
        d1 = np.linalg.norm(ref - feat, axis=1).min()
        d2 = np.linalg.norm(ref - mirror_feat(feat), axis=1).min()     # tay trái/phải: chấp nhận nếu bản lật gương khớp
        dist = float(min(d1, d2))
        limit = float(t) * self.margin
        return dist <= limit, dist, limit