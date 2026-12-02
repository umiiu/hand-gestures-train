from pathlib import Path

import numpy as np


def normalize(landmarks):
    """21 điểm của MỘT tay -> 63 số, không phụ thuộc vị trí và kích thước tay."""
    pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
    pts -= pts[0]                          # cổ tay (điểm 0) làm gốc toạ độ
    scale = np.abs(pts[:, :2]).max()
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    return pts.flatten()


def hand_size_px(lm, w, h):
    """Kích thước bàn tay bằng pixel (cổ tay đến gốc ngón giữa)."""
    return float(np.hypot((lm[0].x - lm[9].x) * w, (lm[0].y - lm[9].y) * h))


def feature_one(lm):
    return np.concatenate([normalize(lm), np.zeros(63), np.zeros(4), [1.0, 0.0]]).astype(np.float32)


def feature_two(hands, w, h):
    L, R = sorted(hands, key=lambda lm: lm[0].x)
    size = max((hand_size_px(L, w, h) + hand_size_px(R, w, h)) / 2, 1e-6)

    def px(lm, i):
        return np.array([lm[i].x * w, lm[i].y * h])

    rel = (px(R, 0) - px(L, 0)) / size
    thumb_d = np.linalg.norm(px(L, 4) - px(R, 4)) / size
    index_d = np.linalg.norm(px(L, 8) - px(R, 8)) / size
    extra = np.array([rel[0], rel[1], thumb_d, index_d])
    return np.concatenate([normalize(L), normalize(R), extra, [1.0, 1.0]]).astype(np.float32)


def box_of(lms, w, h):
    xs = [int(p.x * w) for lm in lms for p in lm]
    ys = [int(p.y * h) for lm in lms for p in lm]
    return min(xs), min(ys), max(xs), max(ys)


class GestureModel:
    """Nạp model ONNX. Class có tên bắt đầu bằng 'asl_' thuộc nhóm ASL, còn lại thuộc nhóm common.
    Có thêm 2 lớp chặn gesture lạ: điểm tối thiểu (min_score) và khoảng cách đến mẫu đã học (reject.npz)."""

    def __init__(self, onnx="gesture_classifier.onnx", labels="labels.txt",
                 modes="hand_modes.txt", two_min_score=0.8, two_on=3, prefix="asl_",
                 min_score=0.6, ood_margin=1.3, reject="reject.npz"):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
        self.labels = open(labels, encoding="utf-8").read().splitlines()
        self.modes = [int(x) for x in open(modes, encoding="utf-8").read().split()]
        assert len(self.labels) == len(self.modes), \
            "labels.txt và hand_modes.txt lệch nhau: chạy lại extract_landmarks.py và train_onnx.py"
        self.prefix = prefix
        self.two_min_score = two_min_score
        self.two_on = two_on
        self.min_score = min_score
        self.streak = 0
        self.rejected = []            # các tay bị từ chối ở lần gọi gần nhất: (21 điểm, lý do)
        self.dists = []

        self.rej = None
        if Path(reject).exists():
            from reject import Rejector
            self.rej = Rejector(reject, margin=ood_margin)
        else:
            print("Chưa có reject.npz: chạy train_onnx.py bản mới để bật chặn gesture lạ.")

        asl = {i for i, n in enumerate(self.labels) if n.lower().startswith(prefix)}
        none = [i for i, n in enumerate(self.labels) if self.hidden(n)]       # lớp đối chứng dùng cho cả hai nhóm
        common = [i for i in range(len(self.labels)) if i not in asl]
        self.groups = {}
        for name, idx in (("common", common), ("asl", sorted(asl | set(none)))):
            self.groups[name] = {
                "one": [i for i in idx if self.modes[i] == 1],
                "two": [i for i in idx if self.modes[i] == 2],
            }

    def reset(self):
        self.streak = 0

    @staticmethod
    def hidden(name):                         # class tên bắt đầu bằng "none" là lớp đối chứng
        return name.lower().startswith("none")

    def show(self, label):                    # bỏ tiền tố asl_ khi hiển thị
        return label[len(self.prefix):] if label.lower().startswith(self.prefix) else label

    def _run(self, feat):
        return self.sess.run(["probs"], {"landmarks": feat[None, :]})[0][0]

    @staticmethod
    def _top(probs, allowed):
        s = float(sum(probs[i] for i in allowed)) or 1.0
        k = max(allowed, key=lambda i: probs[i])
        return k, float(probs[k]) / s

    def _known(self, k, feat):
        """Đặc trưng có đủ gần mẫu đã học của class k không. Trả về (ok, khoảng cách, giới hạn)."""
        if self.rej is None:
            return True, 0.0, float("inf")
        return self.rej.check(k, feat)

    def recognize(self, lms, w, h, group="common"):
        """group: 'common' hoặc 'asl'. Trả về list (nhãn, điểm, [các tay thuộc nhãn đó]).
        Tay bị từ chối (gesture lạ) được ghi vào self.rejected."""
        self.rejected = []
        self.dists = []               # (khoảng cách, giới hạn) song song với từng kết quả trả về
        g = self.groups[group]
        two = None
        if len(lms) == 2 and g["two"]:
            feat2 = feature_two(lms, w, h)
            probs = self._run(feat2)
            k = max(g["two"], key=lambda i: probs[i])
            if not self.hidden(self.labels[k]) and probs[k] >= self.two_min_score:
                ok2, d2, l2 = self._known(k, feat2)
                if ok2:
                    two = (k, float(probs[k]))
                    two_dl = (d2, l2)
        self.streak = self.streak + 1 if two else 0
        if two and self.streak >= self.two_on:
            self.dists = [two_dl]
            return [(self.show(self.labels[two[0]]), two[1], list(lms))]

        out = []                              # một tay: đoán riêng từng tay, chỉ trong nhóm đang bật
        if g["one"]:
            for lm in lms:
                feat = feature_one(lm)
                k, s = self._top(self._run(feat), g["one"])
                if self.hidden(self.labels[k]):
                    continue
                if s < self.min_score:
                    self.rejected.append((lm, f"score {s:.2f}"))
                    continue
                ok, dist, limit = self._known(k, feat)
                if not ok:
                    self.rejected.append((lm, f"d={dist:.2f}>{limit:.2f}"))
                    continue
                out.append((self.show(self.labels[k]), s, [lm]))
                self.dists.append((dist, limit))
        return out