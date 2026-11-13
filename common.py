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
    """Đầu vào cho một tay: 63 + 63 (zeros) + 4 (zeros) + 2 cờ = 132 số."""
    return np.concatenate([normalize(lm), np.zeros(63), np.zeros(4), [1.0, 0.0]]).astype(np.float32)


def feature_two(hands, w, h):
    """Đầu vào cho hai tay: 63 + 63 + 4 + 2 cờ = 132 số."""
    L, R = sorted(hands, key=lambda lm: lm[0].x)           # tay bên trái ảnh đứng trước
    size = max((hand_size_px(L, w, h) + hand_size_px(R, w, h)) / 2, 1e-6)

    def px(lm, i):
        return np.array([lm[i].x * w, lm[i].y * h])

    rel = (px(R, 0) - px(L, 0)) / size                     # hai cổ tay lệch nhau
    thumb_d = np.linalg.norm(px(L, 4) - px(R, 4)) / size   # hai đầu ngón cái
    index_d = np.linalg.norm(px(L, 8) - px(R, 8)) / size   # hai đầu ngón trỏ
    extra = np.array([rel[0], rel[1], thumb_d, index_d])
    return np.concatenate([normalize(L), normalize(R), extra, [1.0, 1.0]]).astype(np.float32)


def box_of(lms, w, h):
    """Khung bao quanh một hoặc nhiều tay (pixel)."""
    xs = [int(p.x * w) for lm in lms for p in lm]
    ys = [int(p.y * h) for lm in lms for p in lm]
    return min(xs), min(ys), max(xs), max(ys)


class GestureModel:
    """Nạp model ONNX và tự biết class nào là một tay, class nào là hai tay (đọc hand_modes.txt)."""

    def __init__(self, onnx="gesture_classifier.onnx", labels="labels.txt",
                 modes="hand_modes.txt", two_min_score=0.8, two_on=3):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
        self.labels = open(labels, encoding="utf-8").read().splitlines()
        self.modes = [int(x) for x in open(modes, encoding="utf-8").read().split()]
        assert len(self.labels) == len(self.modes), \
            "labels.txt và hand_modes.txt lệch nhau: chạy lại extract_landmarks.py và train_onnx.py"
        self.one_idx = [i for i, m in enumerate(self.modes) if m == 1]
        self.two_idx = [i for i, m in enumerate(self.modes) if m == 2]
        self.two_min_score = two_min_score    # gesture hai tay cần model đủ chắc
        self.two_on = two_on                  # cần ngần này khung liên tiếp mới báo, đỡ nhấp nháy
        self.streak = 0

    def reset(self):
        self.streak = 0

    @staticmethod
    def hidden(name):                         # class tên bắt đầu bằng "none" là lớp đối chứng
        return name.lower().startswith("none")

    def _run(self, feat):
        return self.sess.run(["probs"], {"landmarks": feat[None, :]})[0][0]

    @staticmethod
    def _top(probs, allowed):
        s = float(sum(probs[i] for i in allowed)) or 1.0
        k = max(allowed, key=lambda i: probs[i])
        return k, float(probs[k]) / s

    def recognize(self, lms, w, h):
        """lms: danh sách các tay (mỗi tay là 21 điểm), 0 đến 2 tay.
        Trả về list (nhãn, điểm, [các tay thuộc nhãn đó])."""
        two = None
        if len(lms) == 2 and self.two_idx:
            k, s = self._top(self._run(feature_two(lms, w, h)), self.two_idx)
            if not self.hidden(self.labels[k]) and s >= self.two_min_score:
                two = (self.labels[k], s)
        self.streak = self.streak + 1 if two else 0
        if two and self.streak >= self.two_on:
            return [(two[0], two[1], list(lms))]

        out = []                              # một tay: luôn đoán riêng từng tay
        if self.one_idx:
            for lm in lms:
                k, s = self._top(self._run(feature_one(lm)), self.one_idx)
                if not self.hidden(self.labels[k]):
                    out.append((self.labels[k], s, [lm]))
        return out