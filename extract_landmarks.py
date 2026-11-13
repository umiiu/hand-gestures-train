import re
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from common import feature_one, feature_two, hand_size_px

DATA = Path("dataset")
RAW = Path("landmarks_cache.npz")      # kết quả thô từng ảnh (lần sau chỉ xử lý ảnh mới)
OUT = Path("landmarks.npz")            # dữ liệu cho train_onnx.py
TWO_HAND_RATIO = 0.7                   # >= 70% ảnh thấy 2 tay thì class là hai tay
OVERRIDE = {}                          # ép số tay nếu đoán sai, ví dụ {"heart": 2, "ok": 1}
FEAT = 132
ZERO = np.zeros(FEAT, dtype=np.float32)


def pad63(x):
    """Dòng cũ 63 số (một tay) -> định dạng 132 số."""
    return np.concatenate([x, np.zeros(63), np.zeros(4), [1.0, 0.0]]).astype(np.float32)


# ---- Nạp kết quả đã tính từ trước ----
raw = {}                               # đường dẫn ảnh -> (số tay thấy, đặc trưng 1 tay, đặc trưng 2 tay)
if RAW.exists():
    r = np.load(RAW, allow_pickle=True)
    for p, nh, a, b in zip(r["paths"], r["nh"], r["f1"], r["f2"]):
        raw[str(p)] = (int(nh), a, b)
elif OUT.exists():                     # nâng cấp từ landmarks.npz cũ (một tay, 63 số)
    old = np.load(OUT, allow_pickle=True)
    if old["X"].shape[1] == 63:
        for p, x in zip(old["paths"], old["X"]):
            raw[str(p)] = (1, pad63(x), ZERO)
        if "skipped" in old.files:
            for p in old["skipped"]:
                raw[str(p)] = (0, ZERO, ZERO)
print(f"Đã có sẵn kết quả của {len(raw)} ảnh")

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                 min_detection_confidence=0.5)


def compute(img: Path):
    key = str(img)
    if key in raw:
        return raw[key]
    # bản nhân bản _dup có nội dung y hệt ảnh gốc: dùng lại kết quả của ảnh gốc
    base = img.with_name(re.sub(r"_dup\d+$", "", img.stem) + img.suffix)
    if base != img and base.exists():
        raw[key] = compute(base)
        return raw[key]
    bgr = cv2.imread(key)
    lms, w, h = [], 0, 0
    if bgr is not None:
        h, w = bgr.shape[:2]
        res = hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        lms = [hd.landmark for hd in (res.multi_hand_landmarks or [])]
    nh = len(lms)
    f1 = feature_one(max(lms, key=lambda l: hand_size_px(l, w, h))) if nh >= 1 else ZERO
    f2 = feature_two(lms, w, h) if nh == 2 else ZERO
    raw[key] = (nh, f1, f2)
    return raw[key]


classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
per_class, seen = {}, []
for cls in classes:
    items = []
    for img in sorted((DATA / cls).iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        items.append((str(img), compute(img)))
        seen.append(str(img))
    per_class[cls] = items

# ---- Quyết định mỗi class là một tay hay hai tay ----
modes = []
print(f"\n{'class':22s} {'ảnh có tay':>10s} {'% thấy 2 tay':>13s} {'chế độ':>8s}")
for cls in classes:
    with_hand = [v for _, v in per_class[cls] if v[0] >= 1]
    ratio = (sum(v[0] == 2 for v in with_hand) / len(with_hand)) if with_hand else 0.0
    mode = OVERRIDE.get(cls) or (2 if ratio >= TWO_HAND_RATIO else 1)
    modes.append(mode)
    tag = " (ghi đè)" if cls in OVERRIDE else ""
    print(f"{cls:22s} {len(with_hand):10d} {ratio:12.0%} {mode:>6d}{tag}")

# ---- Ghép dữ liệu cho train ----
X, y, paths = [], [], []
print(f"\n{'class':22s} {'giữ':>6s} {'bỏ':>6s}")
for idx, cls in enumerate(classes):
    kept = dropped = 0
    for key, (nh, f1, f2) in per_class[cls]:
        if modes[idx] == 2 and nh == 2:
            X.append(f2); y.append(idx); paths.append(key); kept += 1
        elif modes[idx] == 1 and nh >= 1:
            X.append(f1); y.append(idx); paths.append(key); kept += 1
        else:
            dropped += 1
    print(f"{cls:22s} {kept:6d} {dropped:6d}")

np.savez(OUT, X=np.array(X), y=np.array(y), paths=np.array(paths),
         classes=np.array(classes), modes=np.array(modes))
Path("hand_modes.txt").write_text("\n".join(map(str, modes)), encoding="utf-8")

keep = sorted(set(seen))               # cache thô chỉ giữ ảnh còn tồn tại trong dataset/
np.savez(RAW, paths=np.array(keep), nh=np.array([raw[k][0] for k in keep]),
         f1=np.array([raw[k][1] for k in keep]), f2=np.array([raw[k][2] for k in keep]))
print(f"\nĐã lưu landmarks.npz ({len(X)} mẫu), hand_modes.txt, landmarks_cache.npz")