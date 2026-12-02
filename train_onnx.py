import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

from augment import augment

torch.manual_seed(42)
np.random.seed(42)
aug_rng = np.random.default_rng(42)

BLOCK = 150          # khi class có quá ít video: 150 khung gốc ~ 30 ảnh đã lưu (STEP=5) là một đoạn
EPOCHS = 100
AUG_FILE = Path("landmarks_aug.npz")     # do augment_images.py tạo (tuỳ chọn)

d = np.load("landmarks.npz")
X, y, paths, classes = d["X"], d["y"], d["paths"], list(d["classes"])
n_classes, n_feat = len(classes), X.shape[1]

if AUG_FILE.exists():
    a = np.load(AUG_FILE)
    if [str(c) for c in a["classes"]] == [str(c) for c in classes] and a["X"].shape[1] == n_feat:
        X = np.concatenate([X, a["X"]])
        y = np.concatenate([y, a["y"].astype(y.dtype)])
        paths = np.concatenate([paths, a["paths"]])
        print(f"Đã nạp {len(a['y'])} mẫu augmentation từ ảnh ({AUG_FILE})")
    else:
        print(f"CẢNH BÁO: {AUG_FILE} không khớp danh sách class hiện tại, bỏ qua. "
              f"Chạy lại: python augment_images.py --force")


def group_key(p):
    """Các khung cùng một video (và các bản _dup, _aug của chúng) thuộc cùng một nhóm."""
    p = Path(p)
    return p.parent.name + "/" + re.sub(r"(_f\d+)?(_dup\d+|_aug\d+)?$", "", p.stem)


def frame_no(p):
    m = re.search(r"_f(\d+)(_dup\d+|_aug\d+)?$", Path(p).stem)
    return int(m.group(1)) if m else 0


groups = [group_key(p) for p in paths]                      # list (np.array sẽ cắt chuỗi dài)
# bản sao (_dup) và bản augmentation (_aug) chỉ được nằm trong tập train, không bao giờ vào val/test
is_dup = np.array([("_dup" in Path(p).stem) or ("_aug" in Path(p).stem) for p in paths])

# ---- Chia train/val/test theo nhóm, riêng từng class ----
split = np.empty(len(X), dtype="<U2")
coarse = []                                                  # class phải chia theo đoạn trong video
for c in range(n_classes):
    idx_c = np.where(y == c)[0]
    gs = sorted(set(groups[i] for i in idx_c))
    if len(gs) < 3:                                          # quá ít video: chia theo đoạn liên tiếp
        for i in idx_c:
            groups[i] = f"{groups[i]}#{frame_no(paths[i]) // BLOCK}"
        gs = sorted(set(groups[i] for i in idx_c))
        coarse.append(classes[c])
    gs = [gs[i] for i in np.random.permutation(len(gs))]
    n = len(gs)
    if n >= 3:
        n_va = max(1, round(0.1 * n))
        n_te = max(1, round(0.1 * n))
    else:
        n_va = n_te = 0
        print(f"CẢNH BÁO: class '{classes[c]}' chỉ có {n} nhóm, không có val/test cho class này")
    assign = {g: ("va" if i < n_va else "te" if i < n_va + n_te else "tr")
              for i, g in enumerate(gs)}
    for i in idx_c:
        split[i] = assign[groups[i]]

if coarse:
    print("\nCác class ít video, đã chia theo đoạn trong video (điểm test sẽ CAO HƠN thực tế):")
    print("  " + ", ".join(coarse) + "\n")

tr = np.where(split == "tr")[0]
va = np.where((split == "va") & ~is_dup)[0]                  # val và test chỉ chứa ảnh gốc
te = np.where((split == "te") & ~is_dup)[0]
print(f"train {len(tr)} | val {len(va)} | test {len(te)}")
has_val = len(va) > 0
has_test = len(te) > 0
if not has_val:
    print("Không có val: sẽ lấy model ở epoch cuối.")


def tensor(ids):
    return torch.tensor(X[ids]), torch.tensor(y[ids], dtype=torch.long)


Xtr, ytr = tensor(tr)
Xva, yva = tensor(va)
Xte, yte = tensor(te)

model = nn.Sequential(
    nn.Linear(n_feat, 128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, n_classes),
)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def accuracy(Xs, ys):
    if len(ys) == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()


best_acc = -1.0
best_state = None
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(perm), 64):
        b = perm[i:i + 64]
        xb = torch.from_numpy(augment(Xtr[b].numpy(), aug_rng))   # augmentation landmark: lật gương, xoay, co giãn, nhiễu
        opt.zero_grad()
        loss_fn(model(xb), ytr[b]).backward()
        opt.step()
    if has_val:
        va_acc = accuracy(Xva, yva)
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        va_acc = float("nan")
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  val acc {va_acc:.3f}")

if best_state is not None:
    model.load_state_dict(best_state)                        # có val: lấy epoch tốt nhất
    print(f"\nĐã lấy model có val acc cao nhất: {best_acc:.3f}")
else:
    print("\nĐã giữ model ở epoch cuối.")                      # không có val: giữ nguyên

# ---- Đánh giá và phân tích lỗi (chỉ khi có test) ----
if has_test:
    print(f"Test accuracy: {accuracy(Xte, yte):.3f}")
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(Xte), 1)
    pred = probs.argmax(1).numpy()
    true = yte.numpy()

    print("\n===== ĐỘ CHÍNH XÁC TỪNG CLASS (tệ nhất ở trên) =====")
    rows = []
    for c in range(n_classes):
        m = true == c
        if m.any():
            rows.append((classes[c], (pred[m] == c).mean(), int(m.sum())))
    for name, acc, n in sorted(rows, key=lambda r: r[1]):
        print(f"{name:20s} {acc:6.1%}  ({n} ảnh test)")

    pairs = Counter((classes[t], classes[p]) for t, p in zip(true, pred) if t != p)
    print("\n===== CÁC CẶP BỊ NHẦM NHIỀU NHẤT (thật -> đoán) =====")
    for (t, p), n in pairs.most_common(15):
        print(f"{t:18s} -> {p:18s}: {n}")

    with open("wrong_images.csv", "w", encoding="utf-8") as f:
        f.write("file,true,predicted,score\n")
        for i in np.argsort(-probs.max(1).values.numpy()):
            if true[i] != pred[i]:
                f.write(f"{paths[te[i]]},{classes[true[i]]},{classes[pred[i]]},{probs[i].max():.3f}\n")
    print("Đã lưu wrong_images.csv")
else:
    print("Không có test độc lập, bỏ qua phần đo độ chính xác và phân tích lỗi.")
    print("-> Hãy thử trực tiếp bằng app.py, hoặc quay thêm video khác người/nền.")

# ---- Xuất ONNX (1 file) ----
model.eval()
export_model = nn.Sequential(model, nn.Softmax(dim=1)).eval()
OUT = Path("gesture_classifier.onnx")
torch.onnx.export(export_model, torch.zeros(1, n_feat), str(OUT),
                  input_names=["landmarks"], output_names=["probs"],
                  dynamic_axes={"landmarks": {0: "batch"}, "probs": {0: "batch"}})
m = onnx.load(str(OUT))
onnx.save_model(m, str(OUT), save_as_external_data=False)
data_file = Path(str(OUT) + ".data")
if data_file.exists():
    data_file.unlink()
Path("labels.txt").write_text("\n".join(classes), encoding="utf-8")
print(f"Đã xuất gesture_classifier.onnx (đầu vào {n_feat} số) và labels.txt")

# ---- Tạo reject.npz: mẫu tham chiếu + ngưỡng khoảng cách để chặn gesture lạ (chỉ dùng ảnh gốc) ----
from reject import build_reference

ref = build_reference(X, y, groups, is_dup)
np.savez("reject.npz", **ref)
print("\nĐã lưu reject.npz. Ngưỡng khoảng cách từng class (nan = class chỉ có 1 video, không chặn):")
for c, t in enumerate(ref["thr"]):
    print(f"  {classes[c]:20s} {t:.3f}")