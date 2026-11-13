import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp

VIDEO_DIR = Path("video")        # thư mục chứa video
OUT_DIR = Path("frames")         # ảnh cắt ra: frames/<gesture>/
EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

STEP = 2               # lấy 1 khung mỗi 2 khung (30 fps -> 15 ảnh/giây). Đặt 1 để lấy hết
ONLY_WITH_HAND = True   # True: chỉ lưu khung có tìm thấy bàn tay
JPG_QUALITY = 95


def class_of(video_path: Path) -> str:
    """Tên gesture lấy từ tên video, phần trước '__'.
    like.mp4 -> like | like__2.mp4 -> like  (nhiều video cùng một gesture)."""
    return video_path.stem.split("__")[0]


def already_done(video_path: Path) -> bool:
    """Video đã extract nếu trong frames/<gesture>/ có ảnh mang tên video đó."""
    out = OUT_DIR / class_of(video_path)
    return out.exists() and any(out.glob(f"{video_path.stem}_f*.jpg"))


def extract(video_path: Path, hands):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Không mở được: {video_path}")
        return

    out = OUT_DIR / class_of(video_path)
    out.mkdir(parents=True, exist_ok=True)

    total, saved, idx = 0, 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        total += 1

        has_hand = False
        if ONLY_WITH_HAND:
            result = hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            has_hand = bool(result.multi_hand_landmarks)

        if idx % STEP == 0 and (has_hand or not ONLY_WITH_HAND):
            name = f"{video_path.stem}_f{idx:06d}.jpg"
            cv2.imwrite(str(out / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
            saved += 1
        idx += 1

    cap.release()
    print(f"{video_path.name}: {total} khung -> lưu {saved} ảnh vào {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="chỉ xử lý các video có tên này (ví dụ: heart__2.mp4)")
    ap.add_argument("--force", action="store_true",
                    help="extract lại cả video đã xử lý (frame đã xoá tay sẽ được sinh lại)")
    args = ap.parse_args()

    videos = sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in EXTS)
    if args.names:
        videos = [v for v in videos if v.name in args.names]
    if not videos:
        sys.exit(f"Không tìm thấy video phù hợp trong {VIDEO_DIR}/")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    todo = [v for v in videos if args.force or not already_done(v)]
    for v in videos:
        if v not in todo:
            print(f"{v.name}: đã extract, bỏ qua")
    for v in todo:
        extract(v, hands)
    hands.close()
    if not todo:
        print("Không có video mới.")