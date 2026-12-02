import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import signal
import time
from pathlib import Path

import cv2
import gradio as gr
import mediapipe as mp

from common import GestureModel, box_of
from speller import Speller


# =====================================================
# 1. MEDIAPIPE CONFIGURATION
# =====================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# =====================================================
# 2. GESTURE MODEL CONFIGURATION
# =====================================================

model = GestureModel(
    min_score=0.50,
    ood_margin=2.0
)

spell = Speller(hold=0.5)

MIN_LETTER_SCORE = 0.55

MAX_WIDTH = 480

# Ảnh bảng chữ cái ASL để người dùng nhìn theo (đặt ở video/ASL/asl_handsigns.png|jpg|jpeg|webp)
HANDSIGNS = next(
    (p for p in sorted(Path("video/ASL").glob("asl_handsigns.*"))
     if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}),
    None
)

if HANDSIGNS is None:
    print("Không thấy video/ASL/asl_handsigns.(png|jpg|jpeg|webp): chế độ ASL sẽ không hiện ảnh hướng dẫn.")

dot = mp_draw.DrawingSpec(
    color=(255, 0, 0),
    thickness=-1,
    circle_radius=2
)


# =====================================================
# 3. MATCH LEVEL DISPLAY
# =====================================================

def match_level(dist, limit):
    """
    Đổi khoảng cách thành mức khớp dễ hiểu: (chữ, % khớp, màu RGB).
    KHÔNG phải xác suất của model.
    cv2.putText không vẽ được tiếng Việt có dấu nên chữ để không dấu.
    """

    if limit <= 0 or limit == float("inf"):
        return None

    r = dist / limit
    percent = round(max(0.0, min(1.0, 1 - r)) * 100)

    if r < 0.5:
        return "Khop tot", percent, (0, 200, 0)

    if r < 0.8:
        return "Tam duoc", percent, (255, 200, 0)

    return "Sap bi loai", percent, (255, 120, 0)


# =====================================================
# 4. MAIN PREDICTION FUNCTION
# =====================================================

def predict(frame, mode):

    if frame is None:
        return None, spell.text

    t = time.monotonic()

    group = "asl" if mode == "ASL" else "common"

    # Resize image
    h, w, _ = frame.shape

    if w > MAX_WIDTH:
        frame = cv2.resize(
            frame,
            (MAX_WIDTH, int(h * MAX_WIDTH / w))
        )

        h, w, _ = frame.shape

    # -------------------------------------------------
    # Detect hands using MediaPipe
    # -------------------------------------------------

    result = hands.process(frame)

    found = result.multi_hand_landmarks or []

    lms = [hd.landmark for hd in found]

    # -------------------------------------------------
    # Recognize gestures
    # -------------------------------------------------

    results = model.recognize(
        lms,
        w,
        h,
        group
    )

    # -------------------------------------------------
    # ASL SPELLING
    # -------------------------------------------------

    if group == "asl":

        singles = [
            r for r in results
            if len(r[2]) == 1
            and r[1] >= MIN_LETTER_SCORE
        ]

        label = (
            max(singles, key=lambda r: r[1])[0]
            if singles
            else None
        )

        spell.update(label, t)

    # -------------------------------------------------
    # DRAW RESULT
    # -------------------------------------------------

    canvas = frame.copy()

    cv2.putText(
        canvas,
        f"Hands: {len(found)}  Mode: {mode}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    # Draw hand landmarks
    for hd in found:

        mp_draw.draw_landmarks(
            canvas,
            hd,
            None,
            landmark_drawing_spec=dot
        )

    # Draw recognized gestures
    for (label, score, grp), (dist, limit) in zip(
        results,
        model.dists
    ):

        x1, y1, x2, y2 = box_of(grp, w, h)

        color = (
            (255, 0, 255)
            if len(grp) == 2
            else (0, 255, 0)
        )

        # Bounding box
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Tên gesture (không hiện điểm model)
        cv2.putText(
            canvas,
            label,
            (x1, max(y1 - 10, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        # Mức khớp với mẫu đã học
        lvl = match_level(dist, limit)

        if lvl is not None:

            text, percent, lvl_color = lvl

            cv2.putText(
                canvas,
                f"{text} {percent}%",
                (x1, min(y2 + 20, h - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                lvl_color,
                2
            )

    # -------------------------------------------------
    # DRAW REJECTED HANDS
    # -------------------------------------------------

    for lm, why in model.rejected:

        x1, y1, x2, y2 = box_of([lm], w, h)

        reject_color = (160, 160, 160)

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            reject_color,
            1
        )

        # Convert technical rejection reason into
        # understandable messages
        if why.startswith("score"):

            reason = "Low model confidence"

        elif why.startswith("d="):

            reason = "Gesture does not match learned samples"

        else:

            reason = "Gesture not recognized"

        cv2.putText(
            canvas,
            "Status: Rejected",
            (x1, max(y1 - 20, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            reject_color,
            1
        )

        cv2.putText(
            canvas,
            reason,
            (x1, min(y2 + 18, h - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            reject_color,
            1
        )

    return canvas, spell.text


# =====================================================
# 5. SPELLING CONTROLS
# =====================================================

def do_space():

    spell.space()

    return spell.text


def do_back():

    spell.back()

    return spell.text


def do_clear():

    spell.clear()

    return spell.text


# =====================================================
# 6. GRADIO INTERFACE
# =====================================================

with gr.Blocks() as demo:

    gr.Markdown("# Hand Gesture Demo")

    mode = gr.Radio(
        ["Common", "ASL"],
        value="Common",
        label="Chế độ"
    )

    if HANDSIGNS is not None:

        # Chỉ hiện khi chọn chế độ ASL
        ref_img = gr.Image(
            value=str(HANDSIGNS),
            label="Bảng chữ cái ASL (để nhìn theo khi dùng)",
            visible=False,
            interactive=False,
            height=320
        )

        mode.change(
            lambda m: gr.update(visible=(m == "ASL")),
            mode,
            ref_img
        )

    with gr.Row():

        cam_in = gr.Image(
            sources=["webcam"],
            streaming=True,
            label="Webcam"
        )

        cam_out = gr.Image(
            label="Kết quả"
        )

    text_box = gr.Textbox(
        label="Văn bản (chế độ ASL)",
        interactive=False,
        lines=2
    )

    with gr.Row():

        btn_space = gr.Button("Dấu cách")

        btn_back = gr.Button("Xoá chữ cuối")

        btn_clear = gr.Button("Xoá hết")

    btn_space.click(
        do_space,
        None,
        text_box
    )

    btn_back.click(
        do_back,
        None,
        text_box
    )

    btn_clear.click(
        do_clear,
        None,
        text_box
    )

    cam_in.stream(
        predict,
        [cam_in, mode],
        [cam_out, text_box],
        stream_every=0.1,
        concurrency_limit=1,
        time_limit=None
    )


# =====================================================
# 7. EXIT HANDLER
# =====================================================

def force_exit(*args):

    os._exit(0)


signal.signal(signal.SIGINT, force_exit)

signal.signal(signal.SIGTERM, force_exit)


# =====================================================
# 8. LAUNCH APPLICATION
# =====================================================

demo.launch(
    server_name="127.0.0.1",
    server_port=7863
)