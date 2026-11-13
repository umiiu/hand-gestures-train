import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import signal
import cv2
import gradio as gr
import mediapipe as mp
from common import GestureModel, box_of

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)
model = GestureModel()

MAX_WIDTH = 480


def predict(frame):
    if frame is None:
        return None
    h, w, _ = frame.shape
    if w > MAX_WIDTH:
        frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
        h, w, _ = frame.shape

    result = hands.process(frame)
    found = result.multi_hand_landmarks or []
    lms = [hd.landmark for hd in found]

    canvas = frame.copy()
    cv2.putText(canvas, f"hands: {len(found)}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    dot = mp_draw.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=2)
    for hd in found:                                              # chỉ vẽ 21 điểm, không nối
        mp_draw.draw_landmarks(canvas, hd, None, landmark_drawing_spec=dot)

    for label, score, group in model.recognize(lms, w, h):
        x1, y1, x2, y2 = box_of(group, w, h)
        color = (255, 0, 255) if len(group) == 2 else (0, 255, 0)     # tím: gesture hai tay
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"{label} {score:.2f}", (x1, max(y1 - 10, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return canvas


with gr.Blocks() as demo:
    gr.Markdown("# Hand Gesture Demo (1 tay + 2 tay)")
    with gr.Row():
        cam_in = gr.Image(sources=["webcam"], streaming=True, label="Webcam")
        cam_out = gr.Image(label="Kết quả")
    cam_in.stream(predict, cam_in, cam_out,
                  stream_every=0.1, concurrency_limit=1, time_limit=None)

def force_exit(*args):
    os._exit(0)
signal.signal(signal.SIGINT, force_exit)
signal.signal(signal.SIGTERM, force_exit)

demo.launch(server_name="127.0.0.1", server_port=7862)