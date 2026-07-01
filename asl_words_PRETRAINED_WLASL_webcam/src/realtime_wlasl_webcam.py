import argparse
from collections import deque
from pathlib import Path
import json
import time

import cv2
import numpy as np
import mediapipe as mp
import torch

from tgcn_model import GCN_muti_att


VARIANTS = {
    "asl100":  {"classes": 100,  "hidden": 64,  "stages": 20},
    "asl300":  {"classes": 300,  "hidden": 256, "stages": 24},
    "asl1000": {"classes": 1000, "hidden": 256, "stages": 24},
    "asl2000": {"classes": 2000, "hidden": 256, "stages": 24},
}

NUM_NODES = 55
NUM_FRAMES = 50


def put_text(frame, text, org, scale=0.7, color=(255, 255, 255), thickness=2):
    x, y = org
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def load_labels(path, n):
    if Path(path).exists():
        labels = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(labels) >= n:
            return labels[:n]
    return [f"CLASS_{i}" for i in range(n)]


def normalized_xy(points):
    arr = np.array(points, dtype=np.float32)
    valid = np.any(arr != 0, axis=1)
    if valid.sum() < 2:
        return arr

    center = arr[valid].mean(axis=0)
    arr[valid] = arr[valid] - center
    scale = np.max(np.abs(arr[valid]))
    if scale < 1e-6:
        scale = 1.0
    arr[valid] = arr[valid] / scale
    return arr


def extract_55_points(results):
    """
    Creates 55 (x,y) points from MediaPipe Holistic:
    - 13 upper-body pose points
    - 21 left-hand points
    - 21 right-hand points

    This is an approximation for webcam inference with the WLASL TGCN checkpoint.
    """
    pts = []

    pose_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        for i in pose_indices:
            pts.append([lm[i].x, lm[i].y])
    else:
        pts.extend([[0.0, 0.0]] * len(pose_indices))

    if results.left_hand_landmarks:
        for lm in results.left_hand_landmarks.landmark:
            pts.append([lm.x, lm.y])
    else:
        pts.extend([[0.0, 0.0]] * 21)

    if results.right_hand_landmarks:
        for lm in results.right_hand_landmarks.landmark:
            pts.append([lm.x, lm.y])
    else:
        pts.extend([[0.0, 0.0]] * 21)

    pts = pts[:NUM_NODES]
    if len(pts) < NUM_NODES:
        pts.extend([[0.0, 0.0]] * (NUM_NODES - len(pts)))

    return normalized_xy(pts)


def sequence_to_tensor(buffer):
    # buffer: list of (55,2), length 50
    arr = np.stack(list(buffer), axis=0)       # (T, 55, 2)
    arr = np.transpose(arr, (1, 0, 2))         # (55, T, 2)
    arr = arr.reshape(NUM_NODES, NUM_FRAMES * 2)
    return torch.from_numpy(arr).float().unsqueeze(0)


def load_model(variant):
    info = VARIANTS[variant]
    model_dir = Path("models") / "wlasl" / variant
    ckpt_path = model_dir / "checkpoints" / variant / "pytorch_model.bin"

    if not ckpt_path.exists():
        # Some huggingface_hub versions save directly preserving only filename under local_dir.
        candidates = list(model_dir.rglob("pytorch_model.bin"))
        if candidates:
            ckpt_path = candidates[0]

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found for {variant}.\n"
            f"Run: .\\download_wlasl_model.bat\n"
            f"Expected around: {model_dir}"
        )

    model = GCN_muti_att(
        input_feature=NUM_FRAMES * 2,
        hidden_feature=info["hidden"],
        num_class=info["classes"],
        p_dropout=0.3,
        num_stage=info["stages"],
        num_nodes=NUM_NODES,
    )

    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    # Clean common prefixes if present.
    clean = {}
    for k, v in state_dict.items():
        nk = k.replace("module.", "")
        nk = nk.replace("gcbs.", "blocks.")
        clean[nk] = v

    missing, unexpected = model.load_state_dict(clean, strict=False)
    if missing:
        print("Warning: missing keys:", len(missing))
    if unexpected:
        print("Warning: unexpected keys:", len(unexpected))

    model.eval()
    labels = load_labels(model_dir / "labels.txt", info["classes"])
    return model, labels


def main():
    parser = argparse.ArgumentParser(description="Pretrained ASL word webcam recognition using WLASL TGCN.")
    parser.add_argument("--variant", default="asl100", choices=sorted(VARIANTS.keys()))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=1.3)
    args = parser.parse_args()

    print("\nLoading model...")
    model, labels = load_model(args.variant)
    print("Loaded:", args.variant)
    print("Classes:", len(labels))
    print("Example words:", ", ".join(labels[:15]))

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    buffer = deque(maxlen=NUM_FRAMES)
    sentence = []
    paused = False
    last_add = 0.0
    top_items = []
    current_word = "..."
    current_conf = 0.0

    print("\nControls:")
    print("  q = quit")
    print("  a / Enter = add top word to sentence")
    print("  b = backspace")
    print("  c = clear")
    print("  p = pause/resume\n")

    with mp_holistic.Holistic(
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            if not paused:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)

                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                if results.left_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                if results.right_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

                pts = extract_55_points(results)
                buffer.append(pts)

                if len(buffer) == NUM_FRAMES:
                    x = sequence_to_tensor(buffer)
                    with torch.no_grad():
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[0]
                        k = min(args.topk, probs.numel())
                        vals, idxs = torch.topk(probs, k)
                        top_items = [(labels[int(i)], float(v)) for v, i in zip(vals, idxs)]
                        current_word, current_conf = top_items[0]
            else:
                top_items = top_items

            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 170), (30, 30, 30), -1)

            status = "PAUSED" if paused else "LIVE"
            put_text(frame, f"Pretrained ASL Word Detector - WLASL {args.variant.upper()} ({status})", (10, 28), 0.68)
            put_text(frame, f"Top: {current_word} ({current_conf:.2f})", (10, 60), 0.82, (0, 255, 255), 2)

            if top_items:
                line = " | ".join([f"{word}:{conf:.2f}" for word, conf in top_items])
                put_text(frame, f"Top-{len(top_items)}: {line[:95]}", (10, 92), 0.55)

            sent = " ".join(sentence)
            put_text(frame, f"Sentence: {sent[-85:]}", (10, 124), 0.60)
            put_text(frame, "a/Enter add | b back | c clear | p pause | q quit", (10, 154), 0.55)

            if len(buffer) < NUM_FRAMES:
                put_text(frame, f"Collecting motion frames: {len(buffer)}/{NUM_FRAMES}", (10, h - 25), 0.65, (0, 255, 0))

            cv2.imshow("Pretrained ASL Word Webcam Detector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
            elif key == ord("c"):
                sentence.clear()
            elif key == ord("b"):
                if sentence:
                    sentence.pop()
            elif key in (ord("a"), 13):
                now = time.time()
                if current_word != "..." and current_conf >= args.conf and (now - last_add) >= args.cooldown:
                    sentence.append(current_word.replace("_", " "))
                    last_add = now
                else:
                    print(f"Not added. Confidence={current_conf:.2f}, threshold={args.conf:.2f}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
