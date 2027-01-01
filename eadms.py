"""
EADMS - Emotion-Affective Domain Mapping System (minimal proof of concept)

Re-implementation of the pipeline described in:
  Ansari, E. Z., Sajith, A. M., & Stevens, J. D. (2021). EADMS: A systemic
  approach to map emotions with Bloom's Affective Domain. IJIEST, 3(1), 21-32.
  https://doi.org/10.48293/IJIEST-62

Pipeline (Figure 1):
  upload -> clip 3 frames -> emotion analysis -> affective mapping -> bar graph

This is a reconstruction from the paper, not the original 2021 source code.
The paper used the Azure Face API, whose emotion attribute Microsoft has since
retired. This version uses the open FER+ model, which outputs the same eight
emotions, and runs locally. Scores will therefore differ from Azure's.

Install:  pip install opencv-python matplotlib numpy
Run:      python eadms.py class_recording.mp4
Check:    python eadms.py --verify      (recomputes the paper's Tables 5-11)
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Table 3: weight of each emotion on Bloom's Affective Domain
WEIGHTS = {
    "contempt": 0.0,   # No level of understanding
    "anger": 1.0,      # Receiving
    "fear": 2.0,       # Responding
    "neutral": 2.5,    # Between responding and valuing
    "surprise": 3.0,   # Valuing
    "sadness": 4.0,    # Organizing
    "disgust": 4.0,    # Organizing
    "happiness": 5.0,  # Characterizing
}
LEVELS = ["No understanding", "Receiving", "Responding",
          "Valuing", "Organizing", "Characterizing"]

# Position of each clip as a fraction of the video. The paper does not give
# exact positions; 2% and 98% avoid black frames at the very start and end.
CLIP_POINTS = {"start": 0.02, "middle": 0.50, "end": 0.98}

# Output order of the FER+ network
FERPLUS_LABELS = ["neutral", "happiness", "surprise", "sadness",
                  "anger", "disgust", "fear", "contempt"]

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODELS = {  # file name: (url, sha256)
    "emotion-ferplus-8.onnx": (
        "https://media.githubusercontent.com/media/onnx/models/main/validated/"
        "vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c"),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}


def get_model(name):
    """Return the local path of a model, downloading it on first use."""
    path = MODEL_DIR / name
    if not path.exists():
        url, sha256 = MODELS[name]
        print(f"Downloading {name} ...")
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {name}")
        MODEL_DIR.mkdir(exist_ok=True)
        path.write_bytes(data)
    return str(path)


# --- 1. Video-to-image clipper ---------------------------------------------
def clip_video(video_path, out_dir):
    """Save the start, middle and end frames; return {period: image path}."""
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")

    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:  # some browser recordings do not store a frame count
        total = 0
        while video.grab():
            total += 1
        video.release()
        video = cv2.VideoCapture(str(video_path))

    images = {}
    for period, fraction in CLIP_POINTS.items():
        video.set(cv2.CAP_PROP_POS_FRAMES, int(fraction * max(total - 1, 0)))
        ok, frame = video.read()
        if not ok:
            raise SystemExit(f"Cannot read the '{period}' frame")
        images[period] = out_dir / f"{period}.png"
        cv2.imwrite(str(images[period]), frame)
    video.release()
    return images


# --- 2. Emotion interface (replaces the Azure interface) --------------------
def analyse_emotions(image_path):
    """Return {emotion: confidence} summing to 1, or None if no face is found."""
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        get_model("face_detection_yunet_2023mar.onnx"), "", (width, height), 0.7)
    _, faces = detector.detect(image)
    if faces is None:
        return None

    # The system handles a single student, so keep only the largest face.
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
    side, cx, cy = max(w, h), x + w / 2, y + h / 2
    x1, y1 = max(int(cx - side / 2), 0), max(int(cy - side / 2), 0)
    x2, y2 = min(int(cx + side / 2), width), min(int(cy + side / 2), height)
    face = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    # FER+ expects a 64x64 greyscale face with raw 0-255 values.
    face = cv2.resize(face, (64, 64)).astype(np.float32)
    net = cv2.dnn.readNetFromONNX(get_model("emotion-ferplus-8.onnx"))
    net.setInput(face.reshape(1, 1, 64, 64))
    logits = net.forward().flatten()

    exp = np.exp(logits - logits.max())  # softmax
    return {k: float(v) for k, v in zip(FERPLUS_LABELS, exp / exp.sum())}


# --- 3. Emotion-Affective Domain Mapping -------------------------------------
def understanding_score(emotions):
    """Sum of (emotion confidence x weight): a value between 0 and 5."""
    return sum(WEIGHTS[name] * value for name, value in emotions.items())


# --- 4. Dashboard generator --------------------------------------------------
def plot_dashboard(scores, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    names = [period.upper() for period in scores]
    bars = ax.bar(names, [s if s is not None else 0 for s in scores.values()],
                  color="dimgray", zorder=2)
    ax.bar_label(bars, ["no face" if s is None else f"{s:.2f}"
                        for s in scores.values()], padding=3)
    ax.set_yticks(range(6), LEVELS)
    ax.set_ylim(0, 6)
    ax.set_title("UNDERSTANDING DASHBOARD")
    ax.set_xlabel("TIME OF RECORD")
    ax.set_ylabel("LEVEL OF UNDERSTANDING")
    ax.grid(axis="y", alpha=0.4, zorder=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(video_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = clip_video(video_path, out_dir)
    emotions = {period: analyse_emotions(path) for period, path in images.items()}
    (out_dir / "emotions.txt").write_text(json.dumps(emotions, indent=2))

    scores = {period: None if e is None else understanding_score(e)
              for period, e in emotions.items()}
    (out_dir / "scores.txt").write_text(json.dumps(scores, indent=2))
    plot_dashboard(scores, out_dir / "dashboard.png")

    for period, score in scores.items():
        if score is None:
            print(f"{period:<7} no face detected")
        else:
            top = max(emotions[period], key=emotions[period].get)
            print(f"{period:<7} score {score:.3f} / 5   strongest emotion: {top}")
    print(f"Results saved in: {out_dir}")


# --- Check the mapping against the paper's published values ------------------
PAPER_RESULTS = [  # (test case, period, Azure emotions, published score)
    (1, "start",  {"contempt": 0.001, "neutral": 0.042, "happiness": 0.957}, 4.89),
    (1, "middle", {"contempt": 0.002, "neutral": 0.86, "happiness": 0.138}, 2.48),
    (1, "end",    {"happiness": 1.0}, 5.0),
    (2, "start",  {"happiness": 1.0}, 5.0),
    (2, "middle", {"neutral": 0.106, "happiness": 0.894}, 4.735),
    (2, "end",    {"neutral": 0.44, "happiness": 0.56}, 3.9),
    (3, "start",  {"contempt": 0.001, "neutral": 0.005, "happiness": 0.994}, 4.9825),
    (3, "middle", {"neutral": 0.999, "sadness": 0.001}, 2.5015),
    (3, "end",    {"contempt": 0.123, "neutral": 0.177, "happiness": 0.699}, 3.9375),
    (4, "start",  {"neutral": 0.002, "happiness": 0.998}, 4.995),
    (4, "middle", {"neutral": 0.998, "sadness": 0.002}, 2.503),
    (4, "end",    {"neutral": 0.995, "sadness": 0.005}, 2.5075),
]


def verify():
    print("case  period   computed  published")
    for case, period, emotions, published in PAPER_RESULTS:
        score = understanding_score(emotions)
        note = "" if abs(score - published) < 1e-6 else "  <- differs"
        print(f"{case:<5} {period:<7} {score:>9.4f}  {published:>9.4f}{note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EADMS proof of concept")
    parser.add_argument("video", nargs="?", help="recording of one student")
    parser.add_argument("-o", "--out", default="eadms_output", help="output folder")
    parser.add_argument("--verify", action="store_true",
                        help="recompute the scores published in the paper")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        run(args.video or input("Path to class video: ").strip().strip('"'), args.out)
