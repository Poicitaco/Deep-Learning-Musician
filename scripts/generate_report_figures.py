import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from predict_gesture import softmax
from preprocess_data import LABELS, crop_frame, video_to_motion_image
from train_cnn_numpy import train_test_split
from train_simple_cnn_numpy import SimpleCNN, augment_batch


FIGURES_DIR = ROOT / "report" / "figures"
RUN_DIRS = {
    "No augmentation": ROOT / "models" / "rerun_none",
    "Left only": ROOT / "models" / "rerun_left_aug",
    "All classes": ROOT / "models" / "rerun_all_aug",
}
MAIN_RUN = RUN_DIRS["All classes"]

WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
GRAY = (120, 120, 120)
LIGHT_GRAY = (232, 232, 232)
BLUE = (210, 110, 35)
GREEN = (70, 150, 70)
ORANGE = (45, 145, 245)
RED = (70, 70, 220)
COLORS = [BLUE, GREEN, ORANGE, RED]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def canvas(width, height):
    return np.full((height, width, 3), 255, dtype=np.uint8)


def put_text(image, text, xy, scale=0.65, color=BLACK, thickness=1):
    cv2.putText(
        image,
        str(text),
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def save(name, image):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    cv2.imwrite(str(path), image)
    print(f"saved {path.relative_to(ROOT)}")


def draw_axes(image, left, top, right, bottom, y_min, y_max, y_ticks=5):
    cv2.line(image, (left, top), (left, bottom), BLACK, 2)
    cv2.line(image, (left, bottom), (right, bottom), BLACK, 2)
    for i in range(y_ticks + 1):
        ratio = i / y_ticks
        y = int(bottom - ratio * (bottom - top))
        value = y_min + ratio * (y_max - y_min)
        cv2.line(image, (left, y), (right, y), LIGHT_GRAY, 1)
        put_text(image, f"{value:.2f}", (left - 58, y + 5), 0.45, GRAY)


def draw_line_chart(image, rect, series, y_min, y_max, title, y_label):
    left, top, right, bottom = rect
    draw_axes(image, left, top, right, bottom, y_min, y_max)
    put_text(image, title, (left, top - 30), 0.78, BLACK, 2)
    put_text(image, y_label, (left - 60, top - 10), 0.48, GRAY)
    max_len = max(len(values) for _, values, _ in series)
    for tick in (1, 20, 40, 60, 80):
        x = int(left + (tick - 1) / max(1, max_len - 1) * (right - left))
        cv2.line(image, (x, bottom), (x, bottom + 5), BLACK, 1)
        put_text(image, tick, (x - 8, bottom + 24), 0.45, GRAY)
    put_text(image, "Epoch", (right - 35, bottom + 45), 0.5, GRAY)

    for name, values, color in series:
        points = []
        for i, value in enumerate(values):
            x = int(left + i / max(1, len(values) - 1) * (right - left))
            clipped = min(max(value, y_min), y_max)
            y = int(bottom - (clipped - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        cv2.polylines(image, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    legend_x = right - 180
    legend_y = top + 18
    for i, (name, _, color) in enumerate(series):
        y = legend_y + i * 26
        cv2.line(image, (legend_x, y), (legend_x + 28, y), color, 3)
        put_text(image, name, (legend_x + 38, y + 5), 0.48, BLACK)


def build_dataset_distribution():
    counts = [len(list((ROOT / "dataset" / "raw_videos" / label).glob("*.mp4"))) for label in LABELS]
    image = canvas(920, 600)
    put_text(image, "Dataset distribution after preprocessing", (45, 50), 0.9, BLACK, 2)
    left, top, right, bottom = 95, 100, 860, 510
    draw_axes(image, left, top, right, bottom, 0, 140, y_ticks=7)
    bar_width = 95
    gap = (right - left) // len(LABELS)
    for i, (label, value) in enumerate(zip(LABELS, counts)):
        x1 = left + i * gap + 48
        x2 = x1 + bar_width
        y = int(bottom - value / 140 * (bottom - top))
        cv2.rectangle(image, (x1, y), (x2, bottom), COLORS[i], -1)
        put_text(image, value, (x1 + 24, y - 14), 0.68, BLACK, 2)
        put_text(image, label, (x1 + 12, bottom + 32), 0.62, BLACK)
    put_text(image, f"Total: {sum(counts)} videos", (680, 575), 0.63, GRAY)
    save("dataset_distribution.png", image)


def colorize_motion(motion, width=210, height=210):
    gray = np.clip(motion * 255, 0, 255).astype(np.uint8)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def build_motion_examples():
    x = np.load(ROOT / "dataset" / "processed" / "X_motion.npy")
    y = np.load(ROOT / "dataset" / "processed" / "y.npy")
    image = canvas(1120, 365)
    put_text(image, "Representative MOG2 motion images", (40, 48), 0.9, BLACK, 2)
    for i, label in enumerate(LABELS):
        indices = np.where(y == i)[0]
        sample = x[indices[len(indices) // 2], 0]
        panel = colorize_motion(sample)
        x1 = 35 + i * 272
        image[90:300, x1:x1 + 210] = panel
        cv2.rectangle(image, (x1, 90), (x1 + 210, 300), BLACK, 1)
        put_text(image, label, (x1 + 70, 335), 0.72, BLACK, 2)
    save("motion_image_examples.png", image)


def read_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def fit_frame(frame, width=210, height=210):
    frame = crop_frame(frame, 0.10, 0.95)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def first_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read first frame: {video_path}")
    return frame


def build_raw_to_motion():
    video_path = sorted((ROOT / "dataset" / "raw_videos" / "left").glob("*.mp4"))[0]
    frames = read_frames(video_path)
    positions = [0, len(frames) // 2, len(frames) - 1]
    motion = video_to_motion_image(video_path, 32, 0.10, 0.95)
    panels = [fit_frame(frames[index]) for index in positions] + [colorize_motion(motion)]
    labels = ["First frame", "Middle frame", "Last frame", "Accumulated motion"]
    image = canvas(1120, 365)
    put_text(image, "From a short gesture video to one CNN input", (40, 48), 0.9, BLACK, 2)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x1 = 35 + i * 272
        image[90:300, x1:x1 + 210] = panel
        cv2.rectangle(image, (x1, 90), (x1 + 210, 300), BLACK, 1)
        put_text(image, label, (x1 + 14, 335), 0.58, BLACK, 1)
    save("raw_to_motion_example.png", image)


def draw_tensor_stack(image, x, y, width, height, depth, color, border=BLACK):
    offset = 7
    visible_depth = min(depth, 8)
    for layer in reversed(range(visible_depth)):
        shift = layer * offset
        cv2.rectangle(image, (x + shift, y - shift), (x + width + shift, y + height - shift), color, -1)
        cv2.rectangle(image, (x + shift, y - shift), (x + width + shift, y + height - shift), border, 2)


def draw_arrow(image, x1, y1, x2, y2):
    cv2.arrowedLine(image, (x1, y1), (x2, y2), BLACK, 2, cv2.LINE_AA, tipLength=0.12)


def build_cnn_architecture():
    image = canvas(1700, 610)
    put_text(image, "Simple CNN architecture implemented from scratch with NumPy", (45, 55), 1.0, BLACK, 2)
    put_text(image, "Input motion image", (72, 445), 0.62, BLACK, 2)
    put_text(image, "1 x 32 x 32", (98, 478), 0.58, GRAY, 1)
    draw_tensor_stack(image, 100, 165, 165, 220, 1, (225, 225, 225))

    draw_arrow(image, 315, 275, 445, 275)
    put_text(image, "Conv2D", (342, 225), 0.60, BLACK, 2)
    put_text(image, "8 kernels 3 x 3", (316, 250), 0.47, GRAY, 1)
    draw_tensor_stack(image, 480, 165, 165, 220, 8, (225, 165, 75))
    put_text(image, "Feature maps", (495, 445), 0.62, BLACK, 2)
    put_text(image, "8 x 32 x 32", (510, 478), 0.58, GRAY, 1)

    draw_arrow(image, 720, 275, 835, 275)
    put_text(image, "ReLU", (758, 225), 0.60, BLACK, 2)
    put_text(image, "MaxPool 2 x 2", (724, 250), 0.47, GRAY, 1)
    draw_tensor_stack(image, 865, 215, 95, 125, 8, (145, 195, 105))
    put_text(image, "Pooled maps", (855, 445), 0.62, BLACK, 2)
    put_text(image, "8 x 16 x 16", (860, 478), 0.58, GRAY, 1)

    draw_arrow(image, 1020, 275, 1120, 275)
    put_text(image, "Flatten", (1035, 245), 0.60, BLACK, 2)
    vector_x = 1150
    for i in range(18):
        cv2.rectangle(image, (vector_x, 145 + i * 14), (vector_x + 25, 156 + i * 14), (190, 205, 230), -1)
        cv2.rectangle(image, (vector_x, 145 + i * 14), (vector_x + 25, 156 + i * 14), BLACK, 1)
    put_text(image, "Vector", (1124, 445), 0.62, BLACK, 2)
    put_text(image, "2048", (1138, 478), 0.58, GRAY, 1)

    draw_arrow(image, 1200, 275, 1300, 275)
    put_text(image, "Dense", (1222, 245), 0.60, BLACK, 2)
    node_y = [195, 245, 295, 345]
    for y in node_y:
        cv2.circle(image, (1340, y), 17, (205, 175, 110), -1)
        cv2.circle(image, (1340, y), 17, BLACK, 2)
    put_text(image, "4 logits", (1305, 445), 0.62, BLACK, 2)

    draw_arrow(image, 1380, 275, 1495, 275)
    put_text(image, "Softmax", (1400, 245), 0.60, BLACK, 2)
    cv2.ellipse(image, (1570, 275), (82, 42), 0, 0, 360, (220, 220, 220), -1)
    cv2.ellipse(image, (1570, 275), (82, 42), 0, 0, 360, BLACK, 2)
    put_text(image, "probabilities", (1517, 281), 0.48, BLACK, 1)
    put_text(image, "idle | left | right | clap", (1460, 445), 0.55, BLACK, 2)

    put_text(image, "Learnable parameters: Conv2D = 80 | Dense = 8196 | Total = 8276", (45, 565), 0.63, GRAY, 1)
    save("cnn_architecture.png", image)


def build_raw_dataset_grid():
    image = canvas(1360, 820)
    put_text(image, "Raw dataset examples sampled from the four gesture classes", (42, 50), 0.9, BLACK, 2)
    cell_w, cell_h = 190, 145
    for row, label in enumerate(LABELS):
        videos = sorted((ROOT / "dataset" / "raw_videos" / label).glob("*.mp4"))
        positions = np.linspace(0, len(videos) - 1, 6, dtype=int)
        put_text(image, label, (42, 138 + row * 168), 0.72, BLACK, 2)
        for col, index in enumerate(positions):
            frame = first_frame(videos[index])
            frame = fit_frame(frame, cell_w, cell_h)
            x1 = 140 + col * 200
            y1 = 78 + row * 168
            image[y1:y1 + cell_h, x1:x1 + cell_w] = frame
            cv2.rectangle(image, (x1, y1), (x1 + cell_w, y1 + cell_h), BLACK, 1)
    put_text(image, "Six examples per class. Faces are not required by the classifier; CNN input is the MOG2 motion image.", (42, 790), 0.52, GRAY, 1)
    save("raw_dataset_grid.png", image)


def build_preprocessing_stages():
    video_path = sorted((ROOT / "dataset" / "raw_videos" / "left").glob("*.mp4"))[0]
    frames = read_frames(video_path)
    raw = frames[len(frames) // 2]
    cropped = crop_frame(raw, 0.10, 0.95)
    small = cv2.resize(cropped, (32, 32))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    mog2 = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=25, detectShadows=False)
    kernel = np.ones((3, 3), np.uint8)
    chosen_mask = None
    chosen_clean = None
    best_area = -1
    for frame_index, frame in enumerate(frames):
        resized = cv2.resize(crop_frame(frame, 0.10, 0.95), (32, 32))
        value = cv2.GaussianBlur(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        mask = mog2.apply(value)
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
        area = int(np.count_nonzero(clean))
        if frame_index >= 3 and area > best_area:
            chosen_mask = mask.copy()
            chosen_clean = clean.copy()
            best_area = area
    motion = video_to_motion_image(video_path, 32, 0.10, 0.95)

    panels = [
        fit_frame(raw, 180, 180),
        cv2.cvtColor(cv2.resize(gray, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cv2.resize(blurred, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cv2.resize(chosen_mask, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cv2.resize(chosen_clean, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR),
        colorize_motion(motion, 180, 180),
    ]
    labels = ["Crop frame", "Grayscale", "Gaussian blur", "MOG2 mask", "Morphology", "Motion image"]
    image = canvas(1430, 330)
    put_text(image, "Preprocessing stages for one gesture video", (42, 48), 0.9, BLACK, 2)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x1 = 35 + i * 232
        image[92:272, x1:x1 + 180] = panel
        cv2.rectangle(image, (x1, 92), (x1 + 180, 272), BLACK, 1)
        put_text(image, label, (x1 + 8, 308), 0.54, BLACK, 1)
        if i < len(panels) - 1:
            draw_arrow(image, x1 + 184, 182, x1 + 222, 182)
    save("preprocessing_stages.png", image)


def build_augmentation_examples():
    x = np.load(ROOT / "dataset" / "processed" / "X_motion.npy")
    y = np.load(ROOT / "dataset" / "processed" / "y.npy")
    sample_index = int(np.where(y == 1)[0][len(np.where(y == 1)[0]) // 2])
    original = x[sample_index:sample_index + 1]
    variants = [original[0, 0]]
    rng = np.random.default_rng(7)
    for _ in range(4):
        variants.append(augment_batch(original, np.array([1]), rng=rng)[0, 0])
    labels = ["Original", "Variant 1", "Variant 2", "Variant 3", "Variant 4"]
    image = canvas(1280, 355)
    put_text(image, "Training augmentation examples for one left motion image", (42, 48), 0.9, BLACK, 2)
    for i, (variant, label) in enumerate(zip(variants, labels)):
        panel = colorize_motion(variant, 205, 205)
        x1 = 35 + i * 248
        image[90:295, x1:x1 + 205] = panel
        cv2.rectangle(image, (x1, 90), (x1 + 205, 295), BLACK, 1)
        put_text(image, label, (x1 + 54, 332), 0.62, BLACK, 1)
    save("augmentation_examples.png", image)


def load_test_predictions():
    x = np.load(ROOT / "dataset" / "processed" / "X_motion.npy")
    y = np.load(ROOT / "dataset" / "processed" / "y.npy")
    rng = np.random.default_rng(42)
    _, test_idx = train_test_split(x, y, 0.2, rng)
    x_test, y_test = x[test_idx], y[test_idx]
    model = SimpleCNN(num_classes=len(LABELS), input_size=32, seed=42)
    model.load(MAIN_RUN / "simple_cnn_numpy_model.npz")
    probs = softmax(model.forward(x_test))
    preds = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    return x_test, y_test, preds, confidence


def draw_prediction_cell(image, x1, y1, motion, true_label, predicted_label, confidence, width=155, height=155):
    panel = colorize_motion(motion, width, height)
    image[y1:y1 + height, x1:x1 + width] = panel
    border = GREEN if true_label == predicted_label else RED
    cv2.rectangle(image, (x1, y1), (x1 + width, y1 + height), border, 3)
    put_text(image, f"true: {true_label}", (x1, y1 + height + 25), 0.48, BLACK, 1)
    put_text(image, f"pred: {predicted_label}", (x1, y1 + height + 48), 0.48, border, 2)
    put_text(image, f"conf: {confidence:.3f}", (x1, y1 + height + 70), 0.44, GRAY, 1)


def build_test_prediction_gallery():
    x_test, y_test, preds, confidence = load_test_predictions()
    selected = []
    for label_index in range(len(LABELS)):
        indices = np.where(y_test == label_index)[0]
        ordered = indices[np.argsort(confidence[indices])]
        selected.extend([int(ordered[0]), int(ordered[len(ordered) // 2]), int(ordered[-1])])

    image = canvas(1280, 870)
    put_text(image, "Test prediction gallery: true label, predicted label and confidence", (42, 50), 0.9, BLACK, 2)
    for i, index in enumerate(selected):
        row, col = divmod(i, 6)
        x1 = 52 + col * 202
        y1 = 92 + row * 360
        draw_prediction_cell(
            image,
            x1,
            y1,
            x_test[index, 0],
            LABELS[int(y_test[index])],
            LABELS[int(preds[index])],
            float(confidence[index]),
        )
    put_text(image, "Green border: correct prediction | Red border: misclassification", (42, 835), 0.54, GRAY, 1)
    save("test_prediction_gallery.png", image)


def build_misclassified_examples():
    x_test, y_test, preds, confidence = load_test_predictions()
    wrong = np.where(y_test != preds)[0]
    image = canvas(1460, 430)
    put_text(image, f"Misclassified test examples ({len(wrong)} of {len(y_test)} test videos)", (42, 50), 0.9, BLACK, 2)
    for i, index in enumerate(wrong):
        x1 = 38 + i * 202
        draw_prediction_cell(
            image,
            x1,
            92,
            x_test[index, 0],
            LABELS[int(y_test[index])],
            LABELS[int(preds[index])],
            float(confidence[index]),
            width=150,
            height=150,
        )
    put_text(image, "The dominant errors involve idle or gestures with weak accumulated motion.", (42, 400), 0.54, GRAY, 1)
    save("misclassified_examples.png", image)


def build_visual_inference_demo():
    video_path = ROOT / "dataset" / "unlabeled" / "sample_0001.mp4"
    if not video_path.exists():
        print("skip visual_inference_demo.png: no dataset/unlabeled/sample_0001.mp4")
        return
    subprocess_script = ROOT / "scripts" / "demo_visualize.py"
    output_path = FIGURES_DIR / "visual_inference_demo.png"
    import subprocess
    subprocess.run(
        [
            sys.executable,
            str(subprocess_script),
            "--video",
            str(video_path),
            "--output",
            str(output_path),
            "--no-display",
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"saved {output_path.relative_to(ROOT)}")


def build_training_curves(metrics):
    history = metrics["history"]
    image = canvas(1360, 620)
    draw_line_chart(
        image,
        (95, 100, 640, 520),
        [("Loss", history["loss"], RED)],
        0.0,
        1.4,
        "Training loss",
        "Cross entropy",
    )
    draw_line_chart(
        image,
        (790, 100, 1300, 520),
        [
            ("Train accuracy", history["train_acc"], BLUE),
            ("Test accuracy", history["test_acc"], GREEN),
        ],
        0.2,
        1.0,
        "Accuracy by epoch",
        "Accuracy",
    )
    put_text(
        image,
        f"Selected checkpoint: epoch {metrics['best_epoch']} | best test accuracy: {metrics['best_test_accuracy'] * 100:.2f}%",
        (760, 585),
        0.57,
        GRAY,
    )
    save("training_curves.png", image)


def build_augmentation_comparison(all_metrics):
    names = list(all_metrics.keys())
    values = [all_metrics[name]["best_test_accuracy"] * 100 for name in names]
    epochs = [all_metrics[name]["best_epoch"] for name in names]
    image = canvas(960, 610)
    put_text(image, "Comparison of augmentation strategies", (48, 52), 0.9, BLACK, 2)
    left, top, right, bottom = 100, 110, 900, 510
    draw_axes(image, left, top, right, bottom, 88, 94, y_ticks=6)
    bar_width = 120
    gap = (right - left) // len(names)
    for i, (name, value, epoch) in enumerate(zip(names, values, epochs)):
        x1 = left + i * gap + 64
        x2 = x1 + bar_width
        y = int(bottom - (value - 88) / 6 * (bottom - top))
        cv2.rectangle(image, (x1, y), (x2, bottom), COLORS[i], -1)
        put_text(image, f"{value:.2f}%", (x1 + 5, y - 15), 0.62, BLACK, 2)
        put_text(image, name, (x1 - 8, bottom + 34), 0.53, BLACK)
        put_text(image, f"best epoch {epoch}", (x1 - 2, bottom + 62), 0.45, GRAY)
    save("augmentation_comparison.png", image)


def build_confusion_matrix(metrics):
    cm = np.array(metrics["confusion_matrix"], dtype=np.int64)
    image = canvas(790, 700)
    put_text(image, "Confusion matrix on the held-out test set", (42, 52), 0.82, BLACK, 2)
    origin_x, origin_y, cell = 210, 145, 105
    max_value = int(cm.max())
    for row, true_label in enumerate(LABELS):
        put_text(image, true_label, (115, origin_y + row * cell + 62), 0.63, BLACK)
        for col, value in enumerate(cm[row]):
            strength = int(230 * value / max_value)
            color = (255 - strength, 245 - strength // 2, 255)
            x1 = origin_x + col * cell
            y1 = origin_y + row * cell
            cv2.rectangle(image, (x1, y1), (x1 + cell, y1 + cell), color, -1)
            cv2.rectangle(image, (x1, y1), (x1 + cell, y1 + cell), WHITE, 2)
            put_text(image, int(value), (x1 + 42, y1 + 62), 0.72, BLACK, 2)
    for col, label in enumerate(LABELS):
        put_text(image, label, (origin_x + col * cell + 22, origin_y - 22), 0.60, BLACK)
    put_text(image, "Predicted label", (330, 105), 0.64, GRAY)
    put_text(image, "True label", (42, 128), 0.64, GRAY)
    put_text(image, f"Accuracy: {np.trace(cm) / cm.sum() * 100:.2f}% ({np.trace(cm)}/{cm.sum()})", (470, 640), 0.58, GRAY)
    save("confusion_matrix.png", image)


def class_metrics(cm):
    cm = np.asarray(cm, dtype=np.float64)
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def build_per_class_metrics(metrics):
    precision, recall, f1 = class_metrics(metrics["confusion_matrix"])
    image = canvas(1100, 650)
    put_text(image, "Per-class classification metrics", (48, 52), 0.9, BLACK, 2)
    left, top, right, bottom = 100, 110, 1040, 530
    draw_axes(image, left, top, right, bottom, 0, 1, y_ticks=5)
    bar_width = 34
    gap = (right - left) // len(LABELS)
    rows = [("Precision", precision, BLUE), ("Recall", recall, GREEN), ("F1-score", f1, ORANGE)]
    for i, label in enumerate(LABELS):
        base_x = left + i * gap + 48
        for j, (_, values, color) in enumerate(rows):
            value = values[i]
            x1 = base_x + j * (bar_width + 10)
            y = int(bottom - value * (bottom - top))
            cv2.rectangle(image, (x1, y), (x1 + bar_width, bottom), color, -1)
            put_text(image, f"{value * 100:.1f}", (x1 - 1, y - 10), 0.42, BLACK)
        put_text(image, label, (base_x + 28, bottom + 32), 0.60, BLACK)
    legend_x = 385
    for i, (name, _, color) in enumerate(rows):
        x = legend_x + i * 165
        cv2.rectangle(image, (x, 590), (x + 22, 612), color, -1)
        put_text(image, name, (x + 32, 609), 0.52, BLACK)
    save("per_class_metrics.png", image)

    summary = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
        }
        for i, label in enumerate(LABELS)
    }
    summary["macro_average"] = {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1_score": float(f1.mean()),
    }
    with open(MAIN_RUN / "per_class_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {(MAIN_RUN / 'per_class_metrics.json').relative_to(ROOT)}")


def main():
    all_metrics = {
        name: load_json(run_dir / "simple_cnn_metrics.json")
        for name, run_dir in RUN_DIRS.items()
    }
    main_metrics = all_metrics["All classes"]
    build_dataset_distribution()
    build_raw_dataset_grid()
    build_motion_examples()
    build_raw_to_motion()
    build_preprocessing_stages()
    build_augmentation_examples()
    build_cnn_architecture()
    build_training_curves(main_metrics)
    build_augmentation_comparison(all_metrics)
    build_confusion_matrix(main_metrics)
    build_per_class_metrics(main_metrics)
    build_test_prediction_gallery()
    build_misclassified_examples()
    build_visual_inference_demo()


if __name__ == "__main__":
    main()
