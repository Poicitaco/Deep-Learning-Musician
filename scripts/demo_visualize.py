import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from predict_gesture import DEFAULT_LABELS, load_labels, softmax
from preprocess_data import crop_frame
from train_simple_cnn_numpy import SimpleCNN


CANVAS_WIDTH = 1440
CANVAS_HEIGHT = 820
PANEL_WIDTH = 400
PANEL_HEIGHT = 320
PANEL_Y = 135


def fit_image(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def to_heatmap(image):
    normalized = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)


def draw_text(canvas, text, position, scale=0.7, color=(15, 35, 80), thickness=2):
    cv2.putText(
        canvas,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_probability_bars(canvas, labels, probs, predicted_index=None):
    x = 110
    y = 590
    max_width = 780
    row_height = 42

    draw_text(canvas, "CNN softmax probabilities", (x, y - 28), 0.75, (15, 35, 80), 2)
    for index, label in enumerate(labels):
        row_y = y + index * row_height
        value = float(probs[index]) if probs is not None else 0.0
        bar_width = int(max_width * value)
        color = (42, 145, 70) if index == predicted_index else (55, 115, 210)

        draw_text(canvas, label, (x, row_y + 22), 0.62, (15, 35, 80), 2)
        cv2.rectangle(canvas, (x + 100, row_y), (x + 100 + max_width, row_y + 25), (220, 226, 235), -1)
        cv2.rectangle(canvas, (x + 100, row_y), (x + 100 + bar_width, row_y + 25), color, -1)
        draw_text(canvas, f"{value:.3f}", (x + 905, row_y + 21), 0.58, (15, 35, 80), 2)


def create_canvas(raw_frame, mask, accumulator, frame_number, total_frames, labels, probs=None, predicted_index=None):
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), 255, dtype=np.uint8)
    draw_text(canvas, "SANUXIBEAT VISUAL INFERENCE DEMO", (55, 52), 1.0, (10, 30, 70), 2)
    draw_text(canvas, "Video frame  ->  MOG2 foreground mask  ->  Accumulated motion image  ->  CNN prediction", (55, 82), 0.55, (70, 85, 115), 1)

    raw_panel = fit_image(raw_frame, PANEL_WIDTH, PANEL_HEIGHT)
    mask_panel = fit_image(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), PANEL_WIDTH, PANEL_HEIGHT)
    motion_panel = fit_image(to_heatmap(accumulator), PANEL_WIDTH, PANEL_HEIGHT)

    panel_x = [55, 520, 985]
    panel_titles = ["1. Original video frame", "2. MOG2 foreground mask", "3. Motion image 32 x 32"]
    for x, title, panel in zip(panel_x, panel_titles, [raw_panel, mask_panel, motion_panel]):
        draw_text(canvas, title, (x, PANEL_Y - 16), 0.62, (10, 30, 70), 2)
        cv2.rectangle(canvas, (x - 2, PANEL_Y - 2), (x + PANEL_WIDTH + 2, PANEL_Y + PANEL_HEIGHT + 2), (10, 30, 70), 2)
        canvas[PANEL_Y:PANEL_Y + PANEL_HEIGHT, x:x + PANEL_WIDTH] = panel

    progress = frame_number / max(total_frames, 1)
    cv2.rectangle(canvas, (55, 480), (1385, 496), (220, 226, 235), -1)
    cv2.rectangle(canvas, (55, 480), (55 + int(1330 * progress), 496), (42, 105, 205), -1)
    draw_text(canvas, f"Processing frame {frame_number}/{total_frames}", (55, 530), 0.58, (70, 85, 115), 1)

    draw_probability_bars(canvas, labels, probs, predicted_index)

    if predicted_index is None:
        draw_text(canvas, "Prediction: waiting for the complete video", (1050, 595), 0.64, (90, 100, 120), 2)
    else:
        confidence = float(probs[predicted_index])
        draw_text(canvas, "FINAL PREDICTION", (1050, 585), 0.58, (42, 105, 205), 2)
        draw_text(canvas, labels[predicted_index].upper(), (1050, 635), 1.35, (42, 145, 70), 3)
        draw_text(canvas, f"confidence: {confidence:.3f}", (1050, 672), 0.62, (15, 35, 80), 2)

    draw_text(canvas, "SPACE: pause/resume  |  R: replay  |  Q or ESC: close", (930, 785), 0.48, (100, 110, 130), 1)
    return canvas


def run_video(video_path, model, labels, image_size, crop_top, crop_bottom, output_path=None, no_display=False):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    mog2 = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=25, detectShadows=False)
    kernel = np.ones((3, 3), np.uint8)
    accumulator = np.zeros((image_size, image_size), dtype=np.float32)
    frame_number = 0
    paused = False
    last_canvas = None
    last_raw_frame = None
    last_mask = None
    combined_mask = np.zeros((image_size, image_size), dtype=np.uint8)

    while True:
        if not paused:
            ok, current_raw_frame = cap.read()
            if not ok:
                break

            frame_number += 1
            last_raw_frame = current_raw_frame
            cropped = crop_frame(current_raw_frame, crop_top, crop_bottom)
            small_frame = cv2.resize(cropped, (image_size, image_size))
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            mask = mog2.apply(gray)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask_float = (mask > 0).astype(np.float32)
            last_mask = (mask_float * 255).astype(np.uint8)
            # Initial MOG2 frames often mark most pixels as foreground.
            # Skip them only in the summary visualization; CNN input stays unchanged.
            if frame_number > 3:
                combined_mask = np.maximum(combined_mask, last_mask)
            weight = 0.5 + (frame_number - 1) / 60.0
            accumulator += mask_float * weight
            display_accumulator = accumulator / max(accumulator.max(), 1e-6)

            last_canvas = create_canvas(
                raw_frame=last_raw_frame,
                mask=last_mask,
                accumulator=display_accumulator,
                frame_number=frame_number,
                total_frames=total_frames,
                labels=labels,
            )

        if not no_display:
            cv2.imshow("Sanuxibeat Visual Inference Demo", last_canvas)
            key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
            if key in (ord("q"), 27):
                cap.release()
                cv2.destroyAllWindows()
                return
            if key == ord(" "):
                paused = not paused
        else:
            time.sleep(0)

    cap.release()
    motion = accumulator / max(accumulator.max(), 1e-6)
    x = motion[None, None, :, :].astype(np.float32)
    probs = softmax(model.forward(x))[0]
    predicted_index = int(np.argmax(probs))

    final_canvas = create_canvas(
        raw_frame=last_raw_frame,
        mask=combined_mask,
        accumulator=motion,
        frame_number=frame_number,
        total_frames=total_frames,
        labels=labels,
        probs=probs,
        predicted_index=predicted_index,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), final_canvas)
        print(f"Saved demo image: {output_path}")

    print(f"{video_path} -> {labels[predicted_index]} ({float(probs[predicted_index]):.3f})")
    print("  " + " | ".join(f"{label}: {float(probs[i]):.3f}" for i, label in enumerate(labels)))

    if no_display:
        return

    while True:
        cv2.imshow("Sanuxibeat Visual Inference Demo", final_canvas)
        key = cv2.waitKey(40) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            cv2.destroyAllWindows()
            return run_video(video_path, model, labels, image_size, crop_top, crop_bottom, output_path, no_display)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Show the Sanuxibeat inference pipeline visually.")
    parser.add_argument("--video", required=True, help="Path to one video for visual inference.")
    parser.add_argument("--model", default="models/rerun_all_aug/simple_cnn_numpy_model.npz")
    parser.add_argument("--labels", default="dataset/processed/labels.json")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--crop-top", type=float, default=0.10)
    parser.add_argument("--crop-bottom", type=float, default=0.95)
    parser.add_argument("--output", help="Optional path for the final visual summary image.")
    parser.add_argument("--no-display", action="store_true", help="Process without opening an OpenCV window.")
    args = parser.parse_args()

    labels = load_labels(args.labels) if args.labels else DEFAULT_LABELS
    model = SimpleCNN(num_classes=len(labels), input_size=args.image_size, seed=42)
    model.load(args.model)

    run_video(
        video_path=Path(args.video),
        model=model,
        labels=labels,
        image_size=args.image_size,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        output_path=args.output,
        no_display=args.no_display,
    )


if __name__ == "__main__":
    main()
