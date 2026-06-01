import argparse
import time
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABEL_KEYS = {
    ord("0"): "idle",
    ord("1"): "left",
    ord("2"): "right",
    ord("3"): "clap",
}

LABELS = list(LABEL_KEYS.values())

BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
}
AUTO_BACKENDS = ("dshow", "msmf", "any")

BLACK_FRAME_MEAN_THRESHOLD = 15.0
BLACK_FRAME_STD_THRESHOLD = 8.0


def create_dataset_dirs(output_root: Path):
    for label in LABELS:
        (output_root / label).mkdir(parents=True, exist_ok=True)

    # Created early so later preprocessing/training scripts have stable targets.
    dataset_root = output_root.parent
    (dataset_root / "processed").mkdir(parents=True, exist_ok=True)
    (dataset_root / "unlabeled").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)


def open_camera(camera_index, backend_name, width, height, fps):
    backend = BACKENDS[backend_name]
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def frame_stats(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(gray.std())


def frame_mean_brightness(frame):
    mean, _ = frame_stats(frame)
    return mean


def is_black_frame(frame):
    mean, std = frame_stats(frame)
    return mean < BLACK_FRAME_MEAN_THRESHOLD and std < BLACK_FRAME_STD_THRESHOLD


def scan_cameras(start_index, max_index, backend_names):
    for backend_name in backend_names:
        scan_cameras_for_backend(start_index, max_index, backend_name)


def scan_cameras_for_backend(start_index, max_index, backend_name):
    print(f"\nScanning cameras with backend: {backend_name}")
    for index in range(start_index, max_index + 1):
        cap = open_camera(index, backend_name, 640, 480, 30)
        if cap is None:
            print(f"camera {index}: unavailable")
            continue

        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            brightness, contrast = frame_stats(frame)
            warning = " BLACK/NO SIGNAL" if is_black_frame(frame) else ""
            print(
                f"camera {index}: available ({w}x{h}), "
                f"brightness={brightness:.1f}, contrast={contrast:.1f}{warning}"
            )
        else:
            print(f"camera {index}: opened but no frame")
        cap.release()


def select_camera(start_index, max_index, backend_names, width, height, fps):
    for backend_name in backend_names:
        selected = select_camera_for_backend(start_index, max_index, backend_name, width, height, fps)
        if selected is not None:
            return selected
    return None


def select_camera_for_backend(start_index, max_index, backend_name, width, height, fps):
    for index in range(start_index, max_index + 1):
        cap = open_camera(index, backend_name, width, height, fps)
        if cap is None:
            continue

        accepted = False
        start = time.time()
        brightness = 0.0
        black_frame_count = 0
        checked_frame_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            brightness, contrast = frame_stats(frame)
            checked_frame_count += 1
            if is_black_frame(frame):
                black_frame_count += 1
            warning = ""
            if is_black_frame(frame):
                warning = "BLACK FRAME - probably wrong/broken camera"

            if checked_frame_count >= 30 and black_frame_count >= 30:
                print(f"camera {index}: skipped because it is black/no signal")
                break

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Camera {index} ({backend_name}) brightness={brightness:.1f} contrast={contrast:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press ENTER/SPACE to use this camera, N to next, Q to quit",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            if warning:
                cv2.putText(
                    frame,
                    warning,
                    (20, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow("Select Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (13, 32):
                accepted = True
                break
            if key in (ord("n"), ord("N")):
                break
            if key in (ord("q"), ord("Q")):
                cap.release()
                cv2.destroyWindow("Select Camera")
                return None

            # Move on automatically if the user does not answer, but leave enough
            # time to recognize the preview.
            if time.time() - start > 8:
                break

        cap.release()
        if accepted:
            cv2.destroyWindow("Select Camera")
            return index, backend_name

    cv2.destroyWindow("Select Camera")
    return None


def next_index(label_dir: Path, label: str) -> int:
    existing = sorted(label_dir.glob(f"{label}_*.mp4"))
    if not existing:
        return 1

    max_idx = 0
    for path in existing:
        stem = path.stem
        try:
            idx = int(stem.split("_")[-1])
        except ValueError:
            continue
        max_idx = max(max_idx, idx)
    return max_idx + 1


def next_unlabeled_index(output_dir: Path) -> int:
    existing = sorted(output_dir.glob("sample_*.mp4"))
    if not existing:
        return 1

    max_idx = 0
    for path in existing:
        try:
            idx = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        max_idx = max(max_idx, idx)
    return max_idx + 1


def draw_collection_guides(frame, left_ratio, right_ratio, center_ratio):
    h, w = frame.shape[:2]
    left_x = int(w * left_ratio)
    right_x = int(w * right_ratio)
    center_left = int(w * (0.5 - center_ratio / 2))
    center_right = int(w * (0.5 + center_ratio / 2))

    cv2.rectangle(frame, (center_left, 145), (center_right, h - 90), (80, 80, 80), 2)
    cv2.line(frame, (left_x, 135), (left_x, h - 80), (255, 180, 0), 3)
    cv2.line(frame, (right_x, 135), (right_x, h - 80), (255, 180, 0), 3)
    cv2.line(frame, (w // 2, 135), (w // 2, h - 80), (120, 120, 120), 1)

    cv2.putText(
        frame,
        "LEFT target",
        (max(15, left_x - 145), 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 180, 0),
        2,
    )
    cv2.putText(
        frame,
        "START",
        (center_left + 10, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (170, 170, 170),
        2,
    )
    cv2.putText(
        frame,
        "RIGHT target",
        (min(w - 170, right_x + 10), 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 180, 0),
        2,
    )


def draw_hud(frame, status, sample_counts, duration, left_ratio, right_ratio, center_ratio, unlabeled_mode=False):
    h, w = frame.shape[:2]

    draw_collection_guides(frame, left_ratio, right_ratio, center_ratio)

    cv2.rectangle(frame, (0, 0), (w, 130), (0, 0, 0), -1)
    controls_text = "SPACE: record unlabeled test video | q: quit" if unlabeled_mode else "0: idle | 1: left | 2: right | 3: clap | q: quit"
    cv2.putText(
        frame,
        controls_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Sample duration: {duration:.1f}s",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 220, 255),
        2,
    )
    counts_text = f"unlabeled: {sample_counts['unlabeled']}" if unlabeled_mode else " | ".join(f"{label}: {count}" for label, count in sample_counts.items())
    cv2.putText(frame, counts_text, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)

    if status:
        cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
        cv2.putText(
            frame,
            status,
            (20, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )


def countdown(cap, label, seconds, left_ratio, right_ratio, center_ratio):
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            return False

        remaining = seconds - (time.time() - start)
        if remaining <= 0:
            return True

        draw_collection_guides(frame, left_ratio, right_ratio, center_ratio)
        text = f"Prepare: {label.upper()}  {int(remaining) + 1}"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), 8)
        cv2.putText(
            frame,
            text,
            (40, frame.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3,
        )
        cv2.imshow("Sanuxibeat Data Collector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False


def record_sample(cap, output_path, label, duration, fps, frame_size, left_ratio, right_ratio, center_ratio):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)

    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            writer.release()
            return False

        elapsed = time.time() - start
        if elapsed >= duration:
            break

        writer.write(frame)
        preview = frame.copy()
        draw_collection_guides(preview, left_ratio, right_ratio, center_ratio)
        progress = min(1.0, elapsed / duration)
        cv2.rectangle(preview, (20, preview.shape[0] - 35), (int(20 + progress * 300), preview.shape[0] - 15), (0, 255, 0), -1)
        cv2.putText(
            preview,
            f"Recording {label.upper()}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
        )
        cv2.imshow("Sanuxibeat Data Collector", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            writer.release()
            return False

    writer.release()
    return True


def main():
    parser = argparse.ArgumentParser(description="Collect short gesture videos for Sanuxibeat.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "dataset" / "raw_videos"), help="Output dataset directory.")
    parser.add_argument(
        "--unlabeled",
        action="store_true",
        help="Record unlabeled test videos to dataset/unlabeled. Press SPACE to save each sample.",
    )
    parser.add_argument("--unlabeled-out", default=str(PROJECT_ROOT / "dataset" / "unlabeled"), help="Output directory for unlabeled test videos.")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam index. If omitted, the script opens camera selection and skips camera 0 by default.",
    )
    parser.add_argument(
        "--backend",
        choices=[*BACKENDS.keys(), "auto"],
        default="auto",
        help="Camera backend. Use auto to try dshow, msmf, then any.",
    )
    parser.add_argument("--scan", action="store_true", help="Scan available camera indexes, then exit.")
    parser.add_argument("--select-camera", action="store_true", help="Preview cameras and choose the correct one.")
    parser.add_argument("--start-camera", type=int, default=1, help="First camera index used by scan/select.")
    parser.add_argument("--max-camera", type=int, default=10, help="Highest camera index to scan.")
    parser.add_argument("--init-only", action="store_true", help="Create dataset folders, then exit.")
    parser.add_argument("--duration", type=float, default=1.0, help="Seconds per sample.")
    parser.add_argument("--countdown", type=float, default=2.0, help="Countdown seconds before recording.")
    parser.add_argument("--width", type=int, default=640, help="Capture width.")
    parser.add_argument("--height", type=int, default=480, help="Capture height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS.")
    parser.add_argument("--left-target", type=float, default=0.30, help="Left target line as a ratio of frame width.")
    parser.add_argument("--right-target", type=float, default=0.70, help="Right target line as a ratio of frame width.")
    parser.add_argument("--center-width", type=float, default=0.18, help="Start zone width as a ratio of frame width.")
    args = parser.parse_args()

    if not 0.05 < args.left_target < 0.5:
        raise ValueError("--left-target must be between 0.05 and 0.5")
    if not 0.5 < args.right_target < 0.95:
        raise ValueError("--right-target must be between 0.5 and 0.95")
    if not 0.05 < args.center_width < 0.5:
        raise ValueError("--center-width must be between 0.05 and 0.5")

    output_root = Path(args.out)
    create_dataset_dirs(output_root)
    unlabeled_root = Path(args.unlabeled_out)
    unlabeled_root.mkdir(parents=True, exist_ok=True)

    if args.init_only:
        print(f"Created dataset folders under: {output_root}")
        return

    backend_names = AUTO_BACKENDS if args.backend == "auto" else (args.backend,)

    if args.scan:
        scan_cameras(args.start_camera, args.max_camera, backend_names)
        return

    if args.camera is None and not args.scan:
        args.select_camera = True

    if args.select_camera:
        selected = select_camera(args.start_camera, args.max_camera, backend_names, args.width, args.height, args.fps)
        if selected is None:
            print("No camera selected.")
            return
        args.camera, args.backend = selected
        print(f"Selected camera index: {args.camera}, backend: {args.backend}")

    if args.backend == "auto":
        args.backend = "any"

    if args.unlabeled:
        sample_counts = {"unlabeled": len(list(unlabeled_root.glob("sample_*.mp4")))}
    else:
        sample_counts = {
            label: len(list((output_root / label).glob(f"{label}_*.mp4")))
            for label in LABELS
        }

    cap = open_camera(args.camera, args.backend, args.width, args.height, args.fps)
    if cap is None:
        raise RuntimeError(
            f"Cannot open camera index {args.camera} with backend {args.backend}. "
            "Try: python collect_data.py --scan --backend dshow"
        )

    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Camera opened, but no frame was received.")

    actual_height, actual_width = frame.shape[:2]
    frame_size = (actual_width, actual_height)
    if is_black_frame(frame):
        cap.release()
        cv2.destroyAllWindows()
        raise RuntimeError(
            f"Camera {args.camera} opened, but the frame is black/no signal. "
            "Use: python collect_data.py --select-camera --backend dshow"
        )

    status = (
        f"Camera {args.camera} ({args.backend}) {actual_width}x{actual_height}. "
        + ("Press SPACE to record unlabeled test videos." if args.unlabeled else "Put hands in start position, then press a class key.")
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            draw_hud(
                frame,
                status,
                sample_counts,
                args.duration,
                args.left_target,
                args.right_target,
                args.center_width,
                args.unlabeled,
            )
            cv2.imshow("Sanuxibeat Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if args.unlabeled and key == 32:
                idx = next_unlabeled_index(unlabeled_root)
                output_path = unlabeled_root / f"sample_{idx:04d}.mp4"

                if not countdown(cap, "unlabeled", args.countdown, args.left_target, args.right_target, args.center_width):
                    break

                ok = record_sample(
                    cap,
                    output_path,
                    "unlabeled",
                    args.duration,
                    args.fps,
                    frame_size,
                    args.left_target,
                    args.right_target,
                    args.center_width,
                )
                if not ok:
                    break

                sample_counts["unlabeled"] += 1
                status = f"Saved {output_path}"
                continue

            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
                idx = next_index(output_root / label, label)
                output_path = output_root / label / f"{label}_{idx:04d}.mp4"

                if not countdown(cap, label, args.countdown, args.left_target, args.right_target, args.center_width):
                    break

                ok = record_sample(
                    cap,
                    output_path,
                    label,
                    args.duration,
                    args.fps,
                    frame_size,
                    args.left_target,
                    args.right_target,
                    args.center_width,
                )
                if not ok:
                    break

                sample_counts[label] += 1
                status = f"Saved {output_path}"

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
