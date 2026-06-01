# Sanuxibeat

Touchless gesture recognition project for a university deep learning course project.

## Repository

Source code, report, notebooks, and the raw gesture-video dataset:

https://github.com/Poicitaco/Deep-Learning-Musician

- Source code: https://github.com/Poicitaco/Deep-Learning-Musician/tree/main/scripts
- Raw video dataset: https://github.com/Poicitaco/Deep-Learning-Musician/tree/main/dataset/raw_videos

## Structure

- `scripts/`: data collection, preprocessing, and NumPy CNN training code.
- `tests/`: small tests for the NumPy CNN layers.
- `notebooks/`: Kaggle/local notebooks for experiments and report figures.
- `dataset/raw_videos/`: collected gesture videos.
- `models/`: generated model files and metrics.
- `artifacts/`: local archives or exported files that are not needed for source control.

## Common Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Collect data:

```bash
python scripts/collect_data.py
```

Record unlabeled test videos:

```bash
python scripts/collect_data.py --unlabeled
```

Preprocess videos into MOG2 motion images:

```bash
python scripts/preprocess_data.py
```

Run tests:

```bash
python tests/test_cnn_numpy.py
```

Train the simple NumPy CNN:

```bash
python scripts/train_simple_cnn_numpy.py --epochs 80 --lr 0.003 --augment all
```

Predict unlabeled test videos:

```bash
python scripts/predict_gesture.py --dir dataset/unlabeled
```
