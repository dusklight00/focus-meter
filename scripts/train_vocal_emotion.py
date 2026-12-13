"""Offline training CLI for the RAVDESS 1D-CNN vocal emotion classifier."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from focus_meter.detectors.vocal_emotion import pad_feature_1d

RAVDESS_EMOTIONS: dict[int, str] = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}


def _import_keras() -> tuple[Any, Any]:
    """Import Keras and ``to_categorical`` compatibly across Keras 2 and Keras 3."""
    try:
        import keras
        from keras.utils import to_categorical

        return keras, to_categorical
    except ImportError:
        from tensorflow import keras
        from tensorflow.keras.utils import to_categorical

        return keras, to_categorical


def _generate_label_wavefile(wavfile_path: Path) -> dict[str, str]:
    """Parse RAVDESS filename metadata into emotion and speaker gender."""
    parameters = wavfile_path.stem.split("-")
    if len(parameters) < 7:
        raise ValueError(
            f"Invalid RAVDESS filename (expected at least 7 '-' fields): {wavfile_path}"
        )
    emotion_id = int(parameters[2])
    actor_id = int(parameters[6])
    emotion = RAVDESS_EMOTIONS.get(emotion_id)
    if emotion is None:
        raise ValueError(f"Unknown RAVDESS emotion id {emotion_id} in {wavfile_path}")
    gender = "female" if actor_id % 2 == 0 else "male"
    return {"emotion": emotion, "gender": gender}


def _extract_feature(
    wavfile_path: Path,
    sample_rate: int = 44100,
    duration: float = 2.5,
    offset: float = 0.5,
    n_mfcc: int = 13,
) -> list[float]:
    import librosa

    samples, sr = librosa.load(
        str(wavfile_path),
        res_type="soxr_hq",
        duration=duration,
        sr=sample_rate,
        offset=offset,
    )
    if samples is None or len(samples) == 0:
        raise ValueError(f"Loaded audio clip contains no samples: {wavfile_path}")
    mfccs = librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs, axis=0).tolist()


def _pad_features(features: list[list[float]], max_pad_length: int) -> np.ndarray:
    """Zero-pad or truncate each 1D MFCC sequence to ``(N, max_pad_length, 1)``."""
    padded_rows = [pad_feature_1d(feature, max_pad=max_pad_length)[0] for feature in features]
    return np.stack(padded_rows, axis=0)[..., np.newaxis]


def _load_or_extract_dataset(
    dataset_dir: Path,
    features_cache: Path | None,
    labels_cache: Path | None,
) -> tuple[list[list[float]], list[str]]:
    if (
        features_cache is not None
        and labels_cache is not None
        and features_cache.is_file()
        and labels_cache.is_file()
    ):
        with features_cache.open("r", encoding="utf-8") as handle:
            features = json.load(handle)
        with labels_cache.open("r", encoding="utf-8") as handle:
            labels = json.load(handle)
        return features, labels

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    from tqdm import tqdm

    dataset_features: list[list[float]] = []
    dataset_labels: list[str] = []

    actor_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    for actor_dir in tqdm(actor_dirs, desc="Extracting MFCC features"):
        for wav_path in sorted(actor_dir.iterdir()):
            if not wav_path.is_file() or wav_path.suffix.lower() != ".wav":
                continue
            feature = _extract_feature(wav_path)
            label = _generate_label_wavefile(wav_path)
            dataset_features.append(feature)
            dataset_labels.append(f"{label['emotion']}__{label['gender']}")

    if features_cache is not None and labels_cache is not None:
        features_cache.parent.mkdir(parents=True, exist_ok=True)
        labels_cache.parent.mkdir(parents=True, exist_ok=True)
        with features_cache.open("w", encoding="utf-8") as handle:
            json.dump(dataset_features, handle)
        with labels_cache.open("w", encoding="utf-8") as handle:
            json.dump(dataset_labels, handle)

    return dataset_features, dataset_labels


def build_model(input_length: int, num_classes: int) -> Any:
    """Build the 1D-CNN vocal emotion classifier."""
    keras, _ = _import_keras()
    layers = keras.layers

    model = keras.models.Sequential(
        [
            layers.Input(shape=(input_length, 1)),
            layers.Conv1D(256, 5, padding="same"),
            layers.Activation("relu"),
            layers.Conv1D(128, 5, padding="same"),
            layers.Activation("relu"),
            layers.Dropout(0.1),
            layers.MaxPooling1D(pool_size=8),
            layers.Conv1D(128, 5, padding="same"),
            layers.Activation("relu"),
            layers.Conv1D(128, 5, padding="same"),
            layers.Activation("relu"),
            layers.Flatten(),
            layers.Dense(num_classes),
            layers.Activation("softmax"),
        ]
    )

    # Omit legacy `decay=1e-6` argument removed in Keras 2.11+ / Keras 3.
    optimizer = keras.optimizers.RMSprop(learning_rate=1e-5)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"],
    )
    return model


def train(
    dataset_dir: Path,
    output_model: Path,
    output_encoder: Path,
    epochs: int = 100,
    batch_size: int = 16,
    max_pad_length: int = 216,
    test_size: float = 0.2,
    random_state: int = 42,
    features_cache: Path | None = None,
    labels_cache: Path | None = None,
) -> Any:
    """Train the vocal emotion classifier and save model weights and label encoder."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    _, to_categorical = _import_keras()

    features, labels = _load_or_extract_dataset(dataset_dir, features_cache, labels_cache)
    if len(features) != len(labels):
        raise ValueError(
            f"Feature/label count mismatch: got {len(features)} features and {len(labels)} labels"
        )
    if not features:
        raise ValueError(f"No training samples found in {dataset_dir}")

    # Fit LabelEncoder once on all labels before splitting so train and validation
    # share an identical class-index mapping.
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    num_classes = len(encoder.classes_)
    categorical_labels = to_categorical(encoded_labels, num_classes=num_classes)

    x_all = _pad_features(features, max_pad_length=max_pad_length)
    x_train, x_val, y_train, y_val = train_test_split(
        x_all,
        categorical_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_labels,
    )

    model = build_model(input_length=max_pad_length, num_classes=num_classes)
    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
    )

    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model))

    output_encoder.parent.mkdir(parents=True, exist_ok=True)
    with output_encoder.open("wb") as handle:
        pickle.dump(encoder, handle)
    return history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Focus Meter 1D-CNN vocal emotion classifier on RAVDESS."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("services/vocal_emotion/dataset"),
        help="Directory containing RAVDESS Actor_* folders.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("models/vocal_emotion/model.h5"),
        help="Destination path for the trained Keras model.",
    )
    parser.add_argument(
        "--output-encoder",
        type=Path,
        default=Path("models/vocal_emotion/encoder.pkl"),
        help="Destination path for the pickled scikit-learn LabelEncoder.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Mini-batch size for training.",
    )
    parser.add_argument(
        "--max-pad-length",
        type=int,
        default=216,
        help="Fixed MFCC time-step length for 1D-CNN input.",
    )
    parser.add_argument(
        "--features-cache",
        type=Path,
        default=None,
        help="Optional JSON cache path for extracted MFCC features.",
    )
    parser.add_argument(
        "--labels-cache",
        type=Path,
        default=None,
        help="Optional JSON cache path for extracted labels.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train(
        dataset_dir=args.dataset_dir,
        output_model=args.output_model,
        output_encoder=args.output_encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_pad_length=args.max_pad_length,
        features_cache=args.features_cache,
        labels_cache=args.labels_cache,
    )


if __name__ == "__main__":
    main()
