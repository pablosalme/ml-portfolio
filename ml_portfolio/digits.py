"""A controlled comparison of two Keras classifiers on MNIST."""

import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

SEED = 333
EPOCHS = 3
BATCH_SIZE = 1_000
ARCHITECTURES = ("dense", "convolutional")


def build_model(name: str) -> keras.Model:
    """Keep the original hidden layers but use a ten-class objective."""
    if name == "dense":
        features = [
            layers.Flatten(),
            layers.Dense(100, activation="relu"),
            layers.Dense(200, activation="relu"),
            layers.Dense(100, activation="relu"),
        ]
    elif name == "convolutional":
        features = [
            layers.Conv2D(10, (4, 4), activation="relu"),
            layers.Flatten(),
            layers.Dense(50, activation="relu"),
        ]
    else:
        raise ValueError(f"Unknown architecture: {name}")

    model = keras.Sequential(
        [keras.Input(shape=(28, 28, 1)), *features, layers.Dense(10, activation="softmax")],
        name=name,
    )
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def split_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partition only the training set. Both models see exactly the same examples."""
    return train_test_split(
        np.arange(len(labels)), test_size=0.1, stratify=labels, random_state=SEED
    )


def pixels(images: np.ndarray) -> np.ndarray:
    """Add the channel dimension and convert 8-bit intensities to [0, 1]."""
    return images[..., None].astype("float32") / 255.0


def score(labels: np.ndarray, predicted: np.ndarray) -> dict:
    """Report the full confusion matrix and the most frequent directed mistake."""
    matrix = confusion_matrix(labels, predicted, labels=np.arange(10))
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    actual, guessed = np.unravel_index(mistakes.argmax(), mistakes.shape)
    top = None
    if mistakes[actual, guessed]:
        top = {
            "actual": int(actual),
            "predicted": int(guessed),
            "count": int(mistakes[actual, guessed]),
        }
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "errors": int(mistakes.sum()),
        "most_common_error": top,
        "confusion_matrix": matrix.tolist(),
    }


def run() -> dict:
    """Use a fixed training budget and evaluate each final model once on the test set."""
    tf.config.experimental.enable_op_determinism()
    (images, labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
    train, val = split_indices(labels)
    x_train, x_val = pixels(images[train]), pixels(images[val])
    x_test = pixels(test_images)
    results = {}
    for name in ARCHITECTURES:
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED)
        model = build_model(name)
        history = model.fit(
            x_train,
            labels[train],
            validation_data=(x_val, labels[val]),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=2,
        )
        predicted = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1)
        results[name] = {
            "parameters": model.count_params(),
            "validation_accuracy": history.history["val_accuracy"],
            **score(test_labels, predicted),
        }
    return {
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "training": len(train),
        "validation": len(val),
        "test": len(test_labels),
        "models": results,
    }


if __name__ == "__main__":
    report = run()
    output = Path("results/mnist.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report["models"].items():
        print(f"{name}: accuracy {result['accuracy']:.2%}, macro F1 {result['macro_f1']:.4f}")
