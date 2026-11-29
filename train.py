"""Train a MobileNetV2 transfer-learning model on Oxford-IIIT Pet."""

import argparse
import csv
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "pet_breed_classifier.keras"
LABELS_PATH = MODEL_DIR / "class_names.json"
CUSTOM_DATA_DIR = ROOT / "custom_data"
CUSTOM_IMAGE_SOURCES_PATH = ROOT / "CUSTOM_IMAGE_SOURCES.csv"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 8
FINE_TUNE_LAYERS = 30
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_custom_samples(base_class_names):
    """Read custom breeds and split by source group to avoid image leakage."""
    if not CUSTOM_DATA_DIR.exists():
        return list(base_class_names), None

    breed_dirs = sorted(path for path in CUSTOM_DATA_DIR.iterdir() if path.is_dir())
    if not breed_dirs:
        return list(base_class_names), None

    def normalized(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())

    known_names = {normalized(name) for name in base_class_names}
    custom_names = [path.name for path in breed_dirs]
    duplicates = [name for name in custom_names if normalized(name) in known_names]
    if duplicates:
        raise ValueError(
            "custom_data contains a breed already in Oxford-IIIT Pet: "
            + ", ".join(duplicates)
        )

    source_groups = {}
    if CUSTOM_IMAGE_SOURCES_PATH.exists():
        with CUSTOM_IMAGE_SOURCES_PATH.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                breed = normalized(row.get("breed", ""))
                filename = Path(row.get("local_file", "")).name.lower()
                group = row.get("split_group", "").strip()
                if breed and filename and group:
                    source_groups[(breed, filename)] = group

    samples = {"train": [], "validation": [], "test": []}
    for class_offset, breed_dir in enumerate(breed_dirs):
        image_paths = sorted(
            path
            for path in breed_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(image_paths) < 10:
            raise ValueError(
                f"custom_data/{breed_dir.name} needs at least 10 images; "
                f"found {len(image_paths)}. More varied images are recommended."
            )

        groups = defaultdict(list)
        for image_path in image_paths:
            group = source_groups.get(
                (normalized(breed_dir.name), image_path.name.lower()),
                f"untracked:{image_path.stem}",
            )
            groups[group].append(image_path)
        group_names = sorted(groups)
        if len(group_names) < 3:
            raise ValueError(
                f"custom_data/{breed_dir.name} needs at least 3 distinct source groups "
                f"to create train/validation/test splits; found {len(group_names)}."
            )
        random.Random(SEED + class_offset).shuffle(group_names)
        test_group_count = max(1, round(len(group_names) * 0.15))
        validation_group_count = max(1, round(len(group_names) * 0.15))
        while test_group_count + validation_group_count >= len(group_names):
            if validation_group_count > 1:
                validation_group_count -= 1
            else:
                test_group_count -= 1

        test_groups = set(group_names[:test_group_count])
        validation_groups = set(
            group_names[test_group_count : test_group_count + validation_group_count]
        )
        train_groups = set(group_names) - test_groups - validation_groups
        class_index = len(base_class_names) + class_offset
        for group_name, paths in groups.items():
            if group_name in train_groups:
                split = "train"
            elif group_name in validation_groups:
                split = "validation"
            else:
                split = "test"
            samples[split].extend((path, class_index) for path in paths)
        print(
            f"{breed_dir.name}: {len(image_paths)} images from {len(groups)} source groups "
            f"-> train {sum(len(groups[g]) for g in train_groups)}, "
            f"validation {sum(len(groups[g]) for g in validation_groups)}, "
            f"test {sum(len(groups[g]) for g in test_groups)}"
        )

    return list(base_class_names) + custom_names, samples


def make_custom_dataset(samples):
    """Decode a list of (image path, class index) pairs into a tf.data.Dataset."""
    paths, labels = zip(*samples)
    dataset = tf.data.Dataset.from_tensor_slices(
        ([str(path) for path in paths], list(labels))
    )

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, tf.cast(label, tf.int64)

    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)


def prepare_datasets():
    """Load official splits and reserve part of the training split for validation."""
    (train_validation, test_dataset), info = tfds.load(
        "oxford_iiit_pet",
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
    )
    base_class_names = list(info.features["label"].names)
    class_names, custom_samples = collect_custom_samples(base_class_names)
    training_size = info.splits["train"].num_examples
    validation_size = max(1, int(training_size * 0.1))

    # Keep this shuffle order fixed so train and validation remain disjoint.
    train_validation = train_validation.shuffle(
        buffer_size=training_size,
        seed=SEED,
        reshuffle_each_iteration=False,
    )
    validation_dataset = train_validation.take(validation_size)
    training_dataset = train_validation.skip(validation_size)

    def resize_image(image, label):
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, label

    training_dataset = training_dataset.map(
        resize_image, num_parallel_calls=tf.data.AUTOTUNE
    )
    validation_dataset = validation_dataset.map(
        resize_image, num_parallel_calls=tf.data.AUTOTUNE
    )
    test_dataset = test_dataset.map(resize_image, num_parallel_calls=tf.data.AUTOTUNE)

    custom_test_size = 0
    if custom_samples:
        training_dataset = training_dataset.concatenate(
            make_custom_dataset(custom_samples["train"])
        )
        validation_dataset = validation_dataset.concatenate(
            make_custom_dataset(custom_samples["validation"])
        )
        # Put custom test images first so they are evaluated before a damaged TFDS record.
        test_dataset = make_custom_dataset(custom_samples["test"]).concatenate(
            test_dataset
        )
        custom_test_size = len(custom_samples["test"])
        print(
            f"Added custom breeds: {', '.join(class_names[len(base_class_names):])} "
            f"({sum(len(items) for items in custom_samples.values())} images)"
        )

    training_dataset = (
        training_dataset.shuffle(512, seed=SEED)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    validation_dataset = validation_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_size = int(info.splits["test"].num_examples)
    test_size += custom_test_size
    return training_dataset, validation_dataset, test_dataset, class_names, test_size


def build_model(number_of_classes: int) -> tf.keras.Model:
    """Build a small classifier on top of a frozen MobileNetV2 feature extractor."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(
        number_of_classes,
        activation="softmax",
        name="breed_probabilities",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="pawlens_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def save_training_curves(*histories) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    combined = {}
    for metric in ("accuracy", "val_accuracy", "loss", "val_loss"):
        combined[metric] = []
        for history in histories:
            combined[metric].extend(history.history.get(metric, []))

    axes[0].plot(combined["accuracy"], label="Train")
    axes[0].plot(combined["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(combined["loss"], label="Train")
    axes[1].plot(combined["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(REPORT_DIR / "training_curves.png", dpi=160)
    plt.close(figure)


def evaluate_and_save(model, test_dataset, class_names, expected_test_examples) -> None:
    true_labels = []
    predicted_labels = []
    evaluation_error = None

    try:
        for images, labels in test_dataset:
            probabilities = model.predict(images, verbose=0)
            true_labels.extend(labels.numpy().tolist())
            predicted_labels.extend(np.argmax(probabilities, axis=1).tolist())
    except tf.errors.OpError as error:
        # Keep partial metrics instead of retrying a corrupted TFDS cache.
        evaluation_error = f"{type(error).__name__}: {error.message}"

    if not true_labels:
        raise RuntimeError("No test examples could be read; test metrics were not saved.")

    test_accuracy = float(accuracy_score(true_labels, predicted_labels))
    evaluated_test_examples = len(true_labels)
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "test_accuracy": test_accuracy,
                "expected_test_examples": expected_test_examples,
                "evaluated_test_examples": evaluated_test_examples,
                "skipped_test_examples": max(
                    0, expected_test_examples - evaluated_test_examples
                ),
                "evaluation_complete": evaluation_error is None
                and evaluated_test_examples == expected_test_examples,
                "evaluation_error": evaluation_error,
                "classification_report": report,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    figure, axis = plt.subplots(figsize=(16, 14))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    positions = np.arange(len(class_names))
    axis.set_xticks(positions)
    axis.set_yticks(positions)
    axis.set_xticklabels(class_names, rotation=90, fontsize=6)
    axis.set_yticklabels(class_names, fontsize=6)
    axis.set_xlabel("Predicted breed")
    axis.set_ylabel("True breed")
    axis.set_title("Pet breed test confusion matrix")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    print(f"Test accuracy: {test_accuracy:.1%}")
    print(
        "Test examples evaluated: "
        f"{evaluated_test_examples}/{expected_test_examples}"
    )
    if evaluation_error:
        print(
            "Test evaluation stopped early because the cached dataset is damaged: "
            f"{evaluation_error}"
        )
    print(f"Reports saved in: {REPORT_DIR}")


def get_mobilenet_backbone(model: tf.keras.Model) -> tf.keras.Model:
    """Find the nested MobileNetV2 model without relying on its generated name."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2"):
            return layer
    raise ValueError("Could not find the MobileNetV2 backbone in the model.")


def prepare_fine_tuning(model: tf.keras.Model) -> None:
    """Unfreeze the final MobileNetV2 layers and compile for fine-tuning."""
    base_model = get_mobilenet_backbone(model)
    base_model.trainable = True
    fine_tune_at = max(0, len(base_model.layers) - FINE_TUNE_LAYERS)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers[fine_tune_at:]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )


def make_callbacks() -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate the PawLens model.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate the saved model without training it again.",
    )
    modes.add_argument(
        "--continue-training",
        action="store_true",
        help="Fine-tune the saved model instead of starting from ImageNet weights.",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if args.evaluate_only:
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            raise FileNotFoundError(
                "A saved model and class_names.json are required for evaluation."
            )
        with LABELS_PATH.open("r", encoding="utf-8") as file:
            class_names = json.load(file)
        _, _, test_dataset, dataset_class_names, expected_test_examples = prepare_datasets()
        if dataset_class_names != class_names:
            raise ValueError(
                "The saved model labels do not match the available custom_data folders. "
                "Restore those folders or train the model again."
            )
        model = tf.keras.models.load_model(MODEL_PATH)
        evaluate_and_save(
            model, test_dataset, class_names, expected_test_examples
        )
        return

    (
        training_dataset,
        validation_dataset,
        test_dataset,
        class_names,
        expected_test_examples,
    ) = prepare_datasets()

    if args.continue_training:
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            raise FileNotFoundError(
                "A saved model and class_names.json are required to continue training."
            )
        with LABELS_PATH.open("r", encoding="utf-8") as file:
            saved_class_names = json.load(file)
        if saved_class_names != class_names:
            raise ValueError("Saved model labels do not match the current dataset labels.")

        model = tf.keras.models.load_model(MODEL_PATH)
        baseline_metrics = model.evaluate(validation_dataset, verbose=0, return_dict=True)
        baseline_val_accuracy = float(baseline_metrics["accuracy"])
        saved_weights = model.get_weights()
        print(f"Saved model validation accuracy: {baseline_val_accuracy:.1%}")

        prepare_fine_tuning(model)
        history = model.fit(
            training_dataset,
            validation_data=validation_dataset,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=make_callbacks(),
        )
        best_val_accuracy = max(history.history["val_accuracy"])
        if best_val_accuracy <= baseline_val_accuracy:
            model.set_weights(saved_weights)
            print(
                "Continuation did not improve validation accuracy; "
                "keeping the previously saved model."
            )
        else:
            print(f"Validation accuracy improved to {best_val_accuracy:.1%}.")
        save_training_curves(history)
    else:
        model = build_model(number_of_classes=len(class_names))
        model.summary()

        head_history = model.fit(
            training_dataset,
            validation_data=validation_dataset,
            epochs=HEAD_EPOCHS,
            callbacks=make_callbacks(),
        )

        best_head_val_accuracy = max(head_history.history["val_accuracy"])
        head_weights = model.get_weights()
        prepare_fine_tuning(model)
        fine_tune_history = model.fit(
            training_dataset,
            validation_data=validation_dataset,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=make_callbacks(),
        )

        best_fine_tune_val_accuracy = max(fine_tune_history.history["val_accuracy"])
        if best_fine_tune_val_accuracy < best_head_val_accuracy:
            print(
                "Fine-tuning did not improve validation accuracy; "
                "keeping the frozen-backbone model."
            )
            model.set_weights(head_weights)
        save_training_curves(head_history, fine_tune_history)

    if len(class_names) > 37 and LABELS_PATH.exists():
        with LABELS_PATH.open("r", encoding="utf-8") as file:
            old_class_names = json.load(file)
        if len(old_class_names) == 37:
            backup_model_path = MODEL_DIR / "pet_breed_classifier_37_class_backup.keras"
            backup_labels_path = MODEL_DIR / "class_names_37_class_backup.json"
            if MODEL_PATH.exists() and not backup_model_path.exists():
                shutil.copy2(MODEL_PATH, backup_model_path)
                shutil.copy2(LABELS_PATH, backup_labels_path)

    model.save(MODEL_PATH)
    with LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_names, file, ensure_ascii=False, indent=2)
    evaluate_and_save(model, test_dataset, class_names, expected_test_examples)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
