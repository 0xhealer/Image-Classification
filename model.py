# Importing Libraries
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn import metrics
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Labels and Image Size
LABELS = ['ground', 'shaped', 'turned']
IMG_SIZE = 100
BATCH_SIZE = 32
MAX_EPOCHS = 500
VAL_FRACTION = 0.2
SEED = 42


def get_data(data_dir):
    """Load every readable image under data_dir/<label>/ as RGB, resized to IMG_SIZE."""
    images = []
    targets = []
    for class_num, label in enumerate(LABELS):
        path = os.path.join(data_dir, label)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Missing class folder: {path}")
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            img_arr = cv2.imread(img_path)
            if img_arr is None:
                print(f"Skipping unreadable file: {img_path}")
                continue
            img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
            images.append(cv2.resize(img_arr, (IMG_SIZE, IMG_SIZE)))
            targets.append(class_num)
    if not images:
        raise ValueError(f"No images found in {data_dir}")
    return np.array(images), np.array(targets)


def build_model():
    model = Sequential()
    model.add(Conv2D(32, 3, padding="same", activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)))
    model.add(MaxPool2D())

    model.add(Conv2D(32, 3, padding="same", activation="relu"))
    model.add(MaxPool2D())

    model.add(Conv2D(64, 3, padding="same", activation="relu"))
    model.add(MaxPool2D())
    model.add(Dropout(0.4))

    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dense(len(LABELS), activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        # Output layer already applies softmax, so the loss gets probabilities.
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy'],
    )
    return model


def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(15, 15))
    plt.subplot(2, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(2, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()


def main():
    train_location = input("Training Location: ").strip()
    test_location = input("Testing Location: ").strip()

    x_all, y_all = get_data(train_location)
    x_test, y_test = get_data(test_location)

    # Normalize the data
    x_all = x_all.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Validation comes out of the training folder; the test folder is used once at the end.
    x_train, x_val, y_train, y_val = train_test_split(
        x_all, y_all, test_size=VAL_FRACTION, stratify=y_all, random_state=SEED
    )

    # Image Data Generation (augmentation applied to training batches only)
    datagen = ImageDataGenerator(
        rotation_range=30,  # randomly rotate images (degrees)
        zoom_range=0.2,  # randomly zoom image
        width_shift_range=0.1,  # randomly shift horizontally (fraction of width)
        height_shift_range=0.1,  # randomly shift vertically (fraction of height)
        horizontal_flip=True,  # randomly flip images horizontally
        vertical_flip=False,
    )

    model = build_model()
    model.summary()

    early_stop = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=BATCH_SIZE, seed=SEED),
        epochs=MAX_EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=[early_stop],
    )

    plot_history(history)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(x_test), axis=-1)
    print(metrics.confusion_matrix(y_test, y_pred))
    print(metrics.classification_report(y_test, y_pred, target_names=LABELS, zero_division=0))


if __name__ == "__main__":
    main()
