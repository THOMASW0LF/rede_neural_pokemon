import os
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 8

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "pokedex_model.keras")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "pokedex_best.keras")
LAST_MODEL_PATH = os.path.join(MODEL_DIR, "pokedex_last.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.json")


def build_model(num_classes: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Flatten(),

        layers.Dense(256, activation="relu"),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(data_dir: str, epochs: int, resume: bool = False):
    os.makedirs(MODEL_DIR, exist_ok=True)

    training_dir = os.path.join(data_dir, "training_set")
    test_dir = os.path.join(data_dir, "test_set")

    if not os.path.isdir(training_dir):
        raise FileNotFoundError(f"Não encontrei a pasta: {training_dir}")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Não encontrei a pasta: {test_dir}")

    gerador_treinamento = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        horizontal_flip=True,
        zoom_range=0.3
    )

    gerador_teste = ImageDataGenerator(
        rescale=1.0 / 255
    )

    base_treinamento = gerador_treinamento.flow_from_directory(
        training_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    base_teste = gerador_teste.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    class_names = list(base_treinamento.class_indices.keys())
    num_classes = len(class_names)

    print("\nClasses encontradas:")
    for i, name in enumerate(class_names):
        print(f"{i}: {name}")

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    if resume and os.path.exists(LAST_MODEL_PATH):
        print("\nCarregando último modelo salvo...")
        model = keras.models.load_model(LAST_MODEL_PATH)
    elif resume and os.path.exists(BEST_MODEL_PATH):
        print("\nCarregando melhor modelo salvo...")
        model = keras.models.load_model(BEST_MODEL_PATH)
    else:
        print("\nCriando novo modelo...")
        model = build_model(num_classes)

    checkpoint_best = ModelCheckpoint(
        BEST_MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    checkpoint_last = ModelCheckpoint(
        LAST_MODEL_PATH,
        save_best_only=False,
        verbose=0
    )

    print("\nIniciando treinamento...")
    history = model.fit(
        base_treinamento,
        epochs=epochs,
        validation_data=base_teste,
        callbacks=[checkpoint_best, checkpoint_last]
    )

    plt.figure(figsize=(10, 6))
    plt.plot(history.history["accuracy"], label="Acurácia de Treino")
    plt.plot(history.history["val_accuracy"], label="Acurácia de Validação")
    plt.title("Evolução da Acurácia do Modelo")
    plt.xlabel("Épocas")
    plt.ylabel("Acurácia")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("\nGerando previsões no conjunto de teste...")

    previsoes = model.predict(base_teste)
    previsoes_classes = np.argmax(previsoes, axis=1)

    classes_reais = base_teste.classes

    # Accuracy
    acc = accuracy_score(classes_reais, previsoes_classes)
    print(f"\nAccuracy no teste: {acc * 100:.2f}%")

    # Matriz de confusão
    cm = confusion_matrix(classes_reais, previsoes_classes)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=base_treinamento.class_indices.keys(),
                yticklabels=base_treinamento.class_indices.keys())

    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title("Matriz de Confusão")
    plt.show()

    model.save(MODEL_PATH)
    print(f"\nModelo final salvo em: {MODEL_PATH}")
    print(f"Melhor modelo salvo em: {BEST_MODEL_PATH}")
    print(f"Último modelo salvo em: {LAST_MODEL_PATH}")
    print(f"Classes salvas em: {LABELS_PATH}")

    return history


def predict_image(image_path: str):
    if not os.path.exists(BEST_MODEL_PATH) and not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Nenhum modelo salvo foi encontrado. Treine o modelo antes.")

    model_path = BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else MODEL_PATH
    model = keras.models.load_model(model_path)

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError("Arquivo de classes não encontrado.")

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))   
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    top_3 = np.argsort(predictions)[::-1][:3]

    print("\nResultado da predição:")
    print(f"Pokémon identificado: {predicted_class}")
    print(f"Confiança: {confidence:.2f}%")

    print("\nTop 3 previsões:")
    for idx in top_3:
        print(f"- {class_names[idx]}: {predictions[idx] * 100:.2f}%")

    return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(description="Pokédex com CNN")
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--image", type=str)

    args = parser.parse_args()

    if args.mode == "train":
        train_model(args.data_dir, args.epochs, args.resume)
    elif args.mode == "predict":
        if not args.image:
            raise ValueError("Use --image para informar a imagem na predição.")
        predict_image(args.image)


if __name__ == "__main__":
    main()