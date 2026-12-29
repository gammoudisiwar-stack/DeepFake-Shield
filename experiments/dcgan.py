"""DCGAN en Keras sur les visages réels, puis test du détecteur sur ses images.

Règles du cours : convolutions stride 2 sans pooling, BatchNorm, ReLU dans G,
LeakyReLU(0,2) dans D, sortie Tanh, Adam(2e-4, β1 = 0,5), kernel 4 (pas de
damier), loss non saturante pour G.

Usage :
    python -m experiments.dcgan
"""

from __future__ import annotations

import argparse
import io

import keras
import numpy as np
import torch
from keras import layers, ops
from PIL import Image

from deepfake_shield.inference import Predictor
from experiments.common import (
    OUTPUT_DIR,
    SIZE,
    WEIGHTS_DIR,
    load_images,
    save_grid,
    setup,
    write_json,
)

NOISE = 100
WEIGHTS = WEIGHTS_DIR / "dcgan_generator.weights.h5"


def init() -> keras.initializers.Initializer:
    """Initialisation N(0, 0,02) de l'article DCGAN."""
    return keras.initializers.RandomNormal(stddev=0.02)


def build_generator() -> keras.Model:
    """G : bruit (1, 1, 100) -> image (64, 64, 3) dans [-1, 1]."""
    model = keras.Sequential([keras.Input(shape=(1, 1, NOISE))], name="generator")
    for filters, strides, padding in (
        (512, 1, "valid"),
        (256, 2, "same"),
        (128, 2, "same"),
        (64, 2, "same"),
    ):
        model.add(
            layers.Conv2DTranspose(
                filters,
                4,
                strides=strides,
                padding=padding,
                use_bias=False,
                kernel_initializer=init(),
            )
        )
        model.add(layers.BatchNormalization(momentum=0.9))
        model.add(layers.ReLU())
    model.add(
        layers.Conv2DTranspose(
            3, 4, strides=2, padding="same", activation="tanh", kernel_initializer=init()
        )
    )
    return model


def build_discriminator() -> keras.Model:
    """D : image (64, 64, 3) -> un logit (positif = réelle)."""
    model = keras.Sequential([keras.Input(shape=(SIZE, SIZE, 3))], name="discriminator")
    for index, filters in enumerate((64, 128, 256, 512)):
        model.add(layers.Conv2D(filters, 4, strides=2, padding="same", kernel_initializer=init()))
        if index:  # pas de BatchNorm sur la couche d'entrée
            model.add(layers.BatchNormalization(momentum=0.9))
        model.add(layers.LeakyReLU(negative_slope=0.2))
    model.add(layers.Conv2D(1, 4, padding="valid", kernel_initializer=init()))
    model.add(layers.Flatten())
    return model


class DCGAN(keras.Model):
    """Les deux réseaux et un pas d'entraînement alterné (moteur PyTorch)."""

    def __init__(self) -> None:
        super().__init__()
        self.generator = build_generator()
        self.discriminator = build_discriminator()
        self.seed_generator = keras.random.SeedGenerator(42)
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)
        self.g_optimizer = keras.optimizers.Adam(2e-4, beta_1=0.5)
        self.d_optimizer = keras.optimizers.Adam(2e-4, beta_1=0.5)
        self.trackers = {
            name: keras.metrics.Mean(name=name) for name in ("loss_d", "loss_g", "d_real", "d_fake")
        }

    def call(self, images):
        """Logits de D. Keras en a besoin pour construire le modèle avant ``fit``."""
        return self.discriminator(images)

    @property
    def metrics(self):
        return list(self.trackers.values())

    def noise(self, count: int):
        return keras.random.normal((count, 1, 1, NOISE), seed=self.seed_generator)

    def apply(self, loss, network, optimizer) -> None:
        self.zero_grad()
        loss.backward()
        weights = network.trainable_weights
        gradients = [weight.value.grad for weight in weights]
        with torch.no_grad():
            optimizer.apply(gradients, weights)

    def train_step(self, real):
        real = real[0] if isinstance(real, (tuple, list)) else real
        count = ops.shape(real)[0]
        ones, zeros = ops.ones((count, 1)), ops.zeros((count, 1))

        # 1) D : réelles -> 1, générées -> 0 (G figé).
        fake = self.generator(self.noise(count), training=True)
        real_logits = self.discriminator(real, training=True)
        fake_logits = self.discriminator(fake.detach(), training=True)
        loss_d = self.bce(ones, real_logits) + self.bce(zeros, fake_logits)
        self.apply(loss_d, self.discriminator, self.d_optimizer)

        # 2) G : loss non saturante -log D(G(z)).
        loss_g = self.bce(ones, self.discriminator(fake, training=True))
        self.apply(loss_g, self.generator, self.g_optimizer)

        self.trackers["loss_d"].update_state(loss_d)
        self.trackers["loss_g"].update_state(loss_g)
        self.trackers["d_real"].update_state(ops.sigmoid(real_logits))
        self.trackers["d_fake"].update_state(ops.sigmoid(fake_logits))
        return {name: tracker.result() for name, tracker in self.trackers.items()}


def detector_rate(images: np.ndarray, predictor: Predictor) -> dict[str, float]:
    """Part des images générées (dans [-1, 1]) que le champion classe « fake ».

    Elles passent par le même chemin que les données : agrandissement à la taille
    du modèle puis JPEG qualité 95.
    """
    pil_images = []
    for array in ((np.clip(images, -1, 1) + 1) * 127.5).astype(np.uint8):
        size = (predictor.image_size, predictor.image_size)
        buffer = io.BytesIO()
        Image.fromarray(array).resize(size, Image.Resampling.LANCZOS).save(
            buffer, "JPEG", quality=95
        )
        pil_images.append(Image.open(buffer))
    probabilities = []
    for start in range(0, len(pil_images), 64):
        probabilities.extend(predictor.predict_proba(pil_images[start : start + 64]))
    detected = sum(p >= predictor.threshold for p in probabilities)
    return {
        "generated_images": len(probabilities),
        "detected_as_fake": float(detected / len(probabilities)),
        "mean_probability_fake": float(sum(probabilities) / len(probabilities)),
    }


class SaveSamples(keras.callbacks.Callback):
    """Enregistre les images d'un bruit fixe à quelques époques."""

    def __init__(self, epochs: int) -> None:
        super().__init__()
        self.wanted = {1, 10, 50, epochs}
        self.fixed = np.random.standard_normal((64, 1, 1, NOISE)).astype("float32")

    def on_epoch_end(self, epoch, logs=None) -> None:
        if epoch + 1 in self.wanted:
            samples = self.model.generator.predict(self.fixed, verbose=0)
            save_grid((samples + 1) / 2, OUTPUT_DIR / f"dcgan_epoch_{epoch + 1:03d}.png")


def train(epochs: int) -> None:
    """Entraîne le DCGAN et enregistre les échantillons et les pertes."""
    setup()
    images, _ = load_images("train", 0)
    gan = DCGAN()
    gan.compile()
    history = gan.fit(
        images * 2 - 1, epochs=epochs, batch_size=128, verbose=2, callbacks=[SaveSamples(epochs)]
    )
    gan.generator.save_weights(WEIGHTS)
    curves = {key: [float(v) for v in values] for key, values in history.history.items()}
    write_json("dcgan", {"epochs": epochs, "history": curves})


def attack_detector(count: int = 2000) -> None:
    """Teste le champion sur des images produites par notre générateur."""
    setup()
    generator = build_generator()
    generator.load_weights(WEIGHTS)
    noise = np.random.standard_normal((count, 1, 1, NOISE)).astype("float32")
    images = generator.predict(noise, batch_size=256, verbose=0)
    predictor = Predictor("models/champion.onnx", "models/champion.json")
    write_json(
        "dcgan_detection",
        {
            "detector": predictor.model_name,
            "threshold": predictor.threshold,
            **detector_rate(images, predictor),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--attack-only", action="store_true", help="Teste seulement le détecteur")
    args = parser.parse_args()
    if not args.attack_only:
        train(args.epochs)
    attack_detector()
