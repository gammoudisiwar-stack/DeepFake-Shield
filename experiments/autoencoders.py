"""Autoencodeur convolutionnel et VAE en Keras, entraînés sur des visages réels.

Détection d'anomalies : une image mal reconstruite est signalée comme fake.

Usage :
    python -m experiments.autoencoders --model ae
    python -m experiments.autoencoders --model vae
"""

from __future__ import annotations

import argparse

import keras
import numpy as np
from keras import layers, ops

from experiments.common import (
    OUTPUT_DIR,
    SIZE,
    WEIGHTS_DIR,
    anomaly_report,
    load_images,
    save_grid,
    setup,
    write_json,
)

LATENT = 256


class Sampling(layers.Layer):
    """Reparameterization trick z = μ + σ ⊙ ε, avec la KL ajoutée à la loss."""

    def __init__(self, beta: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.beta = beta
        self.seed_generator = keras.random.SeedGenerator(42)

    def call(self, inputs, training=False):
        mu, log_var = inputs
        divergence = 0.5 * ops.sum(ops.square(mu) + ops.exp(log_var) - log_var - 1, axis=1)
        self.add_loss(self.beta * ops.mean(divergence))
        if not training:
            return mu
        epsilon = keras.random.normal(ops.shape(mu), seed=self.seed_generator)
        return mu + ops.exp(0.5 * log_var) * epsilon


def build_encoder(variational: bool) -> keras.Model:
    """Quatre convolutions stride 2 (64 → 4), puis le code z (ou μ et log σ²)."""
    inputs = keras.Input(shape=(SIZE, SIZE, 3))
    x = inputs
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 4, strides=2, padding="same")(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    x = layers.Flatten()(x)
    if variational:
        outputs = [layers.Dense(LATENT, name="mu")(x), layers.Dense(LATENT, name="log_var")(x)]
    else:
        outputs = layers.Dense(LATENT, name="z")(x)
    return keras.Model(inputs, outputs, name="encoder")


def build_decoder() -> keras.Model:
    """Miroir de l'encodeur avec des Conv2DTranspose ; sortie sigmoïde dans [0, 1]."""
    inputs = keras.Input(shape=(LATENT,))
    x = layers.Dense(4 * 4 * 256)(inputs)
    x = layers.Reshape((4, 4, 256))(x)
    for filters in (128, 64, 32):
        x = layers.Conv2DTranspose(filters, 4, strides=2, padding="same")(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    outputs = layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="decoder")


def sum_squared_error(y_true, y_pred):
    """Reconstruction du VAE : somme des erreurs quadratiques de chaque image."""
    return ops.sum(ops.square(y_true - y_pred), axis=(1, 2, 3))


def build_model(variational: bool) -> tuple[keras.Model, keras.Model, keras.Model]:
    """Renvoie (modèle complet compilé, encodeur, décodeur)."""
    encoder, decoder = build_encoder(variational), build_decoder()
    inputs = keras.Input(shape=(SIZE, SIZE, 3))
    code = encoder(inputs)
    if variational:
        code = Sampling()(code)
    model = keras.Model(inputs, decoder(code))
    loss = sum_squared_error if variational else "mse"
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss)
    return model, encoder, decoder


def reconstruction_error(model: keras.Model, images: np.ndarray) -> np.ndarray:
    """Erreur quadratique moyenne de chaque image (score d'anomalie)."""
    rebuilt = model.predict(images, batch_size=256, verbose=0)
    return ((rebuilt - images) ** 2).mean(axis=(1, 2, 3))


def train(variational: bool, epochs: int) -> None:
    """Entraîne l'AE ou le VAE, l'évalue et enregistre les figures."""
    name = "vae" if variational else "ae"
    setup()
    images, _ = load_images("train", 0)
    valid, _ = load_images("valid", 0)
    model, encoder, decoder = build_model(variational)
    # L'entrée est sa propre cible : x apparaît deux fois.
    history = model.fit(
        images, images, validation_data=(valid, valid), epochs=epochs, batch_size=128, verbose=2
    )
    model.save_weights(WEIGHTS_DIR / f"{name}.weights.h5")

    test, labels = load_images("test")
    real, fake = test[labels == 0][:8], test[labels == 1][:8]
    rebuilt = [model.predict(part, verbose=0) for part in (real, fake)]
    # Lignes : réelles, leurs reconstructions, fakes, leurs reconstructions.
    rows = np.concatenate([real, rebuilt[0], fake, rebuilt[1]])
    save_grid(rows, OUTPUT_DIR / f"{name}_reconstructions.png")
    if variational:
        noise = np.random.standard_normal((32, LATENT)).astype("float32")
        save_grid(decoder.predict(noise, verbose=0), OUTPUT_DIR / "vae_generated.png")
        mu = encoder.predict(real, verbose=0)[0]
        steps = np.linspace(0, 1, 8, dtype="float32")[:, None]
        codes = np.concatenate([(1 - steps) * mu[a] + steps * mu[a + 1] for a in (0, 2, 4)])
        save_grid(decoder.predict(codes, verbose=0), OUTPUT_DIR / "vae_interpolation.png")

    report = anomaly_report(lambda data: reconstruction_error(model, data))
    curves = {key: [float(v) for v in values] for key, values in history.history.items()}
    write_json(name, {"epochs": epochs, "latent": LATENT, **report, "history": curves})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["ae", "vae"], required=True)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    train(args.model == "vae", args.epochs)
