"""Expériences génératives du cours de deep learning : autoencodeur, VAE et DCGAN.

Écrites en Keras 3, avec PyTorch comme moteur (TensorFlow n'utilise pas le GPU
sous Windows natif). La variable doit être posée avant le premier ``import keras``.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")
