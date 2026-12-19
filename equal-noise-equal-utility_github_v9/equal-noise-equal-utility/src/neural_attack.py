#!/usr/bin/env python3
"""Neural (MLP) re-identification attacker used in Section VIII / Table IV."""
from sklearn.neural_network import MLPClassifier

SEED = 42


def mlp():
    return MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                         max_iter=300, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                         random_state=SEED)
