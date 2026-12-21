import sys

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import config


def radius(x):
    return torch.linalg.norm(x, dim=-1)


def normalise(x):
    return x / radius(x).clamp_min(config.SHELL_FLOOR)[..., None]


def absolute_on_columns(output, columns):
    if columns is None:
        return output
    result = output.clone()
    result[..., columns] = output[..., columns].abs()
    return result


def multilayer_perceptron(input_dimension, output_dimension, hidden_width, hidden_layers):
    layers = [nn.Linear(input_dimension, hidden_width), nn.ReLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden_width, hidden_width), nn.ReLU()]
    layers.append(nn.Linear(hidden_width, output_dimension))
    return nn.Sequential(*layers)


class HomogeneousAE(nn.Module):
    def __init__(self, ambient_dimension, latent_dimension, hidden_width, hidden_layers, nonnegative_columns=None):
        super().__init__()
        self.encoder_network = multilayer_perceptron(ambient_dimension, latent_dimension, hidden_width, hidden_layers)
        self.decoder_network = multilayer_perceptron(latent_dimension, ambient_dimension, hidden_width, hidden_layers)
        self.correction_network = multilayer_perceptron(latent_dimension + 1, ambient_dimension, hidden_width, hidden_layers)
        self.nonnegative_columns = nonnegative_columns

    def encode(self, x):
        return radius(x)[:, None] * normalise(self.encoder_network(normalise(x)))

    def correction(self, latent_direction, squashed_radius):
        at_radius = torch.cat([latent_direction, squashed_radius[:, None]], dim=1)
        at_infinity = torch.cat([latent_direction, torch.zeros_like(squashed_radius)[:, None]], dim=1)
        return self.correction_network(at_radius) - self.correction_network(at_infinity)

    def decode_unnormalised(self, z):
        latent_direction = normalise(z)
        leading = self.decoder_network(latent_direction)
        delta = self.correction(latent_direction, 1.0 / (1.0 + radius(z)))
        return absolute_on_columns(leading + delta, self.nonnegative_columns)

    def decode(self, z):
        return radius(z)[:, None] * normalise(self.decode_unnormalised(z))

    def forward(self, x):
        z = self.encode(x)
        unnormalised = self.decode_unnormalised(z)
        return {"z": z, "x_hat": radius(z)[:, None] * normalise(unnormalised), "unnormalised": unnormalised}


class StandardAE(nn.Module):
    def __init__(self, ambient_dimension, latent_dimension, hidden_width, hidden_layers, nonnegative_columns=None):
        super().__init__()
        self.encoder_network = multilayer_perceptron(ambient_dimension, latent_dimension, hidden_width, hidden_layers)
        self.decoder_network = multilayer_perceptron(latent_dimension, ambient_dimension, hidden_width, hidden_layers)
        self.nonnegative_columns = nonnegative_columns

    def encode(self, x):
        return self.encoder_network(x)

    def decode(self, z):
        return absolute_on_columns(self.decoder_network(z), self.nonnegative_columns)

    def forward(self, x):
        z = self.encode(x)
        return {"z": z, "x_hat": self.decode(z)}


class PenaltyAE(StandardAE):
    pass


class RadiusAE(StandardAE):
    def encode(self, x):
        return radius(x)[:, None] * normalise(self.encoder_network(x))

    def decode(self, z):
        return radius(z)[:, None] * normalise(absolute_on_columns(self.decoder_network(z), self.nonnegative_columns))


class UncorrectedHomogeneousAE(StandardAE):
    def encode(self, x):
        return radius(x)[:, None] * normalise(self.encoder_network(normalise(x)))

    def decode(self, z):
        return radius(z)[:, None] * normalise(absolute_on_columns(self.decoder_network(normalise(z)), self.nonnegative_columns))


class PCA:
    # Uncentred, so that the map is linear and magnitude is measured from the origin.
    def __init__(self, latent_dimension):
        self.latent_dimension = latent_dimension
        self.components = None

    def fit(self, x):
        left, _, right = np.linalg.svd(x.numpy(), full_matrices=False)
        signs = np.sign(left[np.argmax(np.abs(left), axis=0), np.arange(left.shape[1])])
        self.components = (right * signs[:, None])[: self.latent_dimension]
        return self

    def encode(self, x):
        return torch.tensor(x.numpy() @ self.components.T, dtype=torch.float32)

    def decode(self, z):
        return torch.tensor(z.numpy() @ self.components, dtype=torch.float32)

    def __call__(self, x):
        z = self.encode(x)
        return {"z": z, "x_hat": self.decode(z)}


def matched_hidden_width(target_parameters, ambient_dimension, latent_dimension, hidden_layers):
    # Parameter count of StandardAE as a quadratic in the width.
    quadratic = 2 * (hidden_layers - 1)
    linear = (2 * ambient_dimension) + (2 * latent_dimension) + (2 * hidden_layers)
    constant = ambient_dimension + latent_dimension - target_parameters
    if quadratic == 0:
        return max(1, round(-constant / linear))
    return max(1, round((-linear + (((linear**2) - (4 * quadratic * constant)) ** 0.5)) / (2 * quadratic)))


def build_models(ambient_dimension, latent_dimension, hidden_width, hidden_layers, nonnegative_columns=None):
    homogeneous = HomogeneousAE(ambient_dimension, latent_dimension, hidden_width, hidden_layers, nonnegative_columns)
    parameter_count = sum(parameter.numel() for parameter in homogeneous.parameters())
    matched_width = matched_hidden_width(parameter_count, ambient_dimension, latent_dimension, hidden_layers)
    return {
        "HAE": homogeneous,
        "AE + penalty": PenaltyAE(ambient_dimension, latent_dimension, matched_width, hidden_layers, nonnegative_columns),
        "AE": StandardAE(ambient_dimension, latent_dimension, matched_width, hidden_layers, nonnegative_columns),
        "PCA": PCA(latent_dimension),
        "AE + radius": RadiusAE(ambient_dimension, latent_dimension, matched_width, hidden_layers, nonnegative_columns),
        "HAE without correction": UncorrectedHomogeneousAE(ambient_dimension, latent_dimension, matched_width, hidden_layers, nonnegative_columns),
    }


def run_epoch(model, data, optimiser, penalty_coefficient, batch_size, training):
    model.train(training)
    losses = []
    with torch.set_grad_enabled(training):
        order = torch.randperm(len(data)) if training else torch.arange(len(data))
        for start in range(0, len(data), batch_size):
            batch = data[order[start : start + batch_size]]
            if training:
                optimiser.zero_grad(set_to_none=True)
            outputs = model(batch)
            loss = torch.mean((batch - outputs["x_hat"]) ** 2)
            if penalty_coefficient:
                loss = loss + (penalty_coefficient * torch.mean((radius(outputs["z"]) - radius(batch)) ** 2))
            if training:
                loss.backward()
                optimiser.step()
            losses.append(loss.detach())
    return float(torch.stack(losses).mean())


def fit(model, training_data, validation_data, settings, label):
    if isinstance(model, PCA):
        return model.fit(training_data)
    torch.manual_seed(config.seed_for("fit", label))
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    penalty_coefficient = settings["penalty_coefficient"] if isinstance(model, PenaltyAE) else 0.0
    best_validation = float("inf")
    best_state = None
    epochs_without_improvement = 0
    progress = tqdm(range(1, settings["epochs"] + 1), desc=label, leave=False, disable=not sys.stderr.isatty())
    for epoch in progress:
        run_epoch(model, training_data, optimiser, penalty_coefficient, settings["batch_size"], True)
        validation_loss = run_epoch(model, validation_data, optimiser, penalty_coefficient, settings["batch_size"], False)
        progress.set_postfix(validation=f"{validation_loss:.2e}")
        if validation_loss < best_validation:
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_validation, epochs_without_improvement = validation_loss, 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= settings["patience"]:
            break
    ended_on_cap = epoch >= settings["epochs"] and epochs_without_improvement < settings["patience"]
    if ended_on_cap:
        print(f"[{label}] warning: stopped on the epoch cap while still improving", file=sys.stderr, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.training_summary = {"end_epoch": epoch, "ended_on_cap": ended_on_cap}
    return model
