import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import ive
from scipy.stats import spearmanr

from config import (
    EQUIVARIANCE_SAMPLE_SIZE,
    EQUIVARIANCE_SCALE,
    HILL_K_FRACTION,
    NUMERICAL_FLOOR,
    VMF_CONCENTRATION_CLIP,
    VMF_INITIAL_CONCENTRATION,
    VMF_RESULTANT_LENGTH_CLIP,
    seed_for,
)
from src.models import HomogeneousAE, normalise, radius


def log_vmf_constant(dimension, concentrations):
    order = (dimension / 2.0) - 1.0
    return (
        (order * np.log(np.maximum(concentrations, NUMERICAL_FLOOR)))
        - ((dimension / 2.0) * np.log(2.0 * np.pi))
        - (np.log(ive(order, concentrations)) + concentrations)
    )


def fit_vmf_mixture(directions, component_count, iterations, seed):
    generator = np.random.default_rng(seed)
    count, dimension = directions.shape
    means = directions[generator.choice(count, size=component_count, replace=False)].copy()
    concentrations = np.full(component_count, VMF_INITIAL_CONCENTRATION)
    weights = np.full(component_count, 1.0 / component_count)
    for _ in range(iterations):
        logits = directions @ (means * concentrations[:, None]).T + np.log(weights) + log_vmf_constant(dimension, concentrations)
        logits -= logits.max(axis=1, keepdims=True)
        responsibilities = np.exp(logits)
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
        counts = responsibilities.sum(axis=0)
        weights = counts / count
        weighted_sums = responsibilities.T @ directions
        norms = np.linalg.norm(weighted_sums, axis=1)
        means = weighted_sums / np.maximum(norms, NUMERICAL_FLOOR)[:, None]
        mean_resultant_length = np.clip(norms / np.maximum(counts, NUMERICAL_FLOOR), *VMF_RESULTANT_LENGTH_CLIP)
        concentrations = np.clip(
            (mean_resultant_length * (dimension - (mean_resultant_length**2))) / (1.0 - (mean_resultant_length**2)), *VMF_CONCENTRATION_CLIP
        )
    return {"means": means, "concentrations": concentrations, "weights": weights}


def sample_vmf_mixture(mixture, count, generator):
    # Wood's rejection sampler for each von Mises-Fisher component.
    means, concentrations, weights = mixture["means"], mixture["concentrations"], mixture["weights"]
    dimension = means.shape[1]
    components = generator.choice(len(weights), size=count, p=weights / weights.sum())
    draws = np.empty((count, dimension))
    for component in np.unique(components):
        rows = np.where(components == component)[0]
        mean_direction, concentration = means[component], concentrations[component]
        b = ((-2.0 * concentration) + np.sqrt((4.0 * (concentration**2)) + ((dimension - 1.0) ** 2))) / (dimension - 1.0)
        x0 = (1.0 - b) / (1.0 + b)
        c = (concentration * x0) + ((dimension - 1.0) * np.log(1.0 - (x0**2)))
        cosines = np.empty(rows.size)
        for position in range(rows.size):
            while True:
                beta_draw = generator.beta((dimension - 1.0) / 2.0, (dimension - 1.0) / 2.0)
                cosine = (1.0 - ((1.0 + b) * beta_draw)) / (1.0 - ((1.0 - b) * beta_draw))
                if ((concentration * cosine) + ((dimension - 1.0) * np.log(1.0 - (x0 * cosine))) - c) >= np.log(generator.uniform()):
                    cosines[position] = cosine
                    break
        tangent = generator.standard_normal((rows.size, dimension))
        tangent -= (tangent @ mean_direction)[:, None] * mean_direction
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), NUMERICAL_FLOOR)
        draws[rows] = cosines[:, None] * mean_direction + np.sqrt(np.maximum(1.0 - cosines**2, 0.0))[:, None] * tangent
    return draws


def double_centred(distances):
    return distances - distances.mean(axis=0, keepdims=True) - distances.mean(axis=1, keepdims=True) + distances.mean()


def distance_parts(radii, directions, sample_size, generator):
    rows = generator.choice(len(radii), size=min(len(radii), sample_size), replace=False)
    radii = np.asarray(radii, dtype=np.float64)[rows]
    radius_part = double_centred(np.abs(radii[:, None] - radii[None, :]))
    direction_part = double_centred(cdist(directions[rows], directions[rows]))
    covariance = float(np.mean(radius_part * direction_part))
    correlation = float(np.sqrt(max(covariance / np.sqrt(np.mean(radius_part**2) * np.mean(direction_part**2)), 0.0)))
    return radius_part, direction_part, covariance, correlation


def distance_correlation(radii, directions, sample_size, generator):
    return distance_parts(radii, directions, sample_size, generator)[3]


def distance_covariance_test(radii, directions, sample_size, permutations, generator):
    radius_part, direction_part, covariance, correlation = distance_parts(radii, directions, sample_size, generator)
    at_least_as_large = sum(
        float(np.mean(radius_part[np.ix_(order, order)] * direction_part)) >= covariance
        for order in (generator.permutation(len(radius_part)) for _ in range(permutations))
    )
    return {"distance_correlation": correlation, "p_value": (at_least_as_large + 1) / (permutations + 1)}


def energy_distance(first, second, max_points, generator):
    first = first[generator.choice(len(first), size=min(len(first), max_points), replace=False)]
    second = second[generator.choice(len(second), size=min(len(second), max_points), replace=False)]
    return float(2.0 * cdist(first, second).mean() - cdist(first, first).mean() - cdist(second, second).mean())


def hill_curve(radii):
    radii = np.sort(radii[radii > 0])[::-1]
    k = np.arange(2, radii.size)
    log_radii = np.log(radii)
    alpha_hat = 1.0 / (np.cumsum(log_radii)[k - 1] / k - log_radii[k])
    return k, alpha_hat


def hill_estimate(radii):
    radii = np.sort(radii[radii > 0])[::-1]
    count = radii.size
    k = min(int(np.floor(HILL_K_FRACTION * count)), count - 1)
    alpha = 1.0 / float(np.mean(np.log(radii[:k])) - np.log(radii[k]))
    return {"alpha": alpha, "k": k, "n": count}


@torch.no_grad()
def equivariance_error(model, x_test):
    generator = np.random.default_rng(seed_for("equivariance"))
    rows = generator.choice(len(x_test), size=min(len(x_test), EQUIVARIANCE_SAMPLE_SIZE), replace=False)
    x = x_test[torch.tensor(rows)]
    encoded = model.encode(x)
    encoded_norm = torch.linalg.norm(encoded, dim=1).clamp_min(NUMERICAL_FLOOR)
    scaled = model.encode(EQUIVARIANCE_SCALE * x)
    return float(torch.mean(torch.linalg.norm(scaled - EQUIVARIANCE_SCALE * encoded, dim=1) / (EQUIVARIANCE_SCALE * encoded_norm)))


@torch.no_grad()
def normalisation_margins(model, x_test):
    encoder_norms = radius(model.encoder_network(normalise(x_test)))
    decoder_norms = radius(model(x_test)["unnormalised"])
    return {"min_encoder_norm": float(encoder_norms.min()), "min_decoder_norm": float(decoder_norms.min())}


@torch.no_grad()
def evaluate(model, x_test):
    outputs = model(x_test)
    x = x_test.numpy()
    x_hat = outputs["x_hat"].numpy()
    ambient = radius(x_test).numpy()
    latent = radius(outputs["z"]).numpy()
    ambient_hill = hill_estimate(ambient)
    latent_hill = hill_estimate(latent)
    result = {
        "reconstruction_rmse": float(np.sqrt(float(np.mean((x - x_hat) ** 2)))),
        "mean_radial_error": float(np.mean(np.abs(ambient - latent))),
        "rank_correlation": float(spearmanr(ambient, latent).statistic),
        "hill_ambient": ambient_hill,
        "hill_latent": latent_hill,
        "hill_difference": abs(latent_hill["alpha"] - ambient_hill["alpha"]),
        "equivariance_error": equivariance_error(model, x_test),
    }
    if isinstance(model, HomogeneousAE):
        result["normalisation_margins"] = normalisation_margins(model, x_test)
    arrays = {"ambient_radii": ambient, "latent_radii": latent, "x_hat": x_hat, "z": outputs["z"].numpy()}
    return result, arrays


def aggregate(per_fit, keys):
    return {key: float(np.mean([fit[key] for fit in per_fit])) for key in keys}
