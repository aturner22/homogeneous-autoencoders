import numpy as np
import torch

import config
from src.datasets import surface_splits
from src.metrics import aggregate
from src.models import build_models, normalise, radius
from src.pipeline import (
    RUN_OPTIONS,
    configure_run,
    load_trained,
    train_and_evaluate,
    training_settings,
    worker_count,
    worker_pool,
    write_block_summary,
)
from src.plot import (
    architecture_thumbnails,
    box_limits,
    colour_range,
    curved_3d,
    decoder_correction_schematic,
    decoder_limit_panel,
    radius_hill_panel,
    surface_radii_figure,
)

NAME = "curved"


def curved_surface(smoke):
    surface = dict(config.CURVED)
    if smoke:
        surface.update({key: config.SMOKE[key] for key in ("train_size", "validation_size", "test_size", "hidden_width", "hidden_layers", "seed_count")})
    return surface


def curved_training(smoke):
    settings = training_settings(config.TRAIN_CURVED)
    if smoke:
        settings.update({key: config.SMOKE[key] for key in ("epochs", "patience")})
    return settings


def curved_models(surface):
    return build_models(surface["ambient_dimension"], surface["latent_dimension"], surface["hidden_width"], surface["hidden_layers"])


def decoder_limit_diagnostics(surface):
    limit = config.DECODER_LIMIT
    angles = np.linspace(-np.pi, np.pi, limit["angle_count"], endpoint=False)
    latent_direction = torch.tensor(np.stack([np.cos(angles), np.sin(angles)], axis=1), dtype=torch.float32)
    train_radii = radius(surface_splits(surface, config.seed_for(NAME, 0))[0]).numpy()
    data_range = (float(train_radii.min()), float(train_radii.max()))
    radius_grid = np.geomspace(data_range[0], limit["radius_extension"] * data_range[1], limit["radius_count"])
    squashed = torch.tensor(1.0 / (1.0 + radius_grid), dtype=torch.float32).repeat_interleave(len(latent_direction))
    curves = []
    for seed_index in range(surface["seed_count"]):
        model = curved_models(surface)["HAE"]
        if not load_trained(model, config.RESULTS_DIR / NAME / f"hae_seed{seed_index}.pt", None):
            continue
        with torch.no_grad():
            leading = model.decoder_network(latent_direction)
            corrected = normalise(leading.repeat(len(radius_grid), 1) + model.correction(latent_direction.repeat(len(radius_grid), 1), squashed))
            displacement = (corrected.view(len(radius_grid), len(latent_direction), -1) - normalise(leading)[None]).norm(dim=2)
            curves.append(displacement.max(dim=1).values.numpy())
    return radius_grid, curves, data_range


def train_curved_models(surface, smoke):
    settings = curved_training(smoke)
    per_seed, first_seed = {}, {}
    for seed_index in range(surface["seed_count"]):
        seed = config.seed_for(NAME, seed_index)
        torch.manual_seed(seed)
        train_x, validation_x, test_x = surface_splits(surface, seed)
        for model_name, model in curved_models(surface).items():
            result, arrays = train_and_evaluate(NAME, f"{config.FIT_IDS[model_name]}_seed{seed_index}", model, train_x, validation_x, test_x, settings)
            if result is None:
                continue
            per_seed.setdefault(model_name, {})[seed_index] = result
            if seed_index == 0 and arrays is not None:
                first_seed[model_name] = arrays
        if seed_index == 0:
            first_seed["test_x"] = test_x.numpy()
    return per_seed, first_seed


def draw_curved_figures(surface, trained):
    _, first_seed = trained
    test_x = first_seed["test_x"]
    if not all(model_name in first_seed for model_name in config.MODEL_IDS):
        return
    test_radii = np.linalg.norm(test_x, axis=1)
    colour_min, colour_max = colour_range(test_radii)
    limits = box_limits(test_x)
    curved_3d(test_x, test_radii, f"{NAME}_truth", colour_min, colour_max, colourbar=True, limits=limits)
    for model_name, model_id in config.MODEL_IDS.items():
        curved_3d(first_seed[model_name]["x_hat"], test_radii, f"{NAME}_{model_id}", colour_min, colour_max, colourbar=False, limits=limits)
    radii_pairs = {model_name: (first_seed[model_name]["ambient_radii"], first_seed[model_name]["latent_radii"]) for model_name in config.MODEL_IDS}
    radius_hill_panel(radii_pairs, test_radii, f"{NAME}_diagnostics", log_radius=False)
    surface_radii_figure(test_x, radii_pairs, f"{NAME}_surface_radii")
    architecture_thumbnails(test_x, first_seed["HAE"]["z"], first_seed["HAE"]["x_hat"], colour_min, colour_max)
    decoder_limit_panel(*decoder_limit_diagnostics(surface), f"{NAME}_decoder_limit")
    decoder_correction_schematic(surface, test_x, f"{NAME}_decoder_correction")


def summarise_curved(trained):
    per_seed, _ = trained
    if not per_seed:
        return
    write_block_summary(NAME, {model_name: aggregate(list(results.values()), config.SUMMARY_KEYS) for model_name, results in per_seed.items()})


def penalty_grid_fit(options, smoke, coefficient):
    configure_run(options, smoke)
    torch.set_num_threads(1)
    surface = curved_surface(smoke)
    settings = curved_training(smoke)
    seed = config.seed_for("penalty_grid")
    torch.manual_seed(seed)
    train_x, validation_x, test_x = surface_splits(surface, seed)
    model = curved_models(surface)["AE + penalty"]
    result, _ = train_and_evaluate(
        "penalty_grid", f"coefficient_{coefficient}", model, train_x, validation_x, test_x, {**settings, "penalty_coefficient": coefficient}
    )
    if result is None:
        return None
    return {key: result[key] for key in ("reconstruction_rmse", "mean_radial_error")}


def run_penalty_grid(smoke):
    coefficients = (config.TRAIN["penalty_coefficient"],) if smoke else config.PENALTY_GRID
    with worker_pool(min(len(coefficients), worker_count())) as pool:
        results = list(pool.map(penalty_grid_fit, [dict(RUN_OPTIONS)] * len(coefficients), [smoke] * len(coefficients), coefficients))
    write_block_summary("penalty_grid", {str(coefficient): result for coefficient, result in zip(coefficients, results) if result is not None})
