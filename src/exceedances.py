import json

import numpy as np
import torch

import config
from src.datasets import ensure_available
from src.metrics import distance_correlation, distance_covariance_test, energy_distance, fit_vmf_mixture, sample_vmf_mixture
from src.models import normalise, radius
from src.pipeline import (
    RUN_OPTIONS,
    configure_run,
    dataset_models,
    dataset_settings,
    dataset_splits,
    fit_count,
    fit_path,
    load_trained,
    visible_cores,
    worker_count,
    worker_pool,
    write_block_summary,
)
from src.plot import (
    ambient_alignment,
    generation_panels,
    latent_angle_density_panels,
    latent_angle_panels,
    rewrap,
    wrap_gap,
)


def decode_latents(model, z, batch=config.DECODE_BATCH):
    with torch.no_grad():
        return torch.cat([model.decode(z[start : start + batch]) for start in range(0, len(z), batch)])


def latent_directions(model, x):
    with torch.no_grad():
        return normalise(model.encode(x)).numpy()


def within_sample_level(directions, repeats, max_points, generator):
    levels = []
    for _ in range(repeats):
        permutation = generator.permutation(len(directions))
        first_half, second_half = directions[permutation[: len(permutation) // 2]], directions[permutation[len(permutation) // 2 :]]
        levels.append(energy_distance(first_half, second_half, max_points, generator))
    return float(np.mean(levels))


def above_fitting_region(test_x, fitting_radius):
    return test_x[torch.tensor(np.where(radius(test_x).numpy() > fitting_radius)[0])]


def angular_law(fitting_directions, generation, key, generator):
    mixture = fit_vmf_mixture(fitting_directions, generation["mixture_components"], generation["mixture_iterations"], config.seed_for(*key, "vmf"))
    return lambda count: sample_vmf_mixture(mixture, count, generator)


def evaluate_generation(model, fitting_x, held_out_x, held_out_directions, test_x, generation, key, label, generator):
    max_points = generation["energy_max_points"]
    fitting_directions = latent_directions(model, fitting_x)
    level = within_sample_level(fitting_directions, generation["within_sample_repeats"], max_points, generator)
    draw = angular_law(fitting_directions, generation, key, generator)
    with torch.no_grad():
        test_codes = model.encode(test_x)
        z = model.encode(held_out_x)
    result = {
        "within_sample_level": level,
        "fit_check": energy_distance(draw(generation["fit_check_draws"]), fitting_directions, max_points, generator) / level,
        "independence": distance_covariance_test(radius(test_codes).numpy(), normalise(test_codes).numpy(), generation["independence_sample_size"],
                                                 generation["independence_permutations"], np.random.default_rng(config.seed_for(*key, "independence"))),
        "test_count": int(len(held_out_x)),
    }
    result["angular_reconstruction_error"] = energy_distance(normalise(decode_latents(model, z)).numpy(), held_out_directions, max_points, generator)

    def generation_error(directions):
        decoded = normalise(decode_latents(model, radius(z)[:, None] * torch.tensor(directions, dtype=torch.float32))).numpy()
        return energy_distance(decoded, held_out_directions, max_points, generator)

    repeats = generation["generation_repeats"]
    result["fitted_law_error"] = float(np.mean([generation_error(draw(len(z))) for _ in range(repeats)]))
    result["empirical_law_error"] = float(np.mean(
        [generation_error(fitting_directions[generator.choice(len(fitting_directions), size=len(z), replace=True)]) for _ in range(repeats)]))
    print(f"[{label}] fit check={result['fit_check']:.2f} independence p={result['independence']['p_value']:.3f} "
          f"distance correlation={result['independence']['distance_correlation']:.3f} fitted law={result['fitted_law_error']:.4f} "
          f"empirical law={result['empirical_law_error']:.4f} angular reconstruction={result['angular_reconstruction_error']:.4f}")
    return result


def generation_setting(name, smoke):
    run, _ = dataset_settings(name, smoke)
    train_x, validation_x, test_x = dataset_splits(name, smoke)
    all_x = torch.cat([train_x, validation_x, test_x])
    all_radii = radius(all_x).numpy()
    train_radii = radius(train_x).numpy()
    fitting_radius = float(np.quantile(train_radii, [config.GENERATION["fitting_quantile"]])[0])
    fitting_x = train_x[torch.tensor(np.where(train_radii <= fitting_radius)[0])]
    return run, train_x, all_x, all_radii, fitting_x, fitting_radius, test_x


def generation_fit(options, smoke, name, model_name, fit_index):
    configure_run(options, smoke)
    torch.set_num_threads(1)
    run, train_x, _, _, fitting_x, fitting_radius, test_x = generation_setting(name, smoke)
    held_out_x = above_fitting_region(test_x, fitting_radius)
    model_id = config.FIT_IDS[model_name]
    label = f"generation/{name}/{model_id}_seed{fit_index}"
    model = dataset_models(name, run, train_x.shape[1])[model_name]
    if not load_trained(model, fit_path(name, model_id, fit_index, smoke), train_x):
        print(f"[{label}] weights absent, skipped")
        return None
    result = evaluate_generation(model, fitting_x, held_out_x, normalise(held_out_x).numpy(), test_x,
                                 config.GENERATION, ("generation", name, model_id, fit_index), label,
                                 np.random.default_rng(config.seed_for("generation", name, model_id, fit_index)))
    with open(config.RESULTS_DIR / "generation" / f"{name}_{model_id}_seed{fit_index}.json", "w") as handle:
        json.dump(result, handle, indent=1)
    return result


def planar_angle(directions):
    return np.arctan2(directions[:, 1], directions[:, 0])


def curved_exceedance_figures(name, smoke):
    generation = config.GENERATION
    run, train_x, all_x, all_radii, fitting_x, fitting_radius, test_x = generation_setting(name, smoke)
    models = {}
    for model_name, model_id in config.MODEL_IDS.items():
        model = dataset_models(name, run, train_x.shape[1])[model_name]
        if load_trained(model, fit_path(name, model_id, 0, smoke), train_x):
            models[model_name] = model
    if not models:
        return
    generator = np.random.default_rng(config.seed_for("exceedance_figures", name))
    held_out = radius(test_x).numpy() > fitting_radius
    held_out_x = test_x[torch.tensor(np.where(held_out)[0])]
    ambient_fitting_angle = planar_angle(normalise(fitting_x).numpy())
    ambient_held_out_angle = planar_angle(normalise(held_out_x).numpy())
    gap = wrap_gap(np.concatenate([ambient_fitting_angle, ambient_held_out_angle]))
    generated = {}
    fitting_angle = {"Ambient angle": rewrap(ambient_fitting_angle - gap)}
    fitted_angle = {}
    held_out_angle = {"Ambient angle": rewrap(ambient_held_out_angle - gap)}
    for model_name, model in models.items():
        fitting_directions = latent_directions(model, fitting_x)
        draw = angular_law(fitting_directions, generation, ("exceedance_figures", name, config.MODEL_IDS[model_name]), generator)
        with torch.no_grad():
            z = model.encode(test_x)
        drawn = torch.tensor(draw(len(z)), dtype=torch.float32)
        generated[model_name] = decode_latents(model, radius(z)[:, None] * drawn).numpy()
        held_out_directions = latent_directions(model, held_out_x)
        align = ambient_alignment(np.concatenate([ambient_fitting_angle, ambient_held_out_angle]),
                                  planar_angle(np.concatenate([fitting_directions, held_out_directions])))
        fitting_angle[model_name] = rewrap(align(planar_angle(fitting_directions)) - gap)
        fitted_angle[model_name] = rewrap(align(planar_angle(drawn.numpy())) - gap)
        held_out_angle[model_name] = rewrap(align(planar_angle(held_out_directions)) - gap)
    generation_panels(test_x.numpy()[held_out], {model_name: fields[held_out] for model_name, fields in generated.items()}, f"{name}_generation")
    latent_angle_density_panels(fitting_angle, fitted_angle, held_out_angle, f"{name}_latent_angle_density")
    rows = generator.choice(len(all_x), size=min(len(all_x), generation["figure_points"]), replace=False)
    sample = all_x[torch.tensor(rows)]
    true_angle = planar_angle(normalise(sample).numpy())
    angles = {model_name: planar_angle(latent_directions(model, sample)) for model_name, model in models.items()}
    latent_angle_panels(all_radii[rows], true_angle, angles, sample[:, 0].numpy() > 0, fitting_radius, f"{name}_latent_angle")


def run_threshold_sweep(smoke):
    sweep = config.THRESHOLD_SWEEP
    name = sweep["dataset"]
    if not ensure_available(name):
        return
    run, train_x, all_x, all_radii, _, _, _ = generation_setting(name, smoke)
    parent_radii = torch.cat([radius(split) for split in dataset_splits(config.base_name(name), smoke)]).numpy()
    base_threshold = float(np.quantile(parent_radii, config.threshold_quantile(name)))
    generator = np.random.default_rng(config.seed_for("threshold_sweep"))
    spaces = {"ambient": [(all_radii, normalise(all_x).numpy())]}
    for model_name, model_id in config.MODEL_IDS.items():
        for fit_index in range(1 if model_name == "PCA" else fit_count(name, smoke)):
            model = dataset_models(name, run, train_x.shape[1])[model_name]
            if load_trained(model, fit_path(name, model_id, fit_index, smoke), train_x):
                with torch.no_grad():
                    codes = model.encode(all_x)
                spaces.setdefault(model_name, []).append((radius(codes).numpy(), normalise(codes).numpy()))
    summary = {}
    for level_quantile in sweep["levels"]:
        level = float(np.quantile(all_radii, level_quantile)) if level_quantile > 0 else 0.0
        above = all_radii > level
        if above.sum() < sweep["minimum_exceedances"]:
            continue
        row = {"quantile": float(np.mean(parent_radii <= base_threshold + level)), "n": int(above.sum())}
        for space, fits in spaces.items():
            values = [distance_correlation(radii[above], directions[above], config.GENERATION["independence_sample_size"], generator)
                      for radii, directions in fits]
            row[space] = float(np.mean(values))
        summary[f"{level_quantile:g}"] = row
        print(f"[threshold sweep] quantile {row['quantile']:.2f}, {row['n']} exceedances: "
              + ", ".join(f"{space} {row[space]:.3f}" for space in spaces), flush=True)
    write_block_summary("threshold_sweep", summary)


def evaluate_exceedance_set(name, smoke):
    generation = config.GENERATION
    block_dir = config.RESULTS_DIR / "generation"
    block_dir.mkdir(parents=True, exist_ok=True)
    if not ensure_available(name):
        return None
    _, _, _, _, fitting_x, fitting_radius, test_x = generation_setting(name, smoke)
    held_out_x = above_fitting_region(test_x, fitting_radius)
    generator = np.random.default_rng(config.seed_for("generation", name))
    ambient = {
        "fitting_radius": fitting_radius,
        "ambient_generation_error": energy_distance(normalise(fitting_x).numpy(), normalise(held_out_x).numpy(),
                                                    min(len(held_out_x), generation["energy_max_points"]), generator),
        "independence": distance_covariance_test(
            radius(test_x).numpy(), normalise(test_x).numpy(), generation["independence_sample_size"], generation["independence_permutations"],
            np.random.default_rng(config.seed_for("generation", name, "independence"))),
    }
    jobs = [(model_name, fit_index) for model_name in config.FIT_IDS for fit_index in range(1 if model_name == "PCA" else fit_count(name, smoke))]
    pending = [(model_name, fit_index) for model_name, fit_index in jobs
               if not (block_dir / f"{name}_{config.FIT_IDS[model_name]}_seed{fit_index}.json").exists()]
    if pending:
        workers = min(len(pending), worker_count())
        print(f"[generation/{name}] {len(pending)} evaluations on {workers} workers, {visible_cores()} cores visible", flush=True)
        with worker_pool(workers) as pool:
            list(pool.map(generation_fit, [dict(RUN_OPTIONS)] * len(pending), [smoke] * len(pending), [name] * len(pending),
                          [model_name for model_name, _ in pending], [fit_index for _, fit_index in pending]))
    if config.base_name(name) in config.SYNTHETIC_DATASETS:
        curved_exceedance_figures(name, smoke)
    return ambient
