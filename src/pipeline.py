import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import config
from src.datasets import ensure_available, load_grid, load_splits, nonnegative_columns
from src.metrics import aggregate, evaluate
from src.models import build_models, fit
from src.plot import field_row, radius_hill_panel

RUN_OPTIONS = dict(evaluate_only=False, workers=0)


def training_settings(*overrides):
    settings = dict(config.TRAIN)
    for override in overrides:
        settings.update(override)
    return settings


def visible_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def worker_count():
    return RUN_OPTIONS["workers"] or visible_cores()


def worker_pool(count):
    return ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn"))


def train_and_evaluate(block, run_name, model, train_x, validation_x, test_x, settings):
    block_dir = config.RESULTS_DIR / block
    block_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = block_dir / f"{run_name}.json"
    arrays_path = block_dir / f"{run_name}.npz"
    if metrics_path.exists():
        with open(metrics_path) as handle:
            result = json.load(handle)
        arrays = dict(np.load(arrays_path)) if arrays_path.exists() else None
        print(f"[{block}/{run_name}] cached")
        return result, arrays
    if RUN_OPTIONS["evaluate_only"]:
        print(f"[{block}/{run_name}] fit absent, skipped")
        return None, None
    fit(model, train_x, validation_x, settings, label=f"{block}/{run_name}")
    result, arrays = evaluate(model, test_x)
    if hasattr(model, "training_summary"):
        result["training"] = model.training_summary
    if hasattr(model, "state_dict"):
        torch.save(model.state_dict(), block_dir / f"{run_name}.pt")
    with open(metrics_path, "w") as handle:
        json.dump(result, handle, indent=1)
    np.savez(arrays_path, **arrays)
    print(f"[{block}/{run_name}] rmse={result['reconstruction_rmse']:.4f} rank={result['rank_correlation']:.4f}")
    return result, arrays


def write_block_summary(block, summary):
    with open(config.RESULTS_DIR / f"{block}.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"[{block}] summary written")


def load_trained(model, weights_path, fit_data):
    if hasattr(model, "state_dict"):
        if not weights_path.exists():
            return False
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
        model.eval()
    else:
        model.fit(fit_data)
    return True


def dataset_settings(name, smoke):
    run = dict(config.RUNS[name])
    settings = training_settings()
    if smoke:
        settings.update({key: config.SMOKE[key] for key in ("epochs", "patience")})
    return run, settings


def fit_count(name, smoke):
    return 1 if smoke else config.RUNS[name]["fits"]


def fit_name(name, model_id, fit_index, smoke):
    return f"{model_id}_seed{fit_index}" if fit_count(name, smoke) > 1 else model_id


def dataset_models(name, run, ambient_dimension):
    return build_models(ambient_dimension, run["latent_dimension"], run["hidden_width"],
                     run.get("hidden_layers", config.DEFAULT_HIDDEN_LAYERS), nonnegative_columns=nonnegative_columns(name))


def dataset_splits(name, smoke):
    splits = load_splits(name)
    if smoke:
        splits = tuple(split[: config.SMOKE["sample_size"]] for split in splits)
    return splits


def fit_path(name, model_id, fit_index, smoke):
    return config.RESULTS_DIR / name / f"{fit_name(name, model_id, fit_index, smoke)}.pt"


def train_dataset_models(name, smoke):
    if not ensure_available(name):
        print(f"[{name}] data absent, skipped")
        return None
    run, settings = dataset_settings(name, smoke)
    train_x, validation_x, test_x = dataset_splits(name, smoke)
    first_arrays, per_fit = {}, {}
    for fit_index in range(fit_count(name, smoke)):
        torch.manual_seed(config.seed_for("dataset", name, fit_index))
        for model_name, model in dataset_models(name, run, train_x.shape[1]).items():
            run_name = fit_name(name, config.FIT_IDS[model_name], fit_index, smoke)
            result, arrays = train_and_evaluate(name, run_name, model, train_x, validation_x, test_x, settings)
            if result is None:
                continue
            per_fit.setdefault(model_name, []).append(result)
            if fit_index == 0 and arrays is not None:
                first_arrays[model_name] = arrays
    return {"per_fit": per_fit, "first_arrays": first_arrays, "test_x": test_x}


def draw_dataset_figures(name, trained, with_fields):
    if trained is None:
        return
    first_arrays, test_x = trained["first_arrays"], trained["test_x"]
    if not all(model_name in first_arrays for model_name in config.MODEL_IDS):
        return
    test_radii = np.linalg.norm(test_x.numpy(), axis=1)
    radii_pairs = {model_name: (first_arrays[model_name]["ambient_radii"], first_arrays[model_name]["latent_radii"]) for model_name in config.MODEL_IDS}
    radius_hill_panel(radii_pairs, test_radii, f"{name}_diagnostics")
    if with_fields:
        latitudes, longitudes, _ = load_grid()
        field_row(test_x.numpy(), {model_name: arrays["x_hat"] for model_name, arrays in first_arrays.items()}, latitudes, longitudes, f"{name}_fields")


def summarise_dataset(name, trained):
    if trained is None or not trained["per_fit"]:
        return
    write_block_summary(name, {model_name: aggregate(results, config.SUMMARY_KEYS) for model_name, results in trained["per_fit"].items()})


def configure_run(options, smoke):
    RUN_OPTIONS.update(evaluate_only=options["evaluate_only"], workers=options["workers"])
    if smoke:
        config.RESULTS_DIR = config.ROOT / "results" / "smoke"
        config.FIGURES_DIR = config.RESULTS_DIR / "figures"
        config.TABLES_DIR = config.RESULTS_DIR / "tables"

