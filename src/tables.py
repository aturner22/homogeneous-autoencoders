import glob
import json
from math import floor, log10

import numpy as np

import config

FIELD_METRICS = (("Reconstruction RMSE", "reconstruction_rmse"),
                 ("Equivariance error, scale \\(10\\)", "equivariance_error"),
                 ("Mean absolute radial error", "mean_radial_error"),
                 ("Rank correlation of radii", "rank_correlation"),
                 ("Hill estimate difference", "hill_difference"))


def significant(value, figures):
    if value == 0:
        return "0"
    digits = figures - 1 - floor(log10(abs(value)))
    return f"{round(value, digits):.{max(digits, 0)}f}"


def cell(values, exact=False):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return ""
    if exact:
        return f"\\({int(round(values.mean()))}^\\dagger\\)"
    if values.size == 1 or values.std(ddof=1) == 0:
        mean = values.mean()
        return f"\\({significant(mean, 3) if mean not in (0.0, 1.0) else int(mean)}\\)"
    return f"\\({significant(values.mean(), 3)}\\) (\\({significant(values.std(ddof=1), 2)}\\))"


def median_cell(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return ""
    median = float(np.median(values))
    deviation = float(np.median(np.abs(values - median)))
    if values.size == 1 or deviation == 0:
        return f"\\({significant(median, 3)}\\)"
    return f"\\({significant(median, 3)}\\) (\\({significant(deviation, 2)}\\))"


def load_all(pattern):
    return [json.load(open(path)) for path in sorted(glob.glob(str(config.RESULTS_DIR / pattern)))]


def by_seed(pattern):
    return {int(path.rsplit("seed", 1)[1].split(".")[0]): json.load(open(path)) for path in glob.glob(str(config.RESULTS_DIR / pattern))}


def row(label, cells):
    return f"    {label} & " + " & ".join(cells) + " \\\\"


def tabular(spec, header, lines):
    return "\n".join([f"  \\begin{{tabular}}{{{spec}}}", "    \\toprule", f"    {header} \\\\", "    \\midrule",
                       *lines, "    \\bottomrule", "  \\end{tabular}"])


def curved_rows():
    per_model = {model_id: by_seed(f"curved/{model_id}_seed*.json") for model_id, _ in config.TABLE_COLUMNS}
    shared = sorted(set.intersection(*(set(per_model[model_id]) for model_id, _ in config.TABLE_COLUMNS)))
    if not shared:
        return None
    values = {model_id: [per_model[model_id][seed] for seed in shared] for model_id, _ in config.TABLE_COLUMNS}

    def metric_row(label, key):
        return row(label, [cell([fit[key] for fit in values[model_id]], model in config.EXACT_BY_CONSTRUCTION.get(label, ())) for model_id, model in config.TABLE_COLUMNS])

    lines = [metric_row("Reconstruction RMSE, mean", "reconstruction_rmse"),
             row("Reconstruction RMSE, median", [median_cell([fit["reconstruction_rmse"] for fit in values[model_id]]) for model_id, _ in config.TABLE_COLUMNS])]
    lines += [metric_row(label, key) for label, key in FIELD_METRICS[1:]]
    return lines


def exceedance_rows(name):
    fits = {model_id: load_all(f"generation/{name}_{model_id}_seed*.json") for model_id, _ in config.TABLE_COLUMNS}
    reconstruction = {model_id: [fit["reconstruction_rmse"] for fit in load_all(f"{name}/{model_id}_seed*.json")] for model_id, _ in config.TABLE_COLUMNS}
    summary_path = config.RESULTS_DIR / "generation.json"
    if not summary_path.exists() or not all(fits[model_id] for model_id, _ in config.TABLE_COLUMNS):
        return None
    ambient = json.load(open(summary_path)).get(name)
    if not ambient:
        return None

    def column(reader, ambient_value=None):
        head = f"\\({significant(ambient_value, 3)}\\)" if ambient_value is not None else ""
        return [head] + [cell([reader(fit) for fit in fits[model_id]]) for model_id, _ in config.TABLE_COLUMNS]

    rejections = [f"\\({int(ambient['independence']['p_value'] < config.REJECTION_LEVEL)}/1\\)"]
    rejections += [f"\\({sum(fit['independence']['p_value'] < config.REJECTION_LEVEL for fit in fits[model_id])}/{len(fits[model_id])}\\)" for model_id, _ in config.TABLE_COLUMNS]
    return [row("Generation error, fitted law", column(lambda fit: fit["fitted_law_error"])),
            row("Generation error, empirical law", column(lambda fit: fit["empirical_law_error"], ambient["ambient_generation_error"])),
            row("Distance correlation", column(lambda fit: fit["independence"]["distance_correlation"], ambient["independence"]["distance_correlation"])),
            row("Fits rejecting independence", rejections),
            row("Reconstruction RMSE", [""] + [cell(reconstruction[model_id][:1] if model_id == "pca" else reconstruction[model_id]) for model_id, _ in config.TABLE_COLUMNS])]


def penalty_rows():
    path = config.RESULTS_DIR / "penalty_grid.json"
    if not path.exists():
        return None
    grid = json.load(open(path))
    keys = [key for key in map(str, config.PENALTY_GRID) if key in grid]
    return [
        row("Reconstruction RMSE", [f"\\({significant(grid[key]['reconstruction_rmse'], 3)}\\)" for key in keys]),
        row("Mean absolute radial error", [f"\\({significant(grid[key]['mean_radial_error'], 3)}\\)" for key in keys]),
    ]


def field_summary(name):
    path = config.RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return None
    summary = json.load(open(path))
    return summary if all(model in summary for _, model in config.TABLE_COLUMNS) else None


def field_cells(summary, label, key):
    cells = []
    for _, model in config.TABLE_COLUMNS:
        value = summary[model][key]
        cells.append(f"\\({int(round(value))}^\\dagger\\)" if model in config.EXACT_BY_CONSTRUCTION.get(label, ()) else f"\\({significant(value, 3)}\\)")
    return cells


def dataset_rows(name):
    summary = field_summary(name)
    if summary is None:
        return None
    return [row(label, field_cells(summary, label, key)) for label, key in FIELD_METRICS]


def era5_table():
    lines = []
    for index, (name, title) in enumerate(config.ERA5_BLOCKS):
        summary = field_summary(name)
        if summary is None:
            return None
        if index:
            lines.append("    \\midrule")
        for position, (label, key) in enumerate(FIELD_METRICS):
            block_label = f"\\multirow{{{len(FIELD_METRICS)}}}{{*}}{{{title}}}" if position == 0 else ""
            lines.append(f"    {block_label} & {label} & " + " & ".join(field_cells(summary, label, key)) + " \\\\")
    return lines


def threshold_sweep_table():
    path = config.RESULTS_DIR / "threshold_sweep.json"
    if not path.exists():
        return None
    summary = json.load(open(path))
    lines = []
    for level in summary.values():
        cells = [f"\\({level['quantile']:.2f}\\)", f"\\({level['n']:,}\\)".replace(",", "{,}")]
        cells += [f"\\({significant(level[space], 3)}\\)" for space in ("ambient", "PCA", "AE", "AE + penalty", "AE + radius", "HAE")]
        lines.append("    " + " & ".join(cells) + " \\\\")
    return lines


def correction_ablation_rows():
    def matched(template):
        hae, uncorrected = (by_seed(template.format(model_id)) for model_id in ("hae", "uncorrected"))
        shared = set(hae) & set(uncorrected)
        return {seed: hae[seed] for seed in shared}, {seed: uncorrected[seed] for seed in shared}

    def heading(title):
        return f"    \\multicolumn{{3}}{{l}}{{{title}}} \\\\"

    def comparison(label, hae, uncorrected, key):
        return row(f"\\quad {label}", [cell([fit[key] for fit in fits.values()]) for fits in (hae, uncorrected)])

    def rejections(fits):
        return f"\\({sum(fit['independence']['p_value'] < config.REJECTION_LEVEL for fit in fits.values())}/{len(fits)}\\)"

    def exceedance_block(name, title):
        generated = matched("generation/" + name + "_{}_seed*.json")
        return ["    \\midrule",
                heading(f"{title}, \\(\\ell={config.RUNS[name]['latent_dimension']}\\)"),
                comparison("Reconstruction RMSE", *matched(name + "/{}_seed*.json"), "reconstruction_rmse"),
                comparison("Generation error, fitted law", *generated, "fitted_law_error"),
                comparison("Generation error, empirical law", *generated, "empirical_law_error"),
                row("\\quad Fits rejecting independence", [rejections(fits) for fits in generated])]

    hae, uncorrected = matched("curved/{}_seed*.json")
    if not uncorrected:
        return None
    exceedances = dict(config.ABLATION_EXCEEDANCES)
    lines = [heading(f"Curved surface, \\(\\ell={config.CURVED['latent_dimension']}\\)"),
             comparison("Reconstruction RMSE, mean", hae, uncorrected, "reconstruction_rmse"),
             row("\\quad Reconstruction RMSE, median", [median_cell([fit["reconstruction_rmse"] for fit in fits.values()]) for fits in (hae, uncorrected)])]
    lines += exceedance_block("curved_excess", exceedances["curved_excess"])
    for name, title in config.ERA5_BLOCKS:
        lines += ["    \\midrule",
                  heading(f"{title}, \\(\\ell={config.RUNS[name]['latent_dimension']}\\)"),
                  comparison("Reconstruction RMSE", *matched(name + "/{}_seed*.json"), "reconstruction_rmse")]
    for name, title in config.ABLATION_EXCEEDANCES:
        if name != "curved_excess":
            lines += exceedance_block(name, title)
    return lines


def write_tables():
    directory = config.TABLES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    tables = {"curved": (curved_rows(), "lccccc", config.MODEL_HEADER)}
    for name, stem in (("curved_excess", "curved_exceedances"),
                       ("tp_excess", "precipitation_exceedances"),
                       ("tp_excess_permuted", "precipitation_exceedances_permuted"),
                       ("u10_excess", "wind_exceedances")):
        tables[stem] = (exceedance_rows(name), "lcccccc", config.AMBIENT_HEADER)
    tables["precipitation"] = (dataset_rows("tp"), "lccccc", config.MODEL_HEADER)
    tables["era5_fields"] = (era5_table(), "llccccc", config.ERA5_HEADER)
    tables["precipitation_threshold_sweep"] = (threshold_sweep_table(), "lccccccc", config.THRESHOLD_SWEEP_HEADER)
    tables["penalty_grid"] = (penalty_rows(), "l" + "c" * len(config.PENALTY_GRID), config.PENALTY_HEADER)
    tables["correction_ablation"] = (correction_ablation_rows(), "lcc", config.ABLATION_HEADER)
    written = []
    for stem, (lines, spec, header) in tables.items():
        if lines:
            (directory / f"{stem}.tex").write_text(tabular(spec, header, lines) + "\n")
            written.append(stem)
    print(f"[tables] wrote {', '.join(written)} to {directory}")
