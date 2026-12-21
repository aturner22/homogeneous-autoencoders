import importlib.util

import numpy as np
import torch

from config import (
    CURVED,
    DATA_DIR,
    ERA5,
    ERA5_FIELDS,
    EXCEEDANCES,
    NATURAL_EARTH,
    PREPARED_DATASETS,
    SPLIT_FRACTIONS,
    SYNTHETIC_DATASETS,
    base_name,
    seed_for,
    threshold_quantile,
)


def map_outlines_dir():
    return DATA_DIR / "cartopy"


def inverse_stereographic(coordinate_1, coordinate_2):
    denominator = 1.0 + (coordinate_1**2) + (coordinate_2**2)
    return np.stack(
        [(2 * coordinate_1) / denominator, (2 * coordinate_2) / denominator, ((coordinate_1**2) + (coordinate_2**2) - 1) / denominator],
        axis=-1,
    )


def curved_surface_points(surface, w1, w2):
    y = inverse_stereographic(surface["q1_scale"] * np.tanh(surface["w1_slope"] * w1), surface["q2_scale"] * np.tanh(w2))
    y[:, 2] += 1.0
    y_radius = np.linalg.norm(y, axis=1)
    radius = y_radius + (surface["radius_growth"] * (np.sqrt(1.0 + (w1**2)) - 1.0))
    return np.divide(radius, y_radius, out=np.ones_like(radius), where=y_radius > 0)[:, None] * y


def limit_directions(surface, sign, w2):
    points = curved_surface_points(surface, np.full_like(w2, sign * 1e6), w2)
    return points / np.linalg.norm(points, axis=1)[:, None]


def generate_curved_surface(surface, size, seed):
    generator = np.random.default_rng(seed)
    w1 = generator.standard_normal(size) * np.sqrt(surface["degrees_of_freedom"] / generator.chisquare(surface["degrees_of_freedom"], size))
    w2 = surface["w2_scale"] * generator.standard_normal(size)
    return torch.tensor(curved_surface_points(surface, w1, w2), dtype=torch.float32)


def surface_splits(surface, seed):
    return tuple(
        generate_curved_surface(surface, surface[key], seed + shift)
        for key, shift in (("train_size", 1), ("validation_size", 2), ("test_size", 3))
    )


def dataset_path(name):
    base = base_name(name)
    return DATA_DIR / (f"synthetic_{base}.pt" if base in SYNTHETIC_DATASETS else f"era5_{base}.pt")


def exceedance_path(name):
    return DATA_DIR / (f"synthetic_{name}.npz" if base_name(name) in SYNTHETIC_DATASETS else f"era5_{name}.npz")


def write_curved_surface():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(generate_curved_surface(CURVED, CURVED["size"], seed_for("curved")), dataset_path("curved"))
    print(f"wrote the curved surface: {CURVED['size']} points")


def download():
    client = None
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    years = ERA5["years"]
    for variable in ERA5["variables"]:
        target = DATA_DIR / f"{variable}.nc"
        if target.exists():
            print(f"{target.name} already present")
            continue
        parts = []
        for start in range(0, len(years), ERA5["year_batch"]):
            batch = years[start : start + ERA5["year_batch"]]
            part = DATA_DIR / f"{variable}_{batch[0]}_{batch[-1]}.nc"
            if not part.exists():
                print(f"downloading {variable} {batch[0]}-{batch[-1]}")
                if client is None:
                    import cdsapi

                    client = cdsapi.Client()
                client.retrieve(
                    ERA5["dataset"],
                    {
                        "product_type": "reanalysis",
                        "variable": variable,
                        "year": [str(year) for year in batch],
                        "month": [f"{month:02d}" for month in range(1, 13)],
                        "day": [f"{day:02d}" for day in range(1, 32)],
                        "time": ERA5["times"],
                        "area": ERA5["area"],
                        "grid": ERA5["grid"],
                        "format": "netcdf",
                    },
                    str(part),
                )
            parts.append(part)
        concatenate(parts, target)


def concatenate(parts, target):
    import xarray

    datasets = [xarray.open_dataset(part) for part in parts]
    combined = xarray.concat(datasets, dim="time" if "time" in datasets[0].dims else "valid_time")
    combined.to_netcdf(target)
    for dataset in datasets:
        dataset.close()


def load_era5():
    import xarray

    generator = np.random.default_rng(seed_for("era5_order"))
    blocks, latitudes, longitudes = [], None, None
    for variable in ERA5["variables"]:
        dataset = xarray.open_dataset(DATA_DIR / f"{variable}.nc")
        values = next(iter(dataset.data_vars.values())).values
        if latitudes is None:
            latitudes = dataset.coords["latitude"].values
            longitudes = dataset.coords["longitude"].values
        blocks.append(values.reshape(values.shape[0], -1))
        dataset.close()
    cell_count = blocks[0].shape[1]
    stacked = np.concatenate(blocks, axis=1)
    complete_rows = ~np.isnan(stacked).any(axis=1)
    permutation = generator.permutation(int(complete_rows.sum()))
    return stacked[complete_rows][permutation], cell_count, latitudes, longitudes


def preprocess():
    stacked, cell_count, latitudes, longitudes = load_era5()
    training_rows = split_training_rows(len(stacked))
    mean = stacked[training_rows].mean(axis=0)
    scale = stacked[training_rows].std(axis=0)
    nonnegative_blocks = {}
    for index, variable in enumerate(ERA5["variables"]):
        if variable not in ERA5["nonnegative_variables"]:
            continue
        columns = slice(index * cell_count, (index + 1) * cell_count)
        mean[columns] = 0.0
        block = stacked[:, columns].copy()
        block = block[~(block == 0.0).all(axis=1)]
        block_scale = block[split_training_rows(len(block))].std(axis=0)
        block_scale[block_scale == 0] = 1.0
        scale[columns] = block_scale
        nonnegative_blocks[variable] = (block, block_scale)
    scale[scale == 0] = 1.0
    stacked = (stacked - mean) / scale

    tensor = torch.tensor(stacked, dtype=torch.float32)
    torch.save(tensor, DATA_DIR / "era5_tensor.pt")
    for index, (variable, short_name) in enumerate(zip(ERA5["variables"], ERA5["short_names"])):
        if short_name not in ERA5_FIELDS:
            continue
        if variable in nonnegative_blocks:
            block, block_scale = nonnegative_blocks[variable]
            torch.save(torch.tensor(block / block_scale, dtype=torch.float32), DATA_DIR / f"era5_{short_name}.pt")
        else:
            torch.save(tensor[:, index * cell_count : (index + 1) * cell_count].clone(), DATA_DIR / f"era5_{short_name}.pt")
    np.savez(DATA_DIR / "era5_grid.npz", latitudes=latitudes, longitudes=longitudes, cell_count=cell_count)
    print(f"wrote tensors: columns={stacked.shape[1]}, cells={cell_count}, rows={stacked.shape[0]}")


def split_order(row_count):
    generator = torch.Generator().manual_seed(seed_for("split"))
    return torch.randperm(row_count, generator=generator)


def split_training_rows(row_count):
    return split_order(row_count).numpy()[: int(SPLIT_FRACTIONS[0] * row_count)]


def nonnegative_columns(name):
    base = base_name(name)
    if base not in ("tp", "tensor"):
        return None
    cell_count = int(np.load(DATA_DIR / "era5_grid.npz")["cell_count"])
    if base == "tp":
        return torch.arange(cell_count)
    block_index = ERA5["variables"].index("total_precipitation")
    return torch.arange(block_index * cell_count, (block_index + 1) * cell_count)


def is_exceedance_set(name):
    return name.endswith((EXCEEDANCES["suffix"], EXCEEDANCES["permuted_suffix"]))


def write_permuted_exceedances(name):
    parent = name[: -len(EXCEEDANCES["permuted_suffix"])]
    generator = np.random.default_rng(seed_for("permutation", parent))
    threshold = float(np.load(exceedance_path(parent))["threshold"])
    fields = {}
    for key, split in zip(("train", "val", "test"), load_splits(parent)):
        radii = torch.linalg.norm(split, dim=1)
        permuted_radii = radii[torch.tensor(generator.permutation(len(split)))]
        fields[key] = (split * (permuted_radii / radii)[:, None]).numpy()
    np.savez(exceedance_path(name), threshold=threshold, **fields)
    print(f"[{name}] {parent} with radii permuted within each split: " + ", ".join(f"{key} {len(values)}" for key, values in fields.items()))


def write_exceedances(name):
    splits = load_splits(base_name(name))
    radii = [torch.linalg.norm(split, dim=1) for split in splits]
    quantile = threshold_quantile(name)
    threshold = float(np.quantile(torch.cat(radii).numpy(), quantile))
    exceedances = {}
    for key, split, split_radii in zip(("train", "val", "test"), splits, radii):
        above = split_radii > threshold
        fields = split[above] * ((split_radii[above] - threshold) / split_radii[above])[:, None]
        exceedances[key] = fields.numpy()
    np.savez(exceedance_path(name), threshold=threshold, **exceedances)
    print(f"[{name}] excess vectors above the {quantile} quantile (radius {threshold:.2f}): "
          + ", ".join(f"{key} {len(values)}" for key, values in exceedances.items()))


def ensure_available(name):
    if name.endswith(EXCEEDANCES["permuted_suffix"]):
        parent = name[: -len(EXCEEDANCES["permuted_suffix"])]
        if not exceedance_path(name).exists() and ensure_available(parent):
            write_permuted_exceedances(name)
        return exceedance_path(name).exists()
    if is_exceedance_set(name):
        if not exceedance_path(name).exists() and ensure_available(base_name(name)):
            write_exceedances(name)
        return exceedance_path(name).exists()
    if name in SYNTHETIC_DATASETS and not dataset_path(name).exists():
        write_curved_surface()
    return dataset_path(name).exists()


def load_splits(name):
    if is_exceedance_set(name):
        parts = np.load(exceedance_path(name))
        return tuple(torch.tensor(parts[key], dtype=torch.float32) for key in ("train", "val", "test"))
    tensor = torch.load(dataset_path(name), weights_only=True, map_location="cpu")
    order = split_order(len(tensor))
    train_size = int(SPLIT_FRACTIONS[0] * len(tensor))
    validation_size = int(SPLIT_FRACTIONS[1] * len(tensor))
    return (
        tensor[order[:train_size]],
        tensor[order[train_size : train_size + validation_size]],
        tensor[order[train_size + validation_size :]],
    )


def load_grid():
    grid = np.load(DATA_DIR / "era5_grid.npz")
    return grid["latitudes"], grid["longitudes"], int(grid["cell_count"])


def map_outlines():
    import io
    import urllib.request
    import zipfile

    scale = NATURAL_EARTH["scale"]
    for category, name in NATURAL_EARTH["features"]:
        folder = map_outlines_dir() / "shapefiles" / "natural_earth" / category
        if (folder / f"ne_{scale}_{name}.shp").exists():
            print(f"ne_{scale}_{name} already present")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        url = NATURAL_EARTH["url"].format(scale=scale, category=category, name=name)
        print(f"downloading ne_{scale}_{name}")
        with urllib.request.urlopen(url) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(folder)


def prepare():
    if importlib.util.find_spec("cartopy"):
        map_outlines()
    if (DATA_DIR / "era5_grid.npz").exists():
        print("era5 tensors already present")
    else:
        download()
        preprocess()
    for name in PREPARED_DATASETS:
        if ensure_available(name):
            print(f"{name} ready")
        else:
            print(f"{name} unavailable")


if __name__ == "__main__":
    prepare()
