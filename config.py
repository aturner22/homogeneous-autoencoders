import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"

SEEDS = json.loads((ROOT / "seeds.json").read_text())


def seed_for(*key):
    name = "|".join(str(part) for part in key)
    if name not in SEEDS:
        raise KeyError(f"no seed recorded for '{name}' in seeds.json")
    return SEEDS[name]


SHELL_FLOOR = 1e-8
NUMERICAL_FLOOR = 1e-12
VMF_INITIAL_CONCENTRATION = 10.0
VMF_RESULTANT_LENGTH_CLIP = (1e-6, 1.0 - 1e-6)
VMF_CONCENTRATION_CLIP = (1e-3, 1e4)
RADIUS_COINCIDENCE_TOLERANCE = 1e-3

CURVED_THRESHOLD_QUANTILE = 0.85
CURVED = dict(
    ambient_dimension=3,
    degrees_of_freedom=2.8,
    w2_scale=0.9,
    w1_slope=2.0,
    q1_scale=0.67,
    q2_scale=0.70,
    radius_growth=0.7,
    size=70_000,
    train_size=25_000,
    validation_size=5_000,
    test_size=5_000,
    latent_dimension=2,
    hidden_width=256,
    hidden_layers=6,
    seed_count=25,
)
SYNTHETIC_DATASETS = ("curved",)

SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

ERA5 = dict(
    dataset="reanalysis-era5-single-levels",
    area=[53.5, -5.5, 50.0, -2.5],  # north, west, south, east
    grid=[0.25, 0.25],
    years=list(range(1979, 2024)),
    times=["00:00", "06:00", "12:00", "18:00"],
    variables=[
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "total_precipitation",
        "2m_temperature",
        "mean_sea_level_pressure",
    ],
    short_names=["u10", "v10", "tp", "t2m", "msl"],
    nonnegative_variables=["total_precipitation"],
    year_batch=5,
)

EXCEEDANCES = dict(
    default_quantile=0.70,
    by_dataset=dict(curved=CURVED_THRESHOLD_QUANTILE, u10=0.90),
    suffix="_excess",
    permuted_suffix="_permuted",
)


def threshold_quantile(name):
    return EXCEEDANCES["by_dataset"].get(base_name(name), EXCEEDANCES["default_quantile"])


def base_name(name):
    for suffix in (EXCEEDANCES["permuted_suffix"], EXCEEDANCES["suffix"]):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


RUNS = dict(
    curved_excess=dict(latent_dimension=2, hidden_width=256, hidden_layers=6, fits=25),
    tp_excess=dict(latent_dimension=36, hidden_width=128, hidden_layers=2, fits=25),
    tp_excess_permuted=dict(latent_dimension=36, hidden_width=128, hidden_layers=2, fits=25),
    u10_excess=dict(latent_dimension=2, hidden_width=128, hidden_layers=2, fits=25),
    u10=dict(latent_dimension=5, hidden_width=128, fits=3),
    t2m=dict(latent_dimension=3, hidden_width=128, fits=3),
    tp=dict(latent_dimension=44, hidden_width=128, fits=3),
    tensor=dict(latent_dimension=35, hidden_width=256, fits=3),
)
DEFAULT_HIDDEN_LAYERS = 3

TRAIN = dict(
    learning_rate=3e-4,
    batch_size=512,
    patience=1500,
    epochs=15000,
    penalty_coefficient=0.1,
)
TRAIN_CURVED = dict(epochs=25000)
PENALTY_GRID = (0.01, 0.1, 1.0)

DECODER_LIMIT = dict(angle_count=720, radius_extension=10.0, radius_count=200)

HILL_K_FRACTION = 0.05
REJECTION_LEVEL = 0.05
EQUIVARIANCE_SCALE = 10.0
EQUIVARIANCE_SAMPLE_SIZE = 2048

DECODE_BATCH = 4096

NATURAL_EARTH = dict(
    url="https://naturalearth.s3.amazonaws.com/{scale}_{category}/ne_{scale}_{name}.zip",
    scale="10m",
    features=(("physical", "coastline"), ("cultural", "admin_0_boundary_lines_land")),
)

ERA5_FIELDS = ("u10", "t2m", "tp")
JOINT_FIELD = "tensor"
EXCEEDANCE_SETS = ("tp_excess", "tp_excess_permuted", "curved_excess", "u10_excess")

PREPARED_DATASETS = SYNTHETIC_DATASETS + ERA5_FIELDS + (JOINT_FIELD,) + EXCEEDANCE_SETS

GENERATION = dict(
    fitting_quantile=0.50,
    energy_max_points=2000,
    within_sample_repeats=20,
    generation_repeats=20,
    mixture_components=8,
    mixture_iterations=100,
    fit_check_draws=4_000,
    independence_sample_size=2000,
    independence_permutations=200,
    figure_points=5_000,
    angle_density_points=721,
    angle_density_concentration=40.0,
)

THRESHOLD_SWEEP = dict(dataset="tp_excess", levels=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), minimum_exceedances=30)

SMOKE = dict(
    train_size=600,
    validation_size=200,
    test_size=200,
    hidden_width=16,
    hidden_layers=2,
    seed_count=1,
    epochs=12,
    patience=3,
    sample_size=800,
)

MODEL_IDS = {"HAE": "hae", "AE + penalty": "penalty", "AE + radius": "radius", "AE": "ae", "PCA": "pca"}
ABLATION_IDS = {"HAE without correction": "uncorrected"}
FIT_IDS = {**MODEL_IDS, **ABLATION_IDS}
SUMMARY_KEYS = ("reconstruction_rmse", "mean_radial_error", "rank_correlation", "hill_difference", "equivariance_error")

PLOT_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
}
COLOURS = {"HAE": "#0173B2", "AE + penalty": "#CC78BC", "AE + radius": "#029E73", "AE": "#DE8F05", "PCA": "#8A8A8A"}
LINESTYLES = {"ambient": "-", "HAE": "-", "AE + penalty": "-.", "AE + radius": (0, (3, 1, 1, 1)), "PCA": ":", "AE": "--"}
LEGEND_ORDER = ["ambient", "PCA", "AE", "AE + penalty", "AE + radius", "HAE"]
LEGEND_LABELS = {"ambient": "Ambient"}
OBSERVED_GREY = "#9A9A9A"
GENERATED_RED = "#C0392B"
FITTED_SHADE = "#A9BAD2"
SCATTER_LAYERS = ["AE + penalty", "AE + radius", "AE", "PCA", "HAE"]
HILL_WINDOW = (0.005, 0.25)
DPI = 300
RADIUS_COLOURMAP = dict(name="viridis_truncated", source="viridis", low=0.02, high=0.95, steps=256)

TABLE_COLUMNS = (("pca", "PCA"), ("ae", "AE"), ("penalty", "AE + penalty"), ("radius", "AE + radius"), ("hae", "HAE"))
MODEL_HEADER = " & PCA & AE & AE + penalty & AE + radius & HAE"
AMBIENT_HEADER = " & Ambient & PCA & AE & AE + penalty & AE + radius & HAE"
PENALTY_HEADER = "Penalty coefficient & \\(0.01\\) & \\(0.1\\) & \\(1\\)"
ERA5_HEADER = " &  & PCA & AE & AE + penalty & AE + radius & HAE"
THRESHOLD_SWEEP_HEADER = "Threshold quantile & Exceedances & Ambient & PCA & AE & AE + penalty & AE + radius & HAE"
ERA5_BLOCKS = (("u10", "\\(\\mathrm{u}_{10}\\) wind"), ("t2m", "\\(\\mathrm{t}_{2m}\\) temperature"), ("tp", "\\(\\mathrm{tp}\\) precipitation"), ("tensor", "Joint tensor"))
ABLATION_HEADER = " & HAE & HAE without correction"
ABLATION_EXCEEDANCES = (("curved_excess", "Curved-surface exceedances"), ("tp_excess", "Precipitation exceedances"),
                        ("tp_excess_permuted", "Permuted precipitation exceedances"), ("u10_excess", "Wind exceedances"))
EXACT_BY_CONSTRUCTION = {
    "Equivariance error, scale \\(10\\)": ("PCA", "HAE"),
    "Mean absolute radial error": ("AE + radius", "HAE"),
    "Rank correlation of radii": ("AE + radius", "HAE"),
    "Hill estimate difference": ("AE + radius", "HAE"),
}
