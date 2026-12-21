import matplotlib

matplotlib.use("Agg")

import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import config
from src.datasets import curved_surface_points, limit_directions, map_outlines_dir
from src.metrics import hill_curve

matplotlib.rcParams.update(config.PLOT_RCPARAMS)

_colourmap = config.RADIUS_COLOURMAP
RADIUS_COLOURMAP = LinearSegmentedColormap.from_list(
    _colourmap["name"],
    getattr(plt.cm, _colourmap["source"])(np.linspace(_colourmap["low"], _colourmap["high"], _colourmap["steps"])),
)


def save_figure(figure, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(config.FIGURES_DIR / f"{name}{suffix}", dpi=config.DPI, bbox_inches="tight")
    plt.close(figure)


def decimal_ticks(*axis_objects):
    for axis in axis_objects:
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: np.format_float_positional(float(f"{value:.12g}"), trim="-")))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def model_legend(figure, present, shared_with_hae=()):
    order = [name for name in config.LEGEND_ORDER if name in present]
    handles = []
    for name in order:
        colour = "#000000" if name == "ambient" else config.COLOURS[name]
        label = config.LEGEND_LABELS.get(name, name)
        if name == "HAE" and shared_with_hae:
            label = " / ".join([label, *sorted(shared_with_hae)])
        handles.append(matplotlib.lines.Line2D(
            [], [], color=colour, ls=config.LINESTYLES.get(name, "-"), lw=1.2,
            marker=None if name == "ambient" else "o", markersize=3.5,
            label=label))
    columns = len(handles) if len(handles) <= 5 else (len(handles) + 1) // 2
    figure.legend(handles=handles, loc="lower center", ncol=columns, frameon=False,
                  fontsize=9, columnspacing=1.3, handlelength=1.7, handletextpad=0.5)
    return len(handles) > 5


def radius_hill_panel(radii_by_model, ambient_radii, name, log_radius=True, max_points=4000):
    generator = np.random.default_rng(config.seed_for("figures"))
    hidden = {model for model, (ambient, latent) in radii_by_model.items()
              if model != "HAE" and np.allclose(latent, ambient, rtol=config.RADIUS_COINCIDENCE_TOLERANCE, atol=0.0)}
    figure, (radius_axes, hill_axes) = plt.subplots(1, 2, figsize=(5.5, 2.45))
    figure.subplots_adjust(left=0.085, right=0.99, top=0.97, bottom=0.31, wspace=0.3)

    ambient_shown = []
    for model in config.SCATTER_LAYERS:
        if model not in radii_by_model or model in hidden:
            continue
        ambient, latent = radii_by_model[model]
        rows = np.where((ambient > 0) & (latent > 0))[0]
        if rows.size > max_points:
            rows = generator.choice(rows, size=max_points, replace=False)
        radius_axes.scatter(ambient[rows], latent[rows], s=2.5 if model == "HAE" else 5, alpha=0.5, linewidths=0, color=config.COLOURS[model], rasterized=True)
        ambient_shown.append(ambient[rows])
    if log_radius:
        radius_axes.set_xscale("log")
        radius_axes.set_yscale("log")
        for axis in (radius_axes.xaxis, radius_axes.yaxis):
            axis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
    else:
        ambient_all = np.concatenate(ambient_shown)
        reach = float(np.quantile(ambient_all, 0.97))
        radius_axes.set_xlim(ambient_all.min() / 1.05, reach)
        radius_axes.set_ylim(0.0, 1.2 * reach)
    decimal_ticks(radius_axes.xaxis, radius_axes.yaxis)
    radius_axes.set_xlabel("Ambient radius", fontsize=10)
    radius_axes.set_ylabel("Latent radius", fontsize=10)

    for model in config.LEGEND_ORDER:
        radii = ambient_radii if model == "ambient" else radii_by_model.get(model, (None, None))[1]
        if radii is None or model in hidden:
            continue
        k, alpha_hat = hill_curve(radii)
        fraction = k / (k.max() + 1.0)
        shown = (fraction >= config.HILL_WINDOW[0]) & (fraction <= config.HILL_WINDOW[1])
        colour = "#000000" if model == "ambient" else config.COLOURS[model]
        hill_axes.plot(fraction[shown], alpha_hat[shown], linestyle=config.LINESTYLES[model], color=colour, lw=2.4 if model == "ambient" else 1.0)
    hill_axes.set_xscale("log")
    hill_axes.set_xticks([0.01, 0.03, 0.1, 0.3])
    decimal_ticks(hill_axes.xaxis)
    hill_axes.minorticks_off()
    hill_axes.set_xlabel("Order-statistic fraction $k/n$", fontsize=10)
    hill_axes.set_ylabel("Hill estimate", fontsize=10)

    for axes in (radius_axes, hill_axes):
        axes.grid(False)
        axes.tick_params(labelsize=9)

    present = ({"ambient"} | set(radii_by_model)) - hidden
    if model_legend(figure, present, shared_with_hae=hidden):
        figure.subplots_adjust(bottom=0.41)
    save_figure(figure, name)


def colour_range(radii):
    return float(np.quantile(radii, 0.02)), float(np.quantile(radii, 0.97))


def zoom_limits(values, quantile=0.975, padding=0.12):
    lower, upper = np.quantile(values, 1.0 - quantile), np.quantile(values, quantile)
    margin = padding * (upper - lower)
    return float(lower - margin), float(upper + margin)


def radius_key(figure, axes, scatter, colour_min, colour_max):
    key_axes = axes.inset_axes([-0.08, 0.93, 0.38, 0.03])
    colourbar = figure.colorbar(scatter, cax=key_axes, orientation="horizontal")
    colourbar.set_label("Ambient radius", fontsize=11, labelpad=3)
    colourbar.ax.xaxis.set_label_position("top")
    colourbar.ax.minorticks_off()
    ticks = [colour_min, np.sqrt(colour_min * colour_max), colour_max]
    colourbar.set_ticks(ticks)
    colourbar.ax.set_xticklabels([f"{tick:.1f}" for tick in ticks])
    colourbar.ax.tick_params(which="both", top=False, labeltop=False, labelsize=9, length=2, pad=1.5)
    colourbar.outline.set_visible(False)


def box_limits(points):
    return tuple(zoom_limits(points[:, axis]) for axis in range(3))


def inside_box(points, limits):
    return np.all([(points[:, axis] >= lower) & (points[:, axis] <= upper) for axis, (lower, upper) in enumerate(limits)], axis=0)


def scatter_3d(axes, points, colour_radii, colour_min, colour_max, limits=None):
    limits = box_limits(points) if limits is None else limits
    shown = inside_box(points, limits)
    scatter = axes.scatter(
        points[shown, 0], points[shown, 1], points[shown, 2],
        c=colour_radii[shown], cmap=RADIUS_COLOURMAP, norm=LogNorm(vmin=colour_min, vmax=colour_max),
        s=4, alpha=0.85, linewidths=0, rasterized=True,
    )
    axes.set_xlim(*limits[0])
    axes.set_ylim(*limits[1])
    axes.set_zlim(*limits[2])
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=2, integer=True))
    style_panes(axes)
    axes.tick_params(axis="both", which="major", labelsize=11, pad=2)
    return scatter


def style_panes(axes):
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor("#cccccc")
        axis.pane.set_alpha(0.4)
        axis._axinfo["grid"]["color"] = "#cccccc"
        axis._axinfo["grid"]["linewidth"] = 0.4


def curved_3d(points, colour_radii, name, colour_min, colour_max, colourbar, limits=None):
    figure = plt.figure(figsize=(4.0, 3.4))
    axes = figure.add_subplot(projection="3d")
    scatter = scatter_3d(axes, points, colour_radii, colour_min, colour_max, limits)
    if colourbar:
        radius_key(figure, axes, scatter, colour_min, colour_max)
    save_figure(figure, name)


def strip_3d(axes):
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_zticks([])
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor("#cccccc")
        axis._axinfo["grid"]["color"] = "#dddddd"
        axis._axinfo["grid"]["linewidth"] = 0.3


def architecture_thumbnails(x, z, x_hat, colour_min, colour_max, max_points=2500):
    generator = np.random.default_rng(config.seed_for("figures"))
    count = min(len(x), len(z), len(x_hat))
    rows = generator.choice(count, size=min(count, max_points), replace=False)
    x, z, x_hat = x[rows], z[rows], x_hat[rows]
    radii = np.linalg.norm(x, axis=1)
    norm = LogNorm(vmin=colour_min, vmax=colour_max)

    limits = box_limits(x)
    for name, points in (("architecture_input", x), ("architecture_output", x_hat)):
        figure = plt.figure(figsize=(2.6, 2.4))
        axes = figure.add_subplot(projection="3d")
        shown = inside_box(points, limits)
        axes.scatter(points[shown, 0], points[shown, 1], points[shown, 2], c=radii[shown], cmap=RADIUS_COLOURMAP, norm=norm, s=5, alpha=0.8, linewidths=0, rasterized=True)
        axes.set_xlim(*limits[0])
        axes.set_ylim(*limits[1])
        axes.set_zlim(*limits[2])
        strip_3d(axes)
        save_figure(figure, name)

    reach = float(np.quantile(np.linalg.norm(z, axis=1), 0.97))
    figure, axes = plt.subplots(figsize=(2.4, 2.0))
    axes.scatter(z[:, 0], z[:, 1], c=radii, cmap=RADIUS_COLOURMAP, norm=norm, s=14, alpha=0.8, linewidths=0, rasterized=True)
    axes.set_xlim(-1.05 * reach, 1.05 * reach)
    axes.set_ylim(-1.05 * reach, 1.05 * reach)
    axes.set_aspect("equal")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.6)
    save_figure(figure, "architecture_latent")


def decoder_limit_panel(radius_grid, correction_curves, data_range, name):
    figure, axes = plt.subplots(figsize=(3.2, 2.45))
    figure.subplots_adjust(left=0.19, right=0.98, top=0.97, bottom=0.2)
    axes.axvspan(*data_range, color="#E6E6E6", lw=0)
    for curve in correction_curves:
        axes.plot(radius_grid, curve, color=config.COLOURS["HAE"], lw=1.0, alpha=0.8)
    axes.set_xscale("log")
    axes.set_xlim(radius_grid[0], radius_grid[-1])
    axes.set_ylim(0.0, None)
    axes.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
    decimal_ticks(axes.xaxis)
    axes.set_xlabel(r"$\rho$", fontsize=10)
    axes.set_ylabel("Largest angular displacement", fontsize=10)
    axes.grid(False)
    axes.tick_params(labelsize=9)
    save_figure(figure, name)


def surface_radii_figure(x_truth, radii_by_model, name, max_points=6000):
    generator = np.random.default_rng(config.seed_for("figures"))
    rows = generator.choice(len(x_truth), size=min(len(x_truth), max_points), replace=False)
    x = x_truth[rows]
    radii = np.linalg.norm(x, axis=1)
    colour_min, colour_max = colour_range(radii)

    figure = plt.figure(figsize=(7.2, 2.7))
    grid = figure.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.28)
    surface_axes = figure.add_subplot(grid[0, 0], projection="3d")
    scatter_3d(surface_axes, x, radii, colour_min, colour_max)
    surface_axes.set_box_aspect((1.0, 1.0, 0.82), zoom=1.18)
    surface_axes.set_xticks([-2, 0, 2])
    surface_axes.set_yticks([-1, 0, 1])
    surface_axes.set_zticks([0, 1, 2])
    surface_axes.tick_params(axis="both", which="major", labelsize=9, pad=0)
    surface_axes.set_xlabel(r"$x_1$", fontsize=9, labelpad=-2)
    surface_axes.yaxis.set_rotate_label(False)
    surface_axes.set_ylabel(r"$x_2$", fontsize=9, labelpad=-2, rotation=0)
    surface_axes.set_zlabel("")
    surface_axes.text2D(1.02, 0.78, r"$x_3$", transform=surface_axes.transAxes, fontsize=9, ha="left", va="center")

    radius_axes = figure.add_subplot(grid[0, 1])
    ambient_shown = []
    for model in ("AE", "HAE"):
        ambient, latent = radii_by_model[model]
        rows = np.where((ambient > 0) & (latent > 0))[0]
        if rows.size > 3000:
            rows = generator.choice(rows, size=3000, replace=False)
        radius_axes.scatter(ambient[rows], latent[rows], s=12, alpha=0.5, linewidths=0, color=config.COLOURS[model], label=model, rasterized=True)
        ambient_shown.append(ambient[rows])
    ambient_all = np.concatenate(ambient_shown)
    reach = float(np.quantile(ambient_all, 0.97))
    radius_axes.set_xlim(ambient_all.min() / 1.05, reach)
    radius_axes.set_ylim(0.0, 1.2 * reach)
    radius_axes.set_xlabel("Ambient radius", fontsize=10)
    radius_axes.set_ylabel("Latent radius", fontsize=10)
    radius_axes.tick_params(labelsize=9)
    radius_axes.legend(loc="lower right", fontsize=9)
    save_figure(figure, name)


def field_row(x, reconstructions_by_model, latitudes, longitudes, name):
    try:
        import cartopy
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        cartopy.config["pre_existing_data_dir"] = str(map_outlines_dir())
        projection = ccrs.PlateCarree()
    except ImportError:
        cfeature = projection = None

    sample = int(np.argmax(np.linalg.norm(x, axis=1)))
    latitude_count, longitude_count = len(latitudes), len(longitudes)
    original = x[sample].reshape(latitude_count, longitude_count)
    models = [model for model in config.LEGEND_ORDER if model in reconstructions_by_model]
    fields = [("Original", original)] + [(model, reconstructions_by_model[model][sample].reshape(latitude_count, longitude_count)) for model in models]
    subplot_kw = {"projection": projection} if projection else {}
    figure, panels = plt.subplots(1, len(fields), figsize=(1.05 * len(fields) + 0.5, 1.35), subplot_kw=subplot_kw)
    figure.subplots_adjust(left=0.01, right=0.9, top=0.86, bottom=0.03, wspace=0.08)
    extent = [float(longitudes.min()), float(longitudes.max()), float(latitudes.min()), float(latitudes.max())]
    colour_min, colour_max = float(original.min()), float(original.max())
    for axes, (title, field) in zip(panels, fields):
        image = axes.imshow(field, extent=extent, origin="upper", cmap="RdBu_r", vmin=colour_min, vmax=colour_max,
                            **({"transform": projection} if projection else {}))
        if projection:
            axes.coastlines(resolution=config.NATURAL_EARTH["scale"], linewidth=0.3)
            axes.add_feature(cfeature.BORDERS.with_scale(config.NATURAL_EARTH["scale"]), linewidth=0.25)
        axes.set_title(title, fontsize=8, pad=2)
        axes.set_xticks([])
        axes.set_yticks([])
    colourbar = figure.colorbar(image, ax=list(panels), shrink=0.85, pad=0.02, aspect=14)
    ticks = (colour_min, 0.5 * (colour_min + colour_max), colour_max)
    colourbar.set_ticks(ticks)
    colourbar.ax.set_yticklabels([f"{tick:.1f}" for tick in ticks])
    colourbar.ax.tick_params(labelsize=7, length=1.5, pad=1)
    colourbar.outline.set_linewidth(0.4)
    save_figure(figure, name)


def generation_panels(observed, generated_by_model, name):
    reach = float(np.quantile(np.linalg.norm(observed, axis=1), 0.9))
    figure, panels = plt.subplots(2, 3, figsize=(5.5, 3.6), sharex=True, sharey=True)
    for axes, title in zip(panels.ravel(), ["Observed"] + [model for model in config.LEGEND_ORDER if model in generated_by_model]):
        axes.scatter(observed[:, 0], observed[:, 2], s=2.5, color=config.OBSERVED_GREY, linewidths=0, rasterized=True)
        if title != "Observed":
            axes.scatter(generated_by_model[title][:, 0], generated_by_model[title][:, 2], s=2.5, color=config.GENERATED_RED, linewidths=0, alpha=0.75, rasterized=True)
        axes.set_title(title, fontsize=10, pad=3)
        axes.set_xlim(-reach, reach)
        axes.set_ylim(observed[:, 2].min() - 0.05 * reach, 0.62 * reach)
        axes.tick_params(labelsize=8)
    for axes in panels[1]:
        axes.set_xlabel(r"$x_1$", fontsize=10)
    for axes in panels[:, 0]:
        axes.set_ylabel(r"$x_3$", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=config.OBSERVED_GREY, markersize=5, label="Observed"),
               plt.Line2D([], [], marker="o", linestyle="", color=config.GENERATED_RED, markersize=5, label="Generated")]
    figure.legend(handles=handles, fontsize=9, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    figure.tight_layout(pad=0.4, rect=(0, 0.06, 1, 1))
    save_figure(figure, name)


def rewrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def wrap_gap(angle):
    ordered = np.sort(angle)
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + 2 * np.pi]))
    widest = int(np.argmax(gaps))
    return float(ordered[widest] + 0.5 * gaps[widest]) + np.pi


def plot_broken(axes, x, y, **style):
    breaks = np.flatnonzero(np.abs(np.diff(y)) > np.pi) + 1
    for piece in np.split(np.arange(len(y)), breaks):
        if len(piece) > 1:
            axes.plot(x[piece], y[piece], **style)


def latent_angle_panels(excess, ambient_angle, angles_by_model, side, fitting_top, name):
    figure, panels = plt.subplots(2, 3, figsize=(5.8, 4.1), sharex=True, sharey=True)
    floor, ceiling = (float(value) for value in np.quantile(excess, [0.05, 0.99]))
    shown = (excess >= floor) & (excess <= ceiling)
    excess, side, ambient_angle = excess[shown], side[shown], ambient_angle[shown]
    gap = wrap_gap(ambient_angle)
    series = [("Ambient angle", rewrap(ambient_angle - gap), config.OBSERVED_GREY)]
    series += [(model, rewrap(aligned_to_ambient(ambient_angle, angles_by_model[model][shown]) - gap), config.COLOURS[model])
               for model in config.LEGEND_ORDER[1:] if model in angles_by_model]
    for axes, (title, angle, colour) in zip(panels.ravel(), series):
        axes.scatter(excess, angle, s=3.0, alpha=0.55, color=colour, linewidths=0, rasterized=True, zorder=1)
        axes.axvspan(floor, fitting_top, color=config.FITTED_SHADE, alpha=0.45, linewidth=0, zorder=2)
        for radii, median in angular_median_rays(excess, angle, side):
            plot_broken(axes, radii, rewrap(median), color="#222222", linewidth=1.1, zorder=3)
        axes.set_xscale("log")
        axes.set_xlim(floor, ceiling)
        axes.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0))
        decimal_ticks(axes.xaxis)
        axes.set_ylim(-np.pi, np.pi)
        axes.set_yticks([-np.pi, 0, np.pi])
        axes.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
        axes.set_title(title, fontsize=10, pad=3)
        axes.tick_params(labelsize=8)
    for axes in panels[1]:
        axes.set_xlabel("Excess", fontsize=10)
    for axes in panels[:, 0]:
        axes.set_ylabel("Angle", fontsize=10)
    handles = [matplotlib.patches.Patch(facecolor=config.FITTED_SHADE, alpha=0.45, label="Fitting region"),
               matplotlib.patches.Patch(facecolor="white", edgecolor="#888888", linewidth=0.6, label="Test region"),
               matplotlib.lines.Line2D([], [], color="#222222", lw=1.1, label="Median angle")]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9,
                  columnspacing=1.6, handlelength=1.6, handletextpad=0.5, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(pad=0.4, rect=(0, 0, 1, 0.935))
    save_figure(figure, name)


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(np.interp(0.5, cumulative, values[order]))


def angular_median_rays(excess, angle, side, points=40, bandwidth=0.35):
    log_excess = np.log10(excess)
    grid = np.linspace(np.quantile(log_excess, 0.02), np.quantile(log_excess, 0.98), points)
    rays = []
    for chosen in (True, False):
        rows = side == chosen
        weights = np.exp(-0.5 * ((grid[:, None] - log_excess[rows][None, :]) / bandwidth) ** 2)
        centre = np.angle((weights * np.exp(1j * angle[rows])[None, :]).sum(axis=1))
        deviation = (angle[rows][None, :] - centre[:, None] + np.pi) % (2 * np.pi) - np.pi
        offset = np.array([weighted_median(deviation[i], weights[i]) for i in range(points)])
        rays.append((10 ** grid, np.unwrap(centre + offset)))
    return rays


def ambient_alignment(ambient_angle, angle):
    # The latent plane is identified only up to rotation and reflection, so both are removed before plotting.
    candidates = []
    for sign in (1, -1):
        resultant = np.exp(1j * (ambient_angle - sign * angle)).sum()
        candidates.append((abs(resultant), np.angle(resultant), sign))
    _, rotation, sign = max(candidates)
    return lambda values: (sign * values + rotation + np.pi) % (2 * np.pi) - np.pi


def aligned_to_ambient(ambient_angle, angle):
    return ambient_alignment(ambient_angle, angle)(angle)


def circular_density(angles, grid, concentration):
    kernel = np.exp(concentration * (np.cos(grid[:, None] - angles[None, :]) - 1.0))
    density = kernel.mean(axis=1)
    return density / (density[:-1].mean() * 2 * np.pi)


def latent_angle_density_panels(fitting, fitted, held, name):
    generation = config.GENERATION
    grid = np.linspace(-np.pi, np.pi, generation["angle_density_points"])
    concentration = generation["angle_density_concentration"]
    figure, panels = plt.subplots(2, 3, figsize=(5.8, 3.6), sharex=True)
    titles = [title for title in ["Ambient angle"] + config.LEGEND_ORDER[1:] if title in fitting]
    for axes, title in zip(panels.ravel(), titles):
        axes.fill_between(grid, circular_density(fitting[title], grid, concentration),
                          color=config.FITTED_SHADE, linewidth=0, zorder=1)
        if title in fitted:
            axes.plot(grid, circular_density(fitted[title], grid, concentration),
                      color=config.GENERATED_RED, linewidth=1.1, zorder=2)
        axes.plot(grid, circular_density(held[title], grid, concentration), color="#222222", linewidth=1.1, zorder=3)
        axes.set_xlim(-np.pi, np.pi)
        axes.set_xticks([-np.pi, 0, np.pi])
        axes.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
        axes.set_ylim(bottom=0.0)
        axes.set_yticks([])
        axes.set_title(title, fontsize=10, pad=3)
        axes.tick_params(labelsize=8)
    for axes in panels[1]:
        axes.set_xlabel("Angle", fontsize=10)
    for axes in panels[:, 0]:
        axes.set_ylabel("Density", fontsize=10)
    handles = [matplotlib.patches.Patch(facecolor=config.FITTED_SHADE, linewidth=0, label="Fitting region"),
               matplotlib.lines.Line2D([], [], color=config.GENERATED_RED, lw=1.1, label="Fitted law"),
               matplotlib.lines.Line2D([], [], color="#222222", lw=1.1, label="Held-out exceedances")]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9,
                  columnspacing=1.6, handlelength=1.6, handletextpad=0.5, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(pad=0.4, rect=(0, 0, 1, 0.925))
    save_figure(figure, name)


def decoder_correction_schematic(surface, sample, name):
    def section(w1):
        return curved_surface_points(surface, w1, np.zeros_like(w1))[:, [0, 2]]

    limit = limit_directions(surface, 1, np.zeros(1))[0][[0, 2]]
    w1 = np.linspace(-3.7, 3.7, 2001)
    curve = section(w1)
    blue, black = config.COLOURS["HAE"], "#222222"
    figure = plt.figure(figsize=(6.4, 4.4))
    axes = figure.add_subplot(projection="3d")
    box = (2.3, 1.2, 1.7)
    inside = (np.abs(sample[:, 0]) <= box[0]) & (np.abs(sample[:, 1]) <= box[1]) & (sample[:, 2] <= box[2])
    shown = sample[inside]
    shown = shown[np.random.default_rng(config.seed_for("figures")).choice(len(shown), min(3500, len(shown)), replace=False)]
    colour_min, colour_max = colour_range(np.linalg.norm(sample, axis=1))
    axes.scatter(shown[:, 0], shown[:, 1], shown[:, 2], c=np.linalg.norm(shown, axis=1), cmap=RADIUS_COLOURMAP,
                 norm=LogNorm(vmin=colour_min, vmax=colour_max), s=2.2, alpha=0.55, linewidths=0, depthshade=False, rasterized=True)
    radii = np.linspace(0.0, 2.5, 40)
    w2 = np.linspace(-2.6, 2.6, 60)
    for sign in (1, -1):
        direction = limit_directions(surface, sign, w2)
        sheet = radii[:, None, None] * direction[None, :, :]
        axes.plot_surface(sheet[:, :, 0], sheet[:, :, 1], sheet[:, :, 2], color=blue, alpha=0.38, linewidth=0, antialiased=True, shade=False)
    axes.scatter([0.0], [0.0], [0.0], s=18, color=black, depthshade=False, zorder=6)
    section_curve = curved_surface_points(surface, w1, np.zeros_like(w1))
    section_curve = section_curve[np.abs(section_curve[:, 0]) <= box[0]]
    axes.plot(section_curve[:, 0], section_curve[:, 1], section_curve[:, 2], color=black, linewidth=1.4, zorder=5)
    section_point = section(np.array([0.3]))[0]
    ray_point = np.linalg.norm(section_point) * limit
    axes.plot([section_point[0], ray_point[0]], [0.0, 0.0], [section_point[1], ray_point[1]], color=config.GENERATED_RED, linewidth=1.5, zorder=6)
    axes.text(ray_point[0] + 0.10, 0.0, section_point[1] - 0.12, r"$\delta(z)$", color=config.GENERATED_RED, fontsize=12)
    axes.text2D(0.76, 0.87, r"$r(z)\,\tilde e(\theta(z))$", transform=axes.transAxes, color=blue, fontsize=12, ha="left", va="center")
    axes.view_init(elev=16, azim=-60)
    axes.set_xlim(-box[0], box[0])
    axes.set_ylim(-box[1], box[1])
    axes.set_zlim(-0.3, box[2])
    axes.set_box_aspect((5.2, 2.6, 3.2), zoom=1.12)
    axes.set_xticks([-2, 0, 2])
    axes.set_yticks([-1, 0, 1])
    axes.set_zticks([0, 1])
    style_panes(axes)
    axes.tick_params(axis="both", which="major", labelsize=9, pad=1)
    axes.set_xlabel(r"$x_1$", fontsize=10, labelpad=2)
    axes.set_ylabel("")
    axes.set_zlabel("")
    axes.text2D(0.88, 0.11, r"$x_2$", transform=axes.transAxes, fontsize=10, ha="center", va="center")
    axes.text2D(0.95, 0.46, r"$x_3$", transform=axes.transAxes, fontsize=10, ha="center", va="center")
    save_figure(figure, f"{name}_surface")

    figure, section_axes = plt.subplots(figsize=(6.0, 4.4))
    reach = 2.6
    for sign in (1, -1):
        section_axes.plot([0, sign * reach * limit[0]], [0, reach * limit[1]], color=blue, linestyle="--", linewidth=1.6, zorder=2)
    section_axes.plot(curve[:, 0], curve[:, 1], color=black, linewidth=2.0, zorder=3)
    section_axes.plot(0.0, 0.0, marker="o", markersize=5, color=black, zorder=6)
    right_half = curve[w1 > 0]
    right_radius = np.linalg.norm(right_half, axis=1)
    shown_radii = (0.20, 0.35, 0.55, 0.80, 1.05, 1.35, 1.70, 2.05)
    data_points = np.stack([right_half[int(np.argmin(np.abs(right_radius - rho)))] for rho in shown_radii])
    ray_points = np.array(shown_radii)[:, None] * limit
    for data_point, ray_point in zip(data_points, ray_points):
        section_axes.plot([data_point[0], ray_point[0]], [data_point[1], ray_point[1]], color=config.GENERATED_RED, linewidth=1.6, zorder=4)
    section_axes.plot(data_points[:, 0], data_points[:, 1], linestyle="none", marker="o", markersize=4.2, color=black, zorder=5)
    section_axes.plot(ray_points[:, 0], ray_points[:, 1], linestyle="none", marker="o", markersize=4.2, color=blue, zorder=5)
    labelled = (data_points[2] + ray_points[2]) / 2
    section_axes.annotate(r"$\delta(z)$", xy=tuple(labelled), xytext=(-0.30, 1.05), fontsize=12, color=config.GENERATED_RED,
                          ha="right", va="center",
                          arrowprops=dict(arrowstyle="-", color=config.GENERATED_RED, linewidth=0.8, shrinkB=1))
    section_axes.text(-1.70, 1.34, r"$r(z)\,\tilde e(\theta(z))$", color=blue, fontsize=12, ha="left", va="top")
    section_axes.set_xlim(-1.85, 1.85)
    section_axes.set_ylim(-0.08, 1.40)
    section_axes.set_aspect(2.0)
    section_axes.set_xlabel(r"$x_1$")
    section_axes.set_ylabel(r"$x_3$", rotation=0, labelpad=8)
    for spine in ("top", "right"):
        section_axes.spines[spine].set_visible(False)
    save_figure(figure, f"{name}_section")
