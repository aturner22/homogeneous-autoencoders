import argparse

import config
from src.curved import curved_surface, draw_curved_figures, run_penalty_grid, summarise_curved, train_curved_models
from src.datasets import prepare
from src.exceedances import evaluate_exceedance_set, run_threshold_sweep
from src.pipeline import configure_run, draw_dataset_figures, summarise_dataset, train_dataset_models, write_block_summary
from src.tables import write_tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--workers", type=int, default=0, help="parallel processes for the penalty grid and the generation evaluation, defaulting to the available cores")
    arguments = parser.parse_args()
    smoke = arguments.smoke
    configure_run(dict(evaluate_only=arguments.evaluate_only, workers=arguments.workers), smoke)

    prepare()

    surface = curved_surface(smoke)
    curved = train_curved_models(surface, smoke)
    draw_curved_figures(surface, curved)
    summarise_curved(curved)

    for name in config.ERA5_FIELDS:
        field = train_dataset_models(name, smoke)
        draw_dataset_figures(name, field, with_fields=True)
        summarise_dataset(name, field)

    for name in config.EXCEEDANCE_SETS:
        summarise_dataset(name, train_dataset_models(name, smoke))

    generation = {name: evaluate_exceedance_set(name, smoke) for name in config.EXCEEDANCE_SETS}
    write_block_summary("generation", {name: entry for name, entry in generation.items() if entry})
    run_threshold_sweep(smoke)

    joint = train_dataset_models(config.JOINT_FIELD, smoke)
    draw_dataset_figures(config.JOINT_FIELD, joint, with_fields=False)
    summarise_dataset(config.JOINT_FIELD, joint)

    run_penalty_grid(smoke)

    write_tables()


if __name__ == "__main__":
    main()
