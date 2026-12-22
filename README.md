# Homogeneous Autoencoders
Reproduction code for [*Homogeneous Autoencoders: Magnitude-Preserving Representation Learning*](https://arxiv.org/abs/2612.34479) (ICLR 2027).
```
main.py           runs every experiment in order
config.py         constants
src/
  models.py       HAE, the comparison autoencoders and PCA, and training
  datasets.py     curved surface, ERA5 download and exceedance data
  metrics.py      statistics reported in the paper
  pipeline.py     training, evaluation and caching for each dataset
  curved.py       curved-surface experiments
  exceedances.py  generating exceedances and the threshold sweep
  plot.py         figures
  tables.py       tables
```

## Setup
```
uv sync --extra maps
```

## Run
```
uv run python main.py
```
This downloads the data (requiring a free [Copernicus CDS](https://cds.climate.copernicus.eu) key in `~/.cdsapirc`), trains the models and writes figures and tables. Experiment seeds are provided in `seeds.json`. The full run takes an estimated 750 core-hours. The `--smoke` flag is provided to run the experiments at a smaller size.

## Citation
```
@inproceedings{turner2027homogeneous,
  title     = {Homogeneous Autoencoders: Magnitude-Preserving Representation Learning},
  author    = {Turner, Ashley},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027}
}
```
