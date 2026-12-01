# Sliding-window replay for NeuralBandit

This project reimplements the NeuralBandit committee on Forest Cover Type and tests how much past feedback NeuralBandit2 should replay when the reward mapping changes. SW-NB2 keeps a fixed number of recent interactions. The full-history control draws the same number of replay samples each round.

## Results

In the full drifting stream, NB2 earned 69.09% mean reward and SW-NB2 with a 5,000-record window earned 70.67%. The windowed method improved overall reward in all ten paired seeds. Its mean reward during the first 50,000 interactions after a drift was lower (45.33% versus 46.25%). Full-history replay earned 64.87% under drift and had the highest stationary mean reward (75.71%).

The reproduction matched stationary NB2 closely (75.50% on the last 100,000 predictions versus the published 76%). NB3 reached 37.05% versus the published 73%. The primary experiments clip importance weights at 10, and NB3 uses prediction quality for model-selection credit. See the paper for the effects of these choices.

## Run from the repository root

The archived full runs used Python 3.14.4 on Linux under WSL2. The following commands use a Linux shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
make smoke
```

The smoke run uses synthetic data. For the paper experiments, the preparation script downloads Covertype or reads a local copy from `data/raw/covtype.data.gz`. Keep the default quantile binning to reproduce the reported 94-feature representation.

```bash
python scripts/prepare_data.py
make full
python experiments/ablation.py --which window budget iw propensity --scale fast
python experiments/analyze.py --scale full --group reproduce
python experiments/analyze.py --scale full --group compare
make figures-fast
python experiments/paired_tests.py --scale full
```

Full runs use ten seeds, one million stationary rounds, and two million drifting rounds with a class rotation every 500,000 rounds. The reduced-scale ablations use three seeds and a shorter drift interval. Existing runs are reused by default. Use a fresh results directory or the experiment runner's `--force` option to rerun a saved configuration.

## Read the outputs

- `results/tables/` contains CSV, Markdown, and LaTeX summaries. Average reward is a fraction in the CSV and a percentage in the paper. Oracle cumulative regret counts incorrect actions. Recovery time is measured in rounds and averaged over recovered drift events.
- `results/figures/` contains the generated plots. The paper uses copies in `paper/figures/`.
- `results/runs/` holds the per-seed traces and metadata used to generate the summaries. These files are excluded from Git and can be regenerated.
- `configs/` defines the methods, seeds, horizons, and evaluation windows. `src/swnb/` contains the committee, replay buffer, environment, metrics, and baselines.

For a quick demonstration, run `python experiments/demo.py`. It prints rolling rewards for NB2 and SW-NB2 on the same synthetic stream. The manuscript source and bibliography are in `paper/`.

[Original NeuralBandit paper](https://arxiv.org/abs/1409.8191) · [Covertype dataset](https://doi.org/10.24432/C50K5N)
