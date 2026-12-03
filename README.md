# Up or Down? Deep Learning for Bitcoin Prediction Markets

Stanford CS230 final project. Polymarket's five-minute Bitcoin Up/Down markets
pay \$1 if Bitcoin's price ends a five-minute cycle at least as high as it
started. This project trains recurrent neural networks (RNN, GRU, LSTM) on
ten-second Binance price and trading data to forecast that outcome during the
final minute of each cycle, compares them with a Brownian motion baseline,
and interprets what a small RNN has learned.

- Final report: [`deliverables/report/main.pdf`](deliverables/report/main.pdf)
- Poster: [`deliverables/poster/main.pdf`](deliverables/poster/main.pdf)

## Repository layout

```text
data/
  binance_cycle_bins.parquet   Ten-second Binance bins for every cycle (inputs)
  cycles.parquet               Official Polymarket outcome of every cycle (labels)
  fetch_outcomes.py            Rebuilds cycles.parquet from Polymarket's public APIs
  preprocess.py                Splits, scales and batches the data for training
models/
  brownian.py                  Brownian motion baseline
  rnn.py, gru.py, lstm.py      Recurrent forecasters
pipeline.py                    Trains the full grid and saves all results
research/
  common.py                    Shared loading, plot style and model selection
  hyperparameters/             Appendix B: hyperparameter profiles (Figure 4)
  baseline_comparison/         Section 5.1: RNN vs Brownian baseline (Figures 1 and 5)
  neuron_activations/          Section 5.2: what each neuron encodes (Figure 2)
  response_curve/              Section 5.2 and Appendix D: response curves and
                               alternative baselines (Figure 3, Tables 3 and 4)
deliverables/                  Proposal, milestone, final report and poster (LaTeX)
```

## Setup

The code was run with Python 3.12 on Linux. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the packages without pinned versions. The main
dependencies are PyTorch, Polars, NumPy, SciPy, scikit-learn, joblib and
Matplotlib.

## Data

Both input files are included in `data/`, so no download is needed.

- `cycles.parquet` holds the official outcome of every five-minute cycle from
  February 12 to April 8, 2026 (UTC). It can be rebuilt from Polymarket's
  public APIs, without an API key, with `python data/fetch_outcomes.py`.
- `binance_cycle_bins.parquet` holds, for each ten-second bin of the same
  cycles, the Binance BTC/USDT trade count, total and signed USDT notional, and
  last price. It was
  built from Binance trade data obtained through [Tardis.dev](https://tardis.dev/),
  which requires a subscription; the raw trades are not included.

`data/preprocess.py` turns these files into chronological validation (earliest
20%), training (middle 60%) and test (latest 20%) splits of 16,121 cycles, with
scaling statistics fitted on the training cycles only.

## Reproducing the results

Run every command from the repository root.

### 1. Train the models

```bash
PYTHONPATH=. python pipeline.py
```

This evaluates the Brownian baseline and trains the full grid: RNN, GRU and
LSTM models over 1,080 hyperparameter configurations each, with 10 seeds, for
32,400 models in total. It then saves everything (models, forecasts, metrics
and training summaries) to `research/results.pt`, which is about 16 GB, and
prints the test scores. Training uses a CUDA GPU if one is available, then
Apple MPS, then the CPU.

The full grid is expensive. For the report it took about 25 GPU-hours on
NVIDIA RTX A6000 GPUs, running 16 training processes per GPU. `pipeline.py`
uses 4 processes by default, so on a single GPU expect several days. To train
fewer seeds, or with more processes per GPU, call the pipeline directly, for
example:

```bash
PYTHONPATH=. python -c "import pipeline; pipeline.run_pipeline(seeds=(0,), n_jobs=16)"
```

The analysis scripts below also work with fewer seeds, but their numbers will
then differ from the report.

### 2. Produce the report's figures and numbers

Each script reads `research/results.pt` (memory-mapped, about 3 GB of RAM and
a few minutes each), saves its figures to its own `figures/` folder and prints
every number the report quotes from it:

```bash
PYTHONPATH=. python research/hyperparameters/analyze.py       # Figure 4, Table 2
PYTHONPATH=. python research/baseline_comparison/analyze.py   # Figures 1 and 5, Section 5.1
PYTHONPATH=. python research/neuron_activations/analyze.py    # Figure 2, Section 5.2
PYTHONPATH=. python research/response_curve/analyze.py        # Figure 3, Tables 3 and 4
```

The poster's figures come from the same results:

```bash
PYTHONPATH=. python deliverables/poster/make_figures.py
```

### 3. Build the report and poster

Both are LaTeX documents. The report builds with pdfLaTeX and the poster,
which uses its own fonts, with XeLaTeX:

```bash
(cd deliverables/report && latexmk -pdf main.tex)
(cd deliverables/poster && latexmk -pdfxe main.tex)
```

The report's figures are copies of those in `research/*/figures/`.

## Reproducibility

Training is seeded: each configuration's seed sets both its initialization and
its dropout masks. On the same type of GPU, a rerun reproduces the saved
forecasts exactly. On different hardware, floating-point differences change
individual models slightly, most visibly at the largest learning rates, but
not the conclusions.
