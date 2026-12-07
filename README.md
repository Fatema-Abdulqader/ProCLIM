# ProCLIM: Proactive Climate Intelligence Network

Reference implementation accompanying the manuscript **“Beyond Prediction: A Deep Learning Approach for Proactive Climate Change Management.”**

**Authors:** Fatema A. Albalooshi, M. R. Qader, and Muttukrishnan Rajarajan.

ProCLIM combines multimodal and temporal deep learning with uncertainty quantification, calibration, conformal prediction, and cost-sensitive decision support for climate and Earth-observation applications.

## Applications

- **EuroSAT:** land-use and land-cover classification.
- **Sen1Floods11:** flood detection from Sentinel-1 SAR and Sentinel-2 optical imagery.
- **Jena Climate:** multi-horizon weather forecasting and extreme-heat detection.
- **NOAA GHCN-Daily:** precipitation forecasting and extreme-rainfall detection.

## Main capabilities

- Multi-scale CNN and transformer representations.
- CBAM attention and multi-scale token aggregation.
- Cross-modal SAR/optical gated fusion.
- Transformer, TCN, LSTM, GRU, and CNN temporal models.
- Evidential classification and regression.
- Temperature scaling, adaptive prediction sets, and conformalized intervals.
- Cost-sensitive alerts, uncertainty-adjusted risk scores, and lead-time analysis.
- Automated ablations, evaluation tables, and manuscript figures.

## Repository structure

```text
ProCLIM/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   ├── processed/
│   └── cache/
└── proclim/
    ├── models/
    │   ├── attention.py
    │   ├── fusion.py
    │   ├── heads.py
    │   ├── temporal.py
    │   └── vision.py
    ├── experiments/
    │   ├── temporal.py
    │   └── vision.py
    ├── paths.py
    ├── prepare_data.py
    ├── cache_features.py
    ├── conformal.py
    ├── proactive.py
    ├── proactive_eval.py
    ├── run_all.py
    ├── analyze.py
    ├── figures.py
    ├── figures_samples.py
    └── fig_architecture.py
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows PowerShell
pip install -r requirements.txt
```

## Path configuration

The repository uses portable paths relative to its root:

- `data/raw`
- `data/processed`
- `data/cache`
- `results/raw`
- `results/tables`
- `figures`

Optional environment variables can override these defaults:

```bash
export PROCLIM_ROOT=/path/to/ProCLIM
export PROCLIM_RAW_DATA=/path/to/raw/data
export PROCLIM_PROCESSED_DATA=/path/to/processed/data
export PROCLIM_CACHE_DATA=/path/to/cache
```

## Data preparation

Raw datasets are not redistributed. Download them from their official sources and place them under `data/raw` using the layout expected by `proclim/prepare_data.py`.

```bash
python -m proclim.prepare_data --all
```

## Feature caching

```bash
python -m proclim.cache_features --dataset eurosat --backbone resnet18
python -m proclim.cache_features --dataset flood --backbone resnet18
```

## Running experiments

```bash
PROCLIM_THREADS=2 python -m proclim.run_all --stage vision_main --workers 3
PROCLIM_THREADS=2 python -m proclim.run_all --stage flood --workers 2
PROCLIM_THREADS=2 python -m proclim.run_all --stage temporal_main --workers 2
PROCLIM_THREADS=2 python -m proclim.run_all --stage vision_ablation --workers 2
PROCLIM_THREADS=2 python -m proclim.run_all --stage temporal_ablation --workers 1
```

On Windows PowerShell, set the thread variable first:

```powershell
$env:PROCLIM_THREADS="2"
python -m proclim.run_all --stage vision_main --workers 3
```

## Analysis and manuscript outputs

```bash
python -m proclim.analyze
python -m proclim.proactive_eval
python -m proclim.figures
python -m proclim.figures_samples
python -m proclim.fig_architecture
```

Generated results and figures are intentionally excluded from version control by `.gitignore`.

## Reproducibility

For strict reproduction, record the exact dataset versions, preprocessing configuration, package versions, random seeds, and model settings used for the manuscript results. After installing the final environment, create a pinned environment snapshot with:

```bash
pip freeze > requirements-lock.txt
```

## Citation

Please cite the associated manuscript:

> Fatema A. Albalooshi, M. R. Qader, and Muttukrishnan Rajarajan, “Beyond Prediction: A Deep Learning Approach for Proactive Climate Change Management.”

Complete publication and BibTeX metadata will be added when available.

## Contact

- **Fatema A. Albalooshi:** falbalooshi@uob.edu.bh
- **M. R. Qader:** mredi@uob.edu.bh
- **Muttukrishnan Rajarajan:** R.Muttukrishnan@citystgeorges.ac.uk

## License

No software license has been assigned yet. Add a `LICENSE` file only after the authors and relevant institutions agree on the release terms.
