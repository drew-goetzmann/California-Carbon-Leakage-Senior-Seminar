# What Should California Charge for Power It Can't Trace?

This is my final project for Math 514 (Optimization) at Hamilton College, fall 2026. It's a linear program of the Western U.S. power grid, run on real 2023 data, built to answer one question about California's carbon rules.

For more information, read [the paper](paper/paper.pdf).

## Running the model

You'll need Python 3.10 to 3.13.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
python run.py --config config/calibrated.yaml
```

The last command reproduces the 2023 results in about four minutes and writes figures, tables and a short summary to a new folder in `runs/`. Use `config/calibrated_2022.yaml` for the 2022 results, and `python paper/make_figures.py` to remake the paper's figures.
