# What Should California Charge for Power It Can't Trace?

This is my final project for Math 514 (Optimization) at Hamilton College, fall 2026. It's a linear program of the Western U.S. power grid, run on real 2023 data, built to answer one question about California's carbon rules.

## The question

California charges importers for the carbon in the electricity they bring into the state. When an import can't be traced to a specific power plant, the state assumes it emitted 0.428 tons of CO₂ per MWh. In January 2026, CARB's own staff said the real number is probably 20–50% higher, and CARB kept 0.428 anyway.

So is 0.428 right? Is there a right number at all? And what can't any number fix?

## What I found

- Leakage is real. If only California's own plants pay for carbon, California's books show a 22.8 million ton cut per year, but total emissions across the West actually go up by 2.8 million tons.
- Whether 0.428 is right depends on how much damage you think a ton of CO₂ does. At $50 a ton it's about right (the best rate is 0.40). At the EPA's 2023 estimate of about $190 a ton, the best rate is 0.50 on 2023 data and 0.64 on 2022 data.
- Reshuffling matters a lot more than the rate. Raising the rate by 20–50% cuts about 0.25 million tons a year. Letting importers relabel half of the West's clean power on paper adds about 8 million.

![Claimed vs. real emission cuts under each policy](paper/figures/V7_claimed_vs_real.png)

The paper is in [`paper/`](paper/).

## How the model works

I started from Chen, Liu & Hobbs (2011). They model every player in California's electricity market as solving its own optimization problem, then show the whole market ends up solving one big optimization problem. I boiled that down to a single LP: pick every plant's output and every power flow between regions, every hour, to meet demand as cheaply as possible, plus the carbon price on whatever tons California counts.

The useful part is that each carbon policy only changes which tons get counted. Comparing policies just means re-solving the same LP. To find the best default rate, I re-solve it for rates from 0 to 1.2 and score each one by its cost plus the damage from its real emissions.

The full formulation is in [`docs/MATH.md`](docs/MATH.md) and in Appendix A of the paper.

## Running it

You'll need Python 3.10 to 3.13. (On Windows, if your default `python` is newer, use `py -3.13 -m venv .venv` instead.)

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

| To do this | Run this |
|---|---|
| Reproduce the 2023 results (about 4 minutes) | `python run.py --config config/calibrated.yaml` |
| Reproduce the 2022 results | `python run.py --config config/calibrated_2022.yaml` |
| Run a small made-up version (under a minute) | `python run.py` |
| Play with the sliders (default rate, reshuffling, carbon price, gas price) | `streamlit run app.py` |
| Check the model against real 2023 numbers | `python calibrate.py --config config/calibrated.yaml` |
| Run the tests | `python -m pytest -q` |
| Remake the paper's figures from the saved results | `python paper/make_figures.py` |
| Rebuild the data from the public sources | `python build_data.py --year 2023` |

Each run makes a new folder in `runs/` with figures, tables and a short summary. The runs the paper uses are already saved in `results/2023/` and `results/2022/`, so you don't have to run anything to look at them.

## What's where

| Folder | What's in it |
|---|---|
| `src/leakage/` | The model, the policies, the metrics and the experiments |
| `config/` | Every setting for each run, so nothing is hard-coded |
| `data/` | The input data as small CSV files. `data/README.md` explains each one |
| `results/` | The saved 2023 and 2022 runs, plus the checks against real data (including the first attempt, which failed) |
| `tests/` | Automated tests, including hand-checked answers for the small example in the paper |
| `docs/MATH.md` | The math: the LP, the propositions and the worked example |
| `paper/` | The paper's LaTeX source, its figures and the script that makes them |

## Data

Everything comes from public sources: the EPA's eGRID 2023 (plants and their emission rates), EIA-930 (hourly demand and flows between regions), EIA-923 (fuel prices), CARB's 2023 auction results (the carbon price), a CAISO/Brattle study (the cost of moving power between utilities), and PJM (plant outage rates). `data/calibrated/README.md` lists every source and every choice the data build makes.

## Limitations

The big one is that nobody knows how much reshuffling really happens, so I show results for several levels instead of guessing. The model is also short-run (no new plants get built), squeezes the year into four typical days, and uses three regions. Section 10 of the paper has the full list.

## How I built this

I made the modeling decisions and used Claude (Anthropic's AI assistant) as a partner throughout. Claude wrote most of the code, made the figures and helped draft the paper in LaTeX. Section 9 of the paper goes into who did what. As is standard for AI tools, Claude is acknowledged here and in the paper rather than credited as an author.

## References

- Chen, Y., Liu, A. L., & Hobbs, B. F. (2011). Economic and emissions implications of load-based, source-based, and first-seller emissions trading programs under California AB32. *Operations Research* 59(3), 696–712.
- California Air Resources Board (2026). Appendix B: Analysis of the Default Emissions Factor. https://ww2.arb.ca.gov/sites/default/files/barcu/regact/2026/mrr/app_b.pdf

The paper has the full reference list.
