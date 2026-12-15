# Data

Each dataset is a folder of CSVs. The model reads whatever folder `config/*.yaml` points to, so moving from stylized to real data means switching folders, not code.

## `stylized/` (v1)
These numbers come from the small prototype model (the "seed") that this project started from.
- **What they are:** realistic in order of magnitude for Western fuel prices, heat rates, and fleet sizes, but invented. Label every output "Stylized data, illustrative only."
- **Size:** 2 regions, 31 generators, and one representative day of 24 hours.
- **Check:** these files reproduce the prototype's results to within solver tolerance (see `tests/oracle/seed_regression.yaml`).

## `calibrated/` (v2), `calibrated_monthly/` and `calibrated_2022/`
Built by `python build_data.py --year 2023` (and `--days monthly`) from eGRID2023, EIA-930, EIA-923 and CARB. Raw downloads go in `data/raw/`, which git ignores. `calibrated/README.md` lists every source and choice. The monthly version (12 representative days) exists only to measure the model's approximation error (E4a). `calibrated_2022/` (`--year 2022`) is the out-of-sample robustness year (config `calibrated_2022.yaml`).

## Schemas

| File | Columns | Notes |
|---|---|---|
| `regions.csv` | region, regulated, description | Exactly one region has `regulated = True` (CA). |
| `generators.csv` | name, region, tech, fuel, cap_mw, heat_rate, fuel_price, vom, profile, energy_mwh_per_day | See the formulas and blank-field rules below this table. |
| `fuels.csv` | fuel, co2_t_per_mmbtu | Must include `none` = 0. |
| `lines.csv` | from_region, to_region, limit_mw | Lines are directed: one row per direction. |
| `periods.csv` | period, hour, day_block, weight_days | Energy budgets apply per `day_block`. Costs and emissions are weighted by `weight_days`. |
| `load.csv` | period, region, demand_mw | Long format, so any number of regions works. |
| `profiles.csv` | period, profile, availability | Availability is a fraction of capacity, between 0 and 1. |
| `budgets.csv` (optional, v2) | generator, day_block, energy_mwh_per_day | Energy budget per block, MWh per representative day. A listed generator needs every block, and no budget in `generators.csv`. |
| `fuel_prices.csv` (optional, v2) | generator, day_block, fuel_price | Fuel price per block, $/MMBtu; cost then varies by period. Can't be combined with a given `cost` column. |
| `must_run.csv` (optional, v2) | region, fuel, day_block, min_mw | The region's units of that fuel must produce at least min_mw in every period of the block (MATH (3b)). |

How `generators.csv` is used:
- **Cost ($/MWh)** = `heat_rate` × `fuel_price` + `vom`.
- **Emission rate (tCO2/MWh)** = `heat_rate` × `co2_t_per_mmbtu` for the generator's fuel.
- **Zero-fuel units** (nuclear, hydro, wind, solar, geothermal) have `heat_rate` = 0, `fuel` = `none`, and their whole cost in `vom`.
- **`profile`:** blank means always available. Otherwise it names a profile in `profiles.csv`.
- **`energy_mwh_per_day`:** blank means no energy budget.
- **`co2_rate` (optional):** an observed emission rate, tCO2/MWh. It's used instead of heat rate × fuel factor wherever it isn't blank.
- **`lines.csv` `hurdle_usd_mwh` (optional, v2):** trade friction in $/MWh on that line. Blank means 0. The config dial `data.hurdle_scale` multiplies it.

Units: MW, MWh, $/MWh, $/MMBtu, MMBtu/MWh, tCO2.
