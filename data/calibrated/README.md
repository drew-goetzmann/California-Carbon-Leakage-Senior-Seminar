# `calibrated/`: real 2023 data for the Western grid (v2)

Built by `python build_data.py --year 2023` (code in `src/leakage/build/`). Raw downloads are cached in `data/raw/2023/` (git-ignored). `sources.json` gives each file's URL, sha256 and download date, and `build_report.json` records what the build dropped, filled or reconciled.

**Status: calibrated.**
- **The first attempt failed:** with free trade between regions, the model imported far too much power into California (`results/2023/calibration-first-attempt/`).
- **The second attempt passed every out-of-sample target** (`results/2023/calibration/`). Two additions were written down before it ran:
  - line hurdles × an estimated trade-friction scale k\* = 2.180 (`lines.csv` `hurdle_usd_mwh`, config `data.hurdle_scale`)
  - a California must-run gas floor (`must_run.csv`)

## Size
- **3 regions:** CA (regulated), NW and SW.
- **96 periods:** 4 seasonal representative days of 24 hours, weighted 90, 92, 92 and 91 days.
- **78 generator bins.**
- **6 directed lines.**

## Sources

| What | Source |
|---|---|
| Plants: capacity, 2023 generation, heat rate, CO2 | EPA eGRID2023 rev2 (metric file): `GEN23` generators, `PLNT23` plant heat input and CO2 (CHP-adjusted) |
| Hourly demand, generation by fuel, interchange | EIA-930 six-month files for 2023 (Adjusted columns; no API key needed) |
| Fuel prices | EIA-923 2023 Schedule 2 fuel receipts: delivered cost weighted by MMBtu |
| Carbon price, $33/t | Mean of CARB's four 2023 joint-auction settlements: $27.85, $30.33, $35.20, $38.73 |
| Variable O&M | EIA AEO2023, Cost and Performance of New Generating Technologies, Table 1 |
| Forced-outage derate | PJM 2019–2023 GADS class averages (EFORd): steam 14.8%, CT 6.2%, CC 4.0%, diesel 8.0% |
| Calibration targets (`targets.json`) | CEC 2023 Total System Electric Generation (imports); CAISO DMM 2023 Annual Report ($63/MWh day-ahead); eGRID (CO2, generation) |

## Choices

1. **Regions are groups of balancing authorities (BAs)**, so plants, load and interchange share one boundary.
   - The NW/SW split follows the CEC's import regions, using each BA's main state.
   - **CA:** CISO, BANC, LDWP, TIDC, IID.
   - **NW:** BPAT, PACW, PGE, PSEI, SCL, TPWR, AVA, AVRN, CHPD, DOPD, GCPD, GRID, IPCO, NWMT, WAUW, WWA, GWA.
   - **SW:** AZPS, SRP, TEPC, PNM, EPE, WALC, NEVP, PACE, PSCO, WACM, DEAA, GRIF, HGMA.
   - EIA-930's own region labels differ: they put NEVP, PACE, PSCO and WACM in NW.
2. **Out-of-state plants inside California BAs count as CA plants.** That's 11.8 TWh in 2023:
   - Intermountain coal in Utah (LDWP), 4.4 TWh
   - Desert Star gas in Nevada
   - several AZ/NV solar plants

   They pay their own emission rate, as in CARB's books. California plants in other BAs (2.8 TWh, e.g. Sutter gas in WALC) count as imports.
3. **Time is Pacific Standard Time, hour-beginning.** Each season's representative day is the hourly mean, which preserves seasonal energy but smooths peaks.
4. **Plant bins:** fossil plants are grouped by region × tech (coal, gas CC, gas CT, gas steam, oil) into at most 5 capacity-quintile bins, ordered by annual marginal cost.
   - Bin heat rate and CO2 rate are generation-weighted plant values, passed as `co2_rate`.
   - Capacity is nameplate × (1 − EFORd).
   - Invalid heat rates (no 2023 generation, or outside 5.5–20 MMBtu/MWh) get the regional median, with the CO2 rate recomputed from it.
5. **Every sector is included, industrial CHP too.** With all sectors, eGRID's 2023 generation in the CA BAs is 225.2 TWh, against EIA-930's 224.6 TWh.
   - NW and SW reconcile within 7% and 4%.
   - Storage (pumped hydro, batteries) and retired or out-of-service generators are left out.
6. **Profiles:**
   - Wind and solar use the EIA-930 regional hourly shape, scaled to eGRID annual energy.
   - Nuclear is flat within each season.
   - Geothermal, biomass and other run flat at their eGRID annual capacity factor.
   - **Hydro is a must-run part** (each season's lowest hour) **plus a flexible part** with a per-season budget (`budgets.csv`).
7. **Fixed profiles netted from load:**
   - Net imports from outside the West: Canada, Mexico and the DC ties to the Eastern grid.
   - The within-day shape of EIA-930 "other". In California this is battery storage: CISO's "other" runs from −4.1 GW at midday to +4.6 GW in the evening.
8. **Gas prices vary by season** (`fuel_prices.csv`). California's winter price was $15.55/MMBtu, during the early-2023 Western gas spike; the rest of the year was about $5.5–6.
   - Coal is priced per plant from its own receipts. Plants with withheld costs, which includes all NW coal, use the regional or West-wide average.
9. **Line limits are the largest observed hourly net flow between regions, by direction** (EIA-930 interchange, one reporting side per BA pair).

   | Line | Limit (MW) |
   |---|---|
   | NW→CA | 7,053 |
   | SW→CA | 7,160 |
   | CA→NW | 3,553 |
   | CA→SW | 3,332 |
   | NW→SW | 2,438 |
   | SW→NW | 2,625 |

   WECC 2026 path ratings, for comparison: COI 4,800 plus PDCI 3,220 N→S; West of Colorado River 12,250; IPP DC 2,400.

## Fixes after the v2 review (2026-12-09)
An independent review of the pipeline found these issues, all now fixed:
- **Gaps in balancing-authority data are interpolated over time, not counted as zero.** One missing CISO gas hour had made the fall must-run floor 1.25 GW instead of 4.87 GW.
- **Plants with more than one fossil technology** (e.g. coal steam plus gas turbines, or a combined cycle plus peakers) get per-technology heat and CO2 rates from EIA-923 Page 1: fuel for electricity ÷ net generation, CO2 = fuel × EPA factor. That's 50 plants and 48.6 TWh. Before, gas units at coal plants inherited coal CO2 rates.
- **An invalid heat rate is filled with the region × tech median, and its CO2 rate is derived from that same heat rate.** Every fossil bin now has a physical CO2 per MMBtu (gas 0.052–0.054, coal and petcoke 0.092–0.102).
- **Petroleum coke** is grouped with coal: fuel class, price and EPA factor.
- **Out-of-service units that generated in 2023** are kept.
- **Fallback prices** are MMBtu-weighted West-wide averages.
- **The physical import target** subtracts California's net imports from outside the West (Mexico), so it matches the model's line-flow imports: 41.0 TWh.

## Departures from the v2 plan (all sourced)
- **Fuel prices:** from EIA-923 receipts, not the EIA state tables. They're plant-level, monthly and cover coal and gas alike.
- **VOM:** from EIA AEO2023, not NREL ATB.
- **Outage derate:** from PJM's published GADS class averages, because NERC's fleet brochures aren't public.
