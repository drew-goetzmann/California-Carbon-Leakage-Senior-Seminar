# Calibration report (Calibrated data (2023))

**PASS: every target is within its band.**

**Estimated trade-friction scale k = 2.180**: the published line hurdles times k reproduce California's physically measured 2023 net imports (41,011 GWh; model 40,926 GWh at phi = 0.0). That target is used up; the table below is out-of-sample. Imports are a step function of k, so the target falls between two plateaus; the closer one is used ({'k_lo': 2.18049271493328, 'imports_lo_gwh': 41731.868165601016, 'k_hi': 2.1804927149378273, 'imports_hi_gwh': 40925.97823066001}).

Pre-registered rule: a target passes if its 2023 value lies within the model's range over phi in [0.0, 0.25, 0.5, 1.0], widened by 15% on each side. Reference case: first_deliverer at d = 0.428 and $33/t.

| Target | 2023 actual | Model min | Model max | Pass | Miss beyond band |
|---|---|---|---|---|---|
| CA demand-weighted price ($/MWh) | 63.0 | 67.1 | 73.4 | yes |  |
| CO2, CA (kt) | 42,533.4 | 21,145.4 | 39,156.3 | yes |  |
| CO2, NW (kt) | 37,826.8 | 33,034.5 | 46,683.7 | yes |  |
| CO2, SW (kt) | 141,041.0 | 137,287.2 | 149,860.6 | yes |  |
| Generation, CA gas (GWh) | 93,518.9 | 46,936.3 | 93,787.9 | yes |  |
| Generation, CA geothermal (GWh) | 11,719.8 | 11,719.9 | 11,719.9 | yes |  |
| Generation, CA hydro (GWh) | 31,735.4 | 31,735.3 | 31,735.3 | yes |  |
| Generation, CA nuclear (GWh) | 17,718.4 | 17,718.4 | 17,718.4 | yes |  |
| Generation, CA solar (GWh) | 45,305.4 | 45,305.4 | 45,305.4 | yes |  |
| Generation, CA wind (GWh) | 14,454.8 | 14,454.8 | 14,454.8 | yes |  |
| Generation, NW coal (GWh) | 16,201.9 | 13,178.3 | 18,560.6 | yes |  |
| Generation, NW gas (GWh) | 49,085.4 | 49,261.1 | 65,449.0 | yes |  |
| Generation, NW hydro (GWh) | 106,000.5 | 106,000.6 | 106,000.6 | yes |  |
| Generation, NW wind (GWh) | 21,946.1 | 21,946.2 | 21,946.2 | yes |  |
| Generation, SW coal (GWh) | 82,508.2 | 80,657.3 | 83,083.7 | yes |  |
| Generation, SW gas (GWh) | 121,354.0 | 127,674.6 | 150,543.0 | yes |  |
| Generation, SW nuclear (GWh) | 31,522.6 | 31,522.6 | 31,522.6 | yes |  |
| Generation, SW solar (GWh) | 22,022.7 | 22,022.7 | 22,022.7 | yes |  |
| Generation, SW wind (GWh) | 38,839.2 | 38,839.2 | 38,839.2 | yes |  |

## Secondary (not scored)

- CA net imports measured physically by EIA-930 (same boundary as the model): 41,011 GWh. CEC's figure, adjusted to the model's boundary: 56,553 GWh (contract-based accounting). Model at each phi: 0.0: 40,926, 0.25: 62,848, 0.5: 86,915, 1.0: 87,778 GWh.
- CEC's NW / SW import split: 15,925 / 49,593 GWh.
- At the published hurdles (k = 1), 4 of 20 targets fail: CA net imports (GWh) (56,553 vs model 72,238 to 96,590); CO2, CA (kt) (42,533 vs model 17,755 to 27,053); Generation, CA gas (GWh) (93,519 vs model 38,185 to 62,476); Generation, SW gas (GWh) (121,354 vs model 149,904 to 156,597).

- Model annual line flows (GWh) at each phi:

```
           0.00     0.25     0.50     1.00
CA->NW      0.0      0.0      0.0      0.0
NW->CA    964.0   6027.0  27067.0  27929.0
CA->SW      0.0      0.0      0.0      0.0
SW->CA  39962.0  56821.0  59848.0  59848.0
NW->SW      0.0      0.0      0.0      0.0
SW->NW    261.0   2226.0   5670.0   5670.0
```
