# Calibration report (Calibrated data (2023))

**FAIL: 5 of 20 targets are outside their band. Stopping here (no tuning).**

Pre-registered rule: a target passes if its 2023 value lies within the model's range over phi in [0.0, 0.25, 0.5, 1.0], widened by 15% on each side. Reference case: first_deliverer at d = 0.428 and $33/t.

| Target | 2023 actual | Model min | Model max | Pass | Miss beyond band |
|---|---|---|---|---|---|
| CA net imports (GWh) | 56,552.9 | 95,402.1 | 108,190.4 | **no** | 43% |
| CA demand-weighted price ($/MWh) | 63.0 | 62.1 | 66.3 | yes |  |
| CO2, CA (kt) | 42,529.2 | 13,692.5 | 18,049.6 | **no** | 51% |
| CO2, NW (kt) | 37,826.8 | 41,743.9 | 47,189.7 | yes |  |
| CO2, SW (kt) | 141,041.0 | 154,832.9 | 157,164.8 | yes |  |
| Generation, CA gas (GWh) | 93,435.1 | 27,156.4 | 39,890.7 | **no** | 51% |
| Generation, CA geothermal (GWh) | 11,719.8 | 11,719.9 | 11,719.9 | yes |  |
| Generation, CA hydro (GWh) | 31,113.3 | 31,113.0 | 31,113.0 | yes |  |
| Generation, CA nuclear (GWh) | 17,718.4 | 17,718.4 | 17,718.4 | yes |  |
| Generation, CA solar (GWh) | 45,305.4 | 45,305.4 | 45,305.4 | yes |  |
| Generation, CA wind (GWh) | 14,454.8 | 14,454.8 | 14,454.8 | yes |  |
| Generation, NW coal (GWh) | 15,711.1 | 16,807.7 | 17,177.2 | yes |  |
| Generation, NW gas (GWh) | 49,085.4 | 59,112.4 | 69,847.1 | **no** | 2% |
| Generation, NW hydro (GWh) | 104,015.8 | 104,015.7 | 104,015.7 | yes |  |
| Generation, NW wind (GWh) | 21,946.1 | 21,946.1 | 21,946.1 | yes |  |
| Generation, SW coal (GWh) | 82,508.2 | 81,897.7 | 83,701.5 | yes |  |
| Generation, SW gas (GWh) | 121,331.7 | 168,861.7 | 170,125.9 | **no** | 18% |
| Generation, SW nuclear (GWh) | 31,522.6 | 31,522.6 | 31,522.6 | yes |  |
| Generation, SW solar (GWh) | 22,022.7 | 22,022.8 | 22,022.8 | yes |  |
| Generation, SW wind (GWh) | 38,839.2 | 38,839.2 | 38,839.2 | yes |  |

## Secondary (not scored)

- CA net imports measured physically by EIA-930 (same boundary as the model): 40,583 GWh.
- CEC's NW / SW import split: 15,925 / 49,593 GWh.
- Model annual line flows (GWh) at each phi:

```
           0.00     0.25     0.50     1.00
CA->NW      0.0    396.0    396.0    396.0
NW->CA  33352.0  35703.0  44872.0  45865.0
CA->SW      0.0      0.0      0.0      0.0
SW->CA  62050.0  62686.0  62722.0  62722.0
NW->SW      0.0    854.0      0.0      0.0
SW->NW  20854.0  21327.0  22995.0  22241.0
```
