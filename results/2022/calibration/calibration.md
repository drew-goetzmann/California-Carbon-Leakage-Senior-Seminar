# Calibration report (Calibrated data (2022))

**FAIL: 5 of 20 targets are outside their band. Stopping here (no tuning).**

Pre-registered rule: a target passes if its 2022 value lies within the model's range over phi in [0.0, 0.25, 0.5, 1.0], widened by 15% on each side. Reference case: first_deliverer at d = 0.428 and $28/t.

| Target | 2022 actual | Model min | Model max | Pass | Miss beyond band |
|---|---|---|---|---|---|
| CA net imports (GWh), physical | 65,924.1 | 60,799.2 | 95,485.7 | yes |  |
| CA demand-weighted price ($/MWh) | 90.0 | 77.4 | 80.9 | yes |  |
| CO2, CA (kt) | 46,868.3 | 32,117.1 | 46,074.8 | yes |  |
| CO2, NW (kt) | 32,375.0 | 38,090.2 | 42,281.3 | **no** | 0% |
| CO2, SW (kt) | 151,622.6 | 169,872.0 | 180,690.4 | yes |  |
| Generation, CA gas (GWh) | 95,219.8 | 55,684.1 | 89,213.4 | yes |  |
| Generation, CA geothermal (GWh) | 11,551.5 | 11,551.5 | 11,551.5 | yes |  |
| Generation, CA hydro (GWh) | 16,947.1 | 16,947.2 | 16,947.2 | yes |  |
| Generation, CA nuclear (GWh) | 17,593.3 | 17,593.3 | 17,593.3 | yes |  |
| Generation, CA solar (GWh) | 43,632.6 | 43,632.7 | 43,632.7 | yes |  |
| Generation, CA wind (GWh) | 15,084.8 | 15,084.8 | 15,084.8 | yes |  |
| Generation, NW coal (GWh) | 15,676.5 | 19,197.9 | 19,334.6 | **no** | 4% |
| Generation, NW gas (GWh) | 38,480.9 | 46,421.9 | 56,627.6 | **no** | 3% |
| Generation, NW hydro (GWh) | 129,438.0 | 129,438.4 | 129,438.4 | yes |  |
| Generation, NW wind (GWh) | 21,025.8 | 21,025.8 | 21,025.8 | yes |  |
| Generation, SW coal (GWh) | 97,840.1 | 145,041.2 | 147,044.8 | **no** | 26% |
| Generation, SW gas (GWh) | 108,557.4 | 44,557.3 | 67,034.5 | **no** | 29% |
| Generation, SW nuclear (GWh) | 31,942.8 | 31,942.8 | 31,942.8 | yes |  |
| Generation, SW solar (GWh) | 18,392.6 | 18,392.6 | 18,392.6 | yes |  |
| Generation, SW wind (GWh) | 40,355.2 | 40,355.3 | 40,355.3 | yes |  |

## Secondary (not scored)

- CA net imports measured physically by EIA-930 (same boundary as the model): 65,924 GWh. CEC's figure, adjusted to the model's boundary: 74,479 GWh (contract-based accounting). Model at each phi: 0.0: 60,799, 0.25: 73,178, 0.5: 94,595, 1.0: 95,486 GWh.
- CEC's NW / SW import split: 34,180 / 49,782 GWh.
- At the published hurdles (k = 1), 9 of 20 targets fail: CA net imports (GWh), physical (65,924 vs model 84,474 to 110,798); CA demand-weighted price ($/MWh) (90 vs model 73 to 78); CO2, CA (kt) (46,868 vs model 25,682 to 37,030); CO2, NW (kt) (32,375 vs model 41,537 to 44,274); Generation, CA gas (GWh) (95,220 vs model 41,683 to 65,538); Generation, NW coal (GWh) (15,676 vs model 19,401 to 19,449); Generation, NW gas (GWh) (38,481 vs model 54,364 to 59,571); Generation, SW coal (GWh) (97,840 vs model 147,028 to 147,886); Generation, SW gas (GWh) (108,557 vs model 58,101 to 78,312).

- Model annual line flows (GWh) at each phi:

```
           0.00     0.25     0.50     1.00
CA->NW      0.0      0.0      0.0      0.0
NW->CA  35609.0  43328.0  48337.0  48575.0
CA->SW      0.0      0.0      0.0      0.0
SW->CA  25190.0  29850.0  46258.0  46911.0
NW->SW   2240.0   1242.0   2760.0   2760.0
SW->NW    176.0    519.0   3299.0   3456.0
```
