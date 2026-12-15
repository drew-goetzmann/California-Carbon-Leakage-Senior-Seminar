# MATH: formulation and propositions

The math behind the code. Docstrings in `src/leakage/` cite the equation numbers here, and the test that checks each proposition is named in parentheses.

## 1. Sets and data

**Regions and generators**
- R is the set of regions. CA ∈ R is the regulated region, and O = R \ {CA} is everything else.
- G is the set of generators, with r(g) the region of generator g.
- G_r is the set of generators in region r. G_O is the set of generators outside CA.

**Lines and periods**
- L is the set of directed lines ℓ = (from, to), each with a limit F_ℓ.
- T is the set of periods, with weights w_t (the number of days each representative hour stands for).
- B is the set of day blocks used for energy budgets. T_b ⊂ T is the set of periods in block b.

**Generator data**
- Cost: c_g = heat rate × fuel price + VOM, in $/MWh. With fuel prices that vary by block (v2, `fuel_prices.csv`), cost varies by period: c_{g,t}. Everything below holds with c_{g,t} in place of c_g.
- Emission rate: e_g = heat rate × fuel CO2 factor, in tCO2/MWh. In v2 it's the observed eGRID rate (`co2_rate`).
- Capacity: K_g.
- Availability: a_{g,t} ∈ [0, 1].
- Energy budget: H_{g,b}, in MWh per representative day of block b (used for hydro). It can differ by block (v2, `budgets.csv`).
- Must-run floor (v2, `must_run.csv`): M_{k,t} in MW for a group k of generators G_k (a region's units of one fuel).

**Demand and penalties**
- D_{r,t} is demand in region r and period t.
- V is the value of lost load.
- ε is the wheeling charge on line flows: a tie-breaker of $0.01/MWh.
- h_ℓ ≥ 0 is the hurdle on line ℓ (v2): trade friction in $/MWh. It equals the published dispatch hurdles times the friction scale k (`data.hurdle_scale`). Hurdle payments are kept separate from generation cost. Social cost counts a share of them (`policy.trade_friction_in_social_cost`):
  - **all** (the v2 primary): social cost equals the LP objective at τ = τ_s, so the West-wide benchmark is the true social-cost optimum.
  - **excess:** counts 1 − 1/k, the part beyond published tariffs.
  - **none:** counts nothing, treating every payment as a transfer.

  Every run reports d\* under all three.

## 2. The LP

**Variables**
- p_{g,t} ≥ 0: output of generator g.
- f_{ℓ,t} ≥ 0: flow on line ℓ.
- s_{r,t} ≥ 0: unserved load.
- In `first_deliverer` only:
  - x_{g,t} ≥ 0 for g ∈ G_O: imports claimed from plant g.
  - u_t ≥ 0: unspecified imports.

**Objective and constraints**

```
min  Σ_t w_t [ Σ_g c_g p_{g,t} + V Σ_r s_{r,t} + Σ_ℓ (ε + h_ℓ) f_{ℓ,t} ]  +  τ·A       (1)

s.t. Σ_{g∈G_r} p_{g,t} + Σ_{ℓ: to=r} f_{ℓ,t} − Σ_{ℓ: from=r} f_{ℓ,t} + s_{r,t} = D_{r,t}   [λ_{r,t}]   (2)
     p_{g,t} ≤ a_{g,t} K_g                                                    [μ_{g,t}]   (3)
     Σ_{g∈G_k} p_{g,t} ≥ M_{k,t}         (v2 must-run, when given)            [π_{k,t}]   (3b)
     Σ_{t∈T_b} p_{g,t} ≤ H_{g,b}                                              [ω_{g,b}]   (4)
     f_{ℓ,t} ≤ F_ℓ                                                            [η_{ℓ,t}]   (5)
```

**Imports into CA** are gross flows:

```
I_t = Σ_{ℓ: to=CA} f_{ℓ,t}                                                                (6)
```

**Accounting term A** (tCO2), by regime:

```
none:              A = 0                                                                  (7a)
ca_only:           A = Σ_t w_t Σ_{g∈G_CA} e_g p_{g,t}                                     (7b)
first_deliverer:   A = (7b) + Σ_t w_t [ Σ_{g∈G_O} e_g x_{g,t} + d·u_t ]                   (7c)
                   with  Σ_{g∈G_O} x_{g,t} + u_t = I_t                                    (8)
                         x_{g,t} ≤ φ·p_{g,t}                                              (9)
west_wide:         A = Σ_t w_t Σ_g e_g p_{g,t}                                            (7d)
```

**Cap mode.** Drop the τ·A term from (1) and add the constraint A ≤ C, with dual τ.   (10)

**Real emissions** are E = Σ_t w_t Σ_g e_g p_{g,t}, split into E_CA and E_O by region.

## 3. Why one LP is the market equilibrium

Each market participant solves its own optimization problem:
- **Each generator** maximizes Σ_t w_t (λ_{r(g),t} − c_g − τ·κ_g) p_{g,t} subject to (3) and (4). Here κ_g is the compliance rate it faces at the margin.
- **Each utility** buys enough to meet its fixed demand.
- **The grid operator** allocates line capacity to maximize Σ (λ_to − λ_from − ε) f subject to (5).

Stack all of these KKT conditions together with market clearing (2), and you get exactly the KKT system of (1)–(5). The LP is convex, so KKT conditions are equivalent to optimality. That means the competitive equilibrium is the LP's solution, and the dual λ is the market price.

CLH make the same argument for their model: the competitive equilibrium of all three programs "can also be obtained by maximizing total social welfare" subject to capacity, transmission and emissions constraints (CLH §3.2, p. 14). Their model (CLH §2) adds demand curves and bilateral contracts. For background on complementarity models, see Gabriel et al. (2013).

**Uniqueness, and why the tests use tolerances.** CLH prove that each firm's generation and total emissions are unique, but only for strictly convex quadratic costs. Without that assumption only total sales, consumer surplus and welfare stay unique (CLH §3.3, pp. 14–15; Theorem 3(b)–(c)). Our costs are linear, so the LP can have alternative optima: equal-cost dispatches that differ in which plant runs, and therefore in emissions. The optimal objective is still unique. That is why the tests check the objective tightly and check dispatch and emissions within tolerances (see `tests/`).

## 4. Propositions (the test covering each is in parentheses)

### P1. Prices are duals, and the merit order is complementary slackness. (T3)

Assume w_t = 1 for readability. For each unit, look at its total marginal cost c_g + τκ_g + ω_g. Its output falls into one of three cases:

| Output | Condition | Meaning |
|---|---|---|
| p = 0 | c_g + τκ_g + ω_g ≥ λ | Too expensive to run. |
| 0 < p < aK | c_g + τκ_g + ω_g = λ | Marginal: this unit sets the price. |
| p = aK | c_g + τκ_g + ω_g ≤ λ | Runs flat out and earns scarcity rent μ = λ − (c_g + τκ_g + ω_g). |

**Lines.** The line dual is η_{ℓ,t} = max(0, λ_to − λ_from − ε − ν_{ℓ,t}). Here ν_{ℓ,t} is the accounting charge on one more MWh delivered over ℓ:
- for a line into CA under `first_deliverer`, ν_t is the dual of (8), which equals τd when the marginal import is unspecified;
- for every other line or regime, it is 0.

When a line binds, its congestion rent equals the price spread minus ε and minus the charge.
**Hurdles (v2).** With trade friction, the line dual becomes η_{ℓ,t} = max(0, λ_to − λ_from − ε − h_ℓ − ν_{ℓ,t}). Two regions' prices can differ by up to ε + h_ℓ + ν with no flow at all: a no-trade band, from complementary slackness. The import charge τd and the hurdle h_ℓ are the same kind of term, a per-MWh wedge on the same flow variable. So part of the border wedge already exists before any carbon policy.

**Must-run (v2).** A binding floor (3b) has a dual π_{k,t} ≥ 0. Each member's effective marginal cost falls by π_{k,t}. A must-run unit can run while the price is below its own cost, because the floor pays the difference. T3 includes π.

**Tag rents.** Under `first_deliverer` with φ > 0, constraint (9) gives each out-of-state plant a dual ρ_{g,t} ≥ 0. It is the value importers place on being able to claim one more MWh of that plant's output. The plant's effective marginal cost becomes c_g + τκ_g + ω_g − φρ_{g,t}, and the table above holds with that term included. T3 checks this form.

### P2. A cap and a tax are equivalent. (T4)

The Lagrangian of the cap problem adds τ(A − C). If τ\* is the optimal multiplier, then minimizing the Lagrangian is the same as solving (1) with τ = τ\*. By strong LP duality, the two give the same dispatch.

One wrinkle: the optimal value V(C) is convex and piecewise linear in C. At its kinks, −∂V(C) is an interval, so a range of prices supports the same dispatch and the solver returns one of them. On the stylized data, for example, a $40 price maps to a cap whose dual is $39.04, and every price in [$39.04, $40.01] gives the same dispatch.

CLH find the same thing in their model. In their degenerate two-node example, the capacity, line and cap constraints all reduce to the same bound, so every CO2 price in [0, $60/t] supports one equilibrium (CLH Appendix B, pp. 28–29; see also §3.1, p. 14). Our cap–price interval is the LP version of that non-uniqueness, and T4 tests for it.

### P3. Reshuffling neutrality. (T5)

**Claim.** Let (p°, f°) solve `ca_only`. Suppose φ = 1 and clean out-of-state output covers imports in every period:

  Σ_{g∈G_O: e_g = 0} p°_{g,t} ≥ I°_t   for all t.

Then (p°, f°), with x assigning I°_t to zero-emission plants (x ≤ p°) and u = 0, solves `first_deliverer(d, 1)` for every d ≥ 0.

**Proof.**
1. Any (p, f) that is feasible for `ca_only` is also feasible for `first_deliverer` (take u = I).
2. At the same (p, f), the `first_deliverer` objective is greater than or equal to the `ca_only` objective, because the import term Σ e_g x + d·u is nonnegative.
3. So OPT_FD ≥ OPT_CA.
4. The constructed point is feasible for `first_deliverer` and has an import term of 0, so it attains OPT_CA.
5. Therefore it is optimal. ∎

**Implication.** When clean output can be claimed, d is irrelevant. This is "what no default rate can fix."

### P4. The efficient default rate (a second-best result). (E3–E4)

**Setup.** Take a period t in which one more MWh of California imports:
- displaces California output with cost c_CA and emission rate e_CA;
- is supplied by out-of-state units with cost c_O and emission rate m_t (the MER of imports).

**Two decision rules.**
- Under `first_deliverer(d, φ=0)`, California imports when c_O + τd < c_CA + τe_CA.
- The West-wide (first-best) rule at the same τ imports when c_O + τm_t < c_CA + τe_CA.

**Result.** These two rules agree for every possible (c_O, c_CA, e_CA) if and only if d = m_t.
- If d < m_t, California takes too many dirty imports (leakage).
- If d > m_t, it passes up clean imports.

**One flat d for all periods.** To first order, the best flat d is d\* ≈ m̄, the import-weighted mean of m_t. This is not exact, for three reasons:
- the margins are discrete;
- m_t itself changes with d;
- periods interact through the energy budgets.

The results compare d\* with m̄ to see how close they actually are.

**Why d\* can't reach first-best.** Even at d\*, out-of-state plants that serve their own load stay unpriced, so `first_deliverer` cannot reach `west_wide`. The "gap closed" metric measures how much of the way it gets.

## 5. Worked toy (oracle T1)

**Setup.** One hour, two regions, four plants.
- CA: demand 100 MW, met by CA gas (100 MW capacity, $30/MWh, 0.4 t/MWh).
- WEST: demand 60 MW. Three plants:
  - hydro: 60 MW, $0, 0 t/MWh
  - coal: 40 MW, $20, 1.0 t/MWh
  - old gas: 40 MW, $36, 0.6 t/MWh
- Lines: 60 MW each way.
- Carbon price: τ = $50/t.

| Rule | Imports | CA t | WEST t | Total t | Books t | Social cost at $50 |
|---|---|---|---|---|---|---|
| none | 40 | 24 | 40 | 64 | n/a | 5,800 |
| ca_only | 60 | 16 | 52 | 68 | 16 | 6,120 |
| first_deliverer, d = 0.428, φ = 0 | 40 | 24 | 40 | 64 | 41.12 | 5,800 |
| first_deliverer, d = 1.0, φ = 0 | 0 | 40 | 0 | 40 | 40 | 5,000 |
| first_deliverer, d = 1.0, φ = 1 | 60 | 16 | 52 | 68 | 16 | 6,120 |
| west_wide | 0 | 40 | 0 | 40 | 40 | 5,000 |

**Thresholds** (with φ = 0):
- Old gas gets imported (leakage) when 36 + 50d < 30 + 0.4·50 = 50, which means d < 0.28.
- Coal gets displaced, reproducing west_wide, when 20 + 50d > 50, which means d > 0.60.
- These match the efficient-rate logic of P4. The import margin is coal, which emits 1.0 t/MWh. The West's average emission rate is only 0.40.

**Prices under `ca_only`:**
- λ_CA = 50
- λ_WEST = 36
- line dual = 14 − ε = 13.99

## 6. Reading

| Source | Covers |
|---|---|
| Chong & Zak, ch. 15–17 | LP, simplex, duality |
| Chong & Zak, ch. 21–22 | KKT conditions, convexity |
| Boyd & Vandenberghe, §5.4–5.6 | price interpretation of duals, sensitivity |
| Bertsimas & Tsitsiklis, ch. 5 | parametric LP |
| Gabriel et al. (2013) | complementarity models of energy markets |
| CLH (2009 manuscript), §2–3, §4.2.3, Appendices A–B | the anchor paper's models, theorems, leakage/reshuffling results, proofs, and the non-unique CO2 price. |
