![AI-Driven Debt Recovery & Collections Strategy Optimisation](assets/hero.svg)

# AI-Driven Debt Recovery & Collections Strategy Optimisation

**Who to contact, how intensively, and what it is worth.**

A Strategy & Operations project on 30,000 credit card customers (behaviour Apr-Sep 2005, default outcome Oct 2005, currency NT$). It follows the full operating flow: raw data, SQL extraction, cleaning and validation, EDA, customer segmentation, repayment propensity model, collection strategy design, simulation, A/B test design, financial impact, and a Streamlit executive dashboard.

> **Honest framing:** this is credit card data, not loan data. The workflow is the same one a loan collections team runs. Every treatment cost, uplift, and loss-given-default figure is a **stated scenario assumption**, not a measurement. The powered A/B test design is how those assumptions get replaced with real numbers before rollout.

---

## Headline numbers

| KPI | Value |
|---|---:|
| Customers | 30,000 |
| Default rate next month | **22.12%** (6,636 customers) |
| September balance at risk | **NT$1,537.4m** |
| Balance held by customers who defaulted | NT$322.0m |
| Customers 2+ months delayed in September | 3,130, defaulting at **69.6%** |
| Customers current in September | 23,182, defaulting at 13.8%, holding 80.6% of balance |
| Champion model (HistGradientBoosting) | **ROC AUC 0.777**, PR AUC 0.557 on holdout |
| Strongest simple rule (months delayed 2+) | ROC AUC 0.703 |
| Recommended queue (segments 2-6, positive value) | 11,688 customers |
| Expected net benefit, recommended queue | **NT$11.35m** under stated assumptions |
| Top 3,000 contacts capture | **NT$8.94m net** - about 79% of value from 26% of contacts |

**The operating equation**

```text
Expected net benefit of contact
  = P(default) x balance at risk x loss given default x treatment uplift
    - contact cost
```

Rank the queue by that number, match treatment intensity to segment, leave healthy self-cure customers alone, and prove uplift with an A/B test before scaling.

---

## Workflow

```mermaid
flowchart TD
    A[Raw customer and credit data] --> B[SQL data extraction]
    B --> C[Data cleaning and validation]
    C --> D[Exploratory data analysis]
    D --> E[Customer segmentation]
    E --> F[Repayment propensity model]
    F --> G[Collection strategy design]
    G --> H[Strategy simulation and A/B testing]
    H --> I[Financial impact analysis]
    I --> J[Streamlit executive dashboard]
    J --> K[Strategic recommendations]
```

---

## What the data says

![Default rate by September repayment status](assets/pay0_default_rate.png)

1. **Delinquency status is the story.** September status 2+ months delayed defaults at 69.6%; current customers at 13.8%.
2. **Repeat delinquency beats a single snapshot.** Months delayed 2+ in the last 6 months is the strongest simple signal (correlation about 0.40 with default).
3. **Utilisation matters second.** Over-limit customers default at 30.1%; 80-100% utilisation at 25.5%; 0-20% at 16.7%.
4. **Paying nothing is a red flag.** Customers who paid 0 against the prior bill default at about 45%.
5. **Risk ranking and money ranking differ.** Low-limit customers default more often but owe less each. A queue sorted only by risk misses the money; a queue sorted only by balance wastes agent time. Expected net benefit prices both.
6. **Balances grew into September** (average bill NT$38,872 in April to NT$51,223 in September) while average payments stayed near NT$5,000.

![Monthly bill and payment trend](assets/monthly_bill_payment_trend.png)

**Data quality:** no missing values, no duplicate customers, clean 0/1 target. Undocumented education codes (345 customers) and marriage codes (54) are grouped as Others, never guessed. Negative September bills (590) are credit balances and are kept and flagged. Customers over their limit (2,115) are a real operations signal, not an error.

**Zero-balance anomaly:** 2,598 customers owe nothing in September yet 24.7% default next month, mostly flagged 1 month delayed on a prior cycle or with no consumption. Operations rule: do not spend agent-call money where current balance at risk is zero - digital monitoring only. The expected-value queue does this automatically.

---

## Customer segmentation

Rule-based operating buckets an operations team can staff, script, and measure: latest repayment status first, then history, then utilisation.

| Segment | Customers | Default rate | Exposure share | Treatment |
|---|---:|---:|---:|---|
| 1 Healthy / self-cure likely | 14,831 | 10.7% | 34.8% | No collections contact; in-app autopay nudge |
| 2 High-utilisation revolver | 5,100 | 14.6% | 37.7% | Digital reminder + autopay / payment-date offer |
| 3 Recovered but fragile | 3,251 | 26.9% | 8.2% | Digital + SMS early reminder |
| 4 Early delinquency (1 month) | 3,688 | 33.9% | 6.5% | Digital + agent call where value justifies it |
| 5 Delinquent (2 months) | 2,667 | 69.1% | 11.3% | Agent call + payment-plan offer |
| 6 Severe delinquency (3+ months) | 463 | 71.9% | 1.6% | Intensive call + hardship / restructure review |

![Segment default rate and exposure](assets/segment_default_exposure.png)

Default rate rises monotonically from 10.7% to 71.9%. Healthy + high-utilisation customers hold 72.4% of balance but only 35.2% of defaults. Delinquent + severe are 10.4% of customers and 32.8% of defaults. **Agent capacity belongs in segments 4-6; segment 2 needs prevention at digital cost; segment 1 needs no collections contact.**

---

## Repayment propensity model

Target: default next month. Repayment propensity = 1 - P(default). Features are behaviour and balance only - **sex, education, marriage, and age are never used to target treatment**. Every customer in the queue is scored out-of-fold, so nobody is scored by a model trained on them.

| Model (holdout, 6,000 customers) | ROC AUC | PR AUC | Brier | Recall @ top 20% | Precision @ top 20% |
|---|---:|---:|---:|---:|---:|
| Base rate (no model) | 0.500 | 0.221 | 0.172 | 0.215 | 0.238 |
| Simple rule: months delayed 2+ | 0.703 | 0.444 | 0.163 | 0.453 | 0.501 |
| Logistic regression (raw) | 0.706 | 0.492 | 0.147 | 0.480 | 0.531 |
| Logistic regression (engineered) | 0.765 | 0.523 | 0.139 | 0.500 | 0.553 |
| **HistGradientBoosting (engineered)** | **0.777** | **0.557** | **0.136** | **0.503** | **0.557** |
| RandomForest (engineered) | 0.780 | 0.562 | 0.135 | 0.510 | 0.564 |

HistGradientBoosting is the champion: RandomForest is a fraction ahead on AUC, but gradient boosting retrains faster monthly, handles missing payment ratios natively, and calibrates well - and calibrated probabilities matter because they feed directly into money calculations. The riskiest decile defaults at 68.7% against a 22.1% portfolio rate.

![Model calibration by risk decile](assets/model_calibration.png)

**Capacity insight:** contacting the riskiest 20% by probability captures about 51% of defaults but only about 18% of balance. Contacting the top 20% by expected loss captures about 55% of balance and 77% of expected loss. A team paid on recovered money queues by expected value, with a hardship override for vulnerable customers regardless of rank.

---

## Strategy, simulation, and A/B testing

**Queue rule:** segments 2-6 only, positive expected net benefit only, best value first. Segment 1 is excluded from collections contact by design. Contact cadence caps, a hardship override, and a no-demographic-targeting rule sit around the queue.

**Monte Carlo simulation** (segments 3-6, 1,000 paired runs, assumed uplift): median about 372 avoided defaults and about NT$9.02m net benefit. This proves the arithmetic under assumptions - it does **not** prove the uplift. If real uplift is zero, the team spends contact cost and recovers nothing extra.

![Monte Carlo net benefit](assets/monte_carlo_net_benefit.png)

**A/B test design**

| Design choice | Decision |
|---|---|
| Population | Segments 3-6: 10,069 customers, 42.7% baseline default |
| Randomisation | Customer level, stratified by segment and balance band |
| Control / Treatment | Business as usual / segment treatment from the priority queue |
| Primary metric | Default next month; NT$ recovered per customer |
| Guardrails | Complaints, opt-outs, attempts per customer, hardship referrals |
| Power | 3-point reduction needs about **4,226 customers per arm** - fits in one eligible pool. 2-point needs about 9,542 per arm - needs more cycles |
| Decision rule | Roll out only if the reduction excludes zero, net benefit per contacted customer is positive, and no guardrail breaches |

Assumed uplift implies about a 3.7-point absolute reduction in segments 3-6, so a test powered for 3 points is the right size: big enough to catch the expected effect, honest enough to kill the strategy if the effect is not real. **Measure incremental cure, not raw repayment** - raw repayment rewards contacting people who would have paid anyway.

---

## Financial impact (scenario)

Assumptions: loss given default 60% of September balance; unit contact cost NT$5 / 30 / 50 / 180 / 350 / 700 by segment; relative uplift 1% / 4% / 6% / 8% / 10% / 12% by segment.

| Capacity scenario | Customers | Expected avoided defaults | Gross (NT$m) | Cost (NT$m) | Net (NT$m) |
|---|---:|---:|---:|---:|---:|
| Top 3,000 by expected net benefit | 3,000 | 148 | 9.74 | 0.80 | **8.94** |
| Top 6,000 by expected net benefit | 6,000 | 220 | 11.70 | 1.17 | **10.52** |
| All positive-value (segments 2-6) | 11,688 | 301 | 12.92 | 1.57 | **11.35** |

![Capacity scenarios](assets/capacity_scenarios.png)

**Break-even:** each segment needs only a small relative reduction in default probability to cover contact cost - about 0.3% in segments 1-2 to about 3.4% in segment 6. Contact cost is not the risk. The risk is agent time spent on customers who would have cured anyway, which is why incremental measurement matters more than cheap contact. Even at half the assumed uplift and 40% loss given default, scenario net benefit stays positive.

---

## Strategic recommendations

**Now (this cycle)**

1. Work the queue by expected net benefit, not balance alone or risk alone. Start with the top 3,000 if capacity is tight.
2. Segments 5-6 first for agent time: payment-plan and hardship conversations, not reminder scripts.
3. Segment 4 digital-first; agent call only where expected value is positive.
4. Segment 2 prevention at digital cost: autopay enrolment and payment-date alignment. It holds 37.7% of balance at a 14.6% default rate - stopping roll-forward here is the cheapest money in the portfolio.
5. Segment 1: no collections contact. Protect self-cure behaviour and the relationship.

**Next (prove it)**

6. Run the stratified A/B test on segments 3-6 before full rollout.
7. Weekly operating dashboard: contact rate, right-party contact rate, promise-to-pay rate, promise kept rate, cure rate by segment, roll rate between segments, cost per cure, net recovery per agent hour, complaints, opt-outs.

**Later (scale it)**

8. Refresh propensity monthly; monitor calibration and segment migration, not just AUC.
9. Collect the missing operating data: contact history, promise-to-pay, payment-plan adherence, recovery amounts, hardship flags.
10. Replace every assumption with a measured value: real agent cost, real uplift by segment, real loss given default.

---

## Run it

Open the `AI-Driven-Debt-Recovery-Collections-Strategy-Optimisation` folder in VS Code. Files sit directly inside it.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Notebook (94 cells, fully executed):

```text
ai_driven_debt_recovery_collections_strategy.ipynb
```

Streamlit executive dashboard:

```powershell
streamlit run app.py
```

Dashboard tabs: Executive overview, Segments, Priority queue (CSV download), Strategy simulator (live assumption sliders + Monte Carlo), A/B test planner, Recommendations.

## Files

| File | Job |
|---|---|
| `ai_driven_debt_recovery_collections_strategy.ipynb` | Main in-depth notebook: SQL, cleaning, EDA, segmentation, model, strategy, simulation, A/B design, finance, recommendations |
| `app.py` | Streamlit executive dashboard with live strategy assumptions |
| `credit_card_clients.xls` | Source data: 30,000 customers |
| `sql_extraction.sql` | SQL extraction queries used in the notebook (SQLite; ports to BigQuery / Snowflake / Redshift) |
| `data_dictionary.md` | Column definitions, codes, derived fields, honest limits |
| `requirements.txt` | Python packages |
| `assets/` | README hero banner and charts generated by the notebook |
| `outputs/segment_summary.csv` | Segment customers, default rate, exposure |
| `outputs/model_comparison.csv` | Baseline ladder and model metrics |
| `outputs/model_calibration_by_decile.csv` | Predicted vs actual default by risk decile |
| `outputs/customer_priority_queue.csv` | Ranked queue: 11,688 customers with treatment and expected value |
| `outputs/strategy_financial_scenario.csv` | Segment economics and break-even uplift |
| `outputs/capacity_scenarios.csv` | Top 3,000 / 6,000 / all positive-value scenarios |
| `outputs/ab_test_power_plan.csv` | A/B sample sizes by detectable reduction |

## Limits

- 2005 Taiwan credit card data, one outcome month: no time-based validation, no roll-rate history.
- Balance at risk is the September statement balance, not total arrears - the dataset has no arrears field.
- No contact history, promise-to-pay, income, employment, or recovery data. Real collections outcomes depend heavily on exactly those fields.
- Every NT$ benefit figure is a scenario under stated assumptions until the A/B test measures uplift.

**Interview defence in one line:** "I segmented customers into operating buckets, scored repayment propensity with an out-of-fold model that beats the strongest simple rule, ranked the collections queue by expected net benefit instead of risk alone, and designed a powered A/B test to prove uplift before rollout - with every financial number labelled as a scenario until that test runs."
