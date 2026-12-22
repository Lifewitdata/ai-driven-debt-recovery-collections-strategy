# Data Dictionary

Source file: `credit_card_clients.xls` - 30,000 credit card customers in Taiwan.
Behaviour months are April to September 2005. The outcome is default in October 2005.
All money values are New Taiwan dollars (NT$). One row = one customer.

| Column | Meaning |
|---|---|
| `ID` | Customer ID (1-30,000, unique) |
| `LIMIT_BAL` | Credit limit (NT$) |
| `SEX` | 1 = male, 2 = female. Context only - never used to target treatment |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others. Codes 0, 5, 6 are undocumented in the source and are grouped as Others (345 customers) |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others. Code 0 is undocumented and grouped as Others (54 customers) |
| `AGE` | Age in years. Context only - never used to target treatment |
| `PAY_0` | September 2005 repayment status |
| `PAY_2` | August 2005 repayment status |
| `PAY_3` | July 2005 repayment status |
| `PAY_4` | June 2005 repayment status |
| `PAY_5` | May 2005 repayment status |
| `PAY_6` | April 2005 repayment status |
| `BILL_AMT1` ... `BILL_AMT6` | Statement balance Sep ... Apr 2005 (NT$). Negative = credit balance / overpayment |
| `PAY_AMT1` ... `PAY_AMT6` | Payment amount Sep ... Apr 2005 (NT$) |
| `default payment next month` | Target: 1 = default in October 2005, 0 = did not default |

## Repayment status codes (`PAY_0` to `PAY_6`)

| Code | Meaning |
|---|---|
| -2 | No consumption that month |
| -1 | Paid duly (in full) |
| 0 | Revolving credit / minimum payment |
| 1 | Payment delay of 1 month |
| 2 | Payment delay of 2 months |
| ... | ... |
| 8 | Payment delay of 8+ months |

## Derived columns built in the notebook

| Column | Definition |
|---|---|
| `balance_at_risk` | `max(BILL_AMT1, 0)` - September statement exposure proxy. It is not total arrears; the dataset has no arrears field |
| `utilisation_1` | `BILL_AMT1 / LIMIT_BAL` |
| `months_delayed_2plus` | Count of the 6 months with repayment status >= 2 |
| `payment_ratio_1` | `PAY_AMT1 / BILL_AMT2`, clipped to [0, 3] |
| `p_default` | Model probability of default next month (out-of-fold) |
| `repayment_propensity` | `1 - p_default` |
| `expected_loss` | `p_default x balance_at_risk x loss_given_default` (assumption) |
| `expected_net_benefit` | `expected_loss x assumed_relative_uplift - unit_contact_cost` (assumptions) |

## Honest limits

- This is credit card data, not loan data. The workflow (segment, score, prioritise,
  treat, test, measure) is the same one a loan collections team runs.
- One outcome month only, so there is no time-based validation and no roll-rate history.
- No contact history, promise-to-pay, income, employment, or recovery-amount fields.
  Real collections outcomes depend heavily on exactly those fields.
- Treatment costs, uplift, and loss given default are stated scenario assumptions,
  not measurements. The A/B test design in the notebook is how they get replaced
  with measured values.
