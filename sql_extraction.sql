-- =====================================================================
-- AI-Driven Debt Recovery & Collections Strategy Optimisation: SQL data extraction
-- =====================================================================
-- The notebook loads credit_card_clients.xls into an in-memory SQLite
-- table called raw_credit_card_clients and runs these queries, so the
-- extraction step is real SQL, not a screenshot of SQL.
-- The same logic ports directly to BigQuery / Snowflake / Redshift:
-- only the table name changes.
--
-- Grain: one row per customer. Behaviour Apr-Sep 2005, outcome Oct 2005.
-- PAY_0 = Sep 2005 repayment status, PAY_2 = Aug, ..., PAY_6 = Apr.
-- BILL_AMT1 = Sep statement balance (NT$), PAY_AMT1 = Sep payment (NT$).
-- =====================================================================

-- Q1. Portfolio size and headline default rate -------------------------
SELECT
    COUNT(*)                                   AS customers,
    SUM("default payment next month")          AS defaults_next_month,
    AVG("default payment next month")          AS default_rate,
    SUM(CASE WHEN BILL_AMT1 > 0 THEN BILL_AMT1 ELSE 0 END)
                                               AS september_balance_at_risk_nt
FROM raw_credit_card_clients;

-- Q2. Default rate and exposure by latest repayment status (PAY_0) ----
-- PAY_0 codes: -2 no consumption, -1 paid duly, 0 revolving / minimum,
-- 1 = 1 month delay, 2 = 2 months delay, ... 8 = 8+ months delay.
SELECT
    PAY_0,
    COUNT(*)                                   AS customers,
    AVG("default payment next month")          AS default_rate,
    SUM(CASE WHEN BILL_AMT1 > 0 THEN BILL_AMT1 ELSE 0 END)
                                               AS balance_at_risk_nt
FROM raw_credit_card_clients
GROUP BY PAY_0
ORDER BY PAY_0;

-- Q3. Utilisation bands: where does balance concentrate? ---------------
SELECT
    CASE
        WHEN BILL_AMT1 <= 0 THEN '1. No balance'
        WHEN BILL_AMT1 * 1.0 / LIMIT_BAL < 0.2 THEN '2. 0-20%'
        WHEN BILL_AMT1 * 1.0 / LIMIT_BAL < 0.5 THEN '3. 20-50%'
        WHEN BILL_AMT1 * 1.0 / LIMIT_BAL < 0.8 THEN '4. 50-80%'
        WHEN BILL_AMT1 * 1.0 / LIMIT_BAL <= 1.0 THEN '5. 80-100%'
        ELSE '6. Over limit'
    END                                        AS utilisation_band,
    COUNT(*)                                   AS customers,
    AVG("default payment next month")          AS default_rate,
    SUM(CASE WHEN BILL_AMT1 > 0 THEN BILL_AMT1 ELSE 0 END)
                                               AS balance_at_risk_nt
FROM raw_credit_card_clients
GROUP BY utilisation_band
ORDER BY utilisation_band;

-- Q4. Repeat-delinquency history in one pass ---------------------------
-- Months delayed 2+ is the single strongest simple signal in this data.
SELECT
    (CASE WHEN PAY_0 >= 2 THEN 1 ELSE 0 END
   + CASE WHEN PAY_2 >= 2 THEN 1 ELSE 0 END
   + CASE WHEN PAY_3 >= 2 THEN 1 ELSE 0 END
   + CASE WHEN PAY_4 >= 2 THEN 1 ELSE 0 END
   + CASE WHEN PAY_5 >= 2 THEN 1 ELSE 0 END
   + CASE WHEN PAY_6 >= 2 THEN 1 ELSE 0 END)   AS months_delayed_2plus,
    COUNT(*)                                   AS customers,
    AVG("default payment next month")          AS default_rate
FROM raw_credit_card_clients
GROUP BY months_delayed_2plus
ORDER BY months_delayed_2plus;

-- Q5. Monthly bill and payment totals (Apr-Sep 2005 trend) -------------
SELECT 'Apr 2005' AS month, SUM(BILL_AMT6) AS total_bill_nt, SUM(PAY_AMT6) AS total_paid_nt FROM raw_credit_card_clients
UNION ALL
SELECT 'May 2005', SUM(BILL_AMT5), SUM(PAY_AMT5) FROM raw_credit_card_clients
UNION ALL
SELECT 'Jun 2005', SUM(BILL_AMT4), SUM(PAY_AMT4) FROM raw_credit_card_clients
UNION ALL
SELECT 'Jul 2005', SUM(BILL_AMT3), SUM(PAY_AMT3) FROM raw_credit_card_clients
UNION ALL
SELECT 'Aug 2005', SUM(BILL_AMT2), SUM(PAY_AMT2) FROM raw_credit_card_clients
UNION ALL
SELECT 'Sep 2005', SUM(BILL_AMT1), SUM(PAY_AMT1) FROM raw_credit_card_clients;

-- Q6. First-pass operations queue: delinquent and material balance -----
-- A rules-only queue before any model exists. The notebook replaces this
-- with expected-net-benefit ranking, and shows what the model adds.
SELECT
    ID,
    LIMIT_BAL,
    PAY_0,
    BILL_AMT1,
    PAY_AMT1,
    ROUND(BILL_AMT1 * 1.0 / LIMIT_BAL, 3)      AS utilisation
FROM raw_credit_card_clients
WHERE PAY_0 >= 2
  AND BILL_AMT1 > 50000
ORDER BY PAY_0 DESC, BILL_AMT1 DESC
LIMIT 20;

-- Q7. Data-quality checks the cleaning step must answer ----------------
SELECT
    SUM(CASE WHEN EDUCATION IN (0, 5, 6) THEN 1 ELSE 0 END) AS undocumented_education_codes,
    SUM(CASE WHEN MARRIAGE = 0 THEN 1 ELSE 0 END)           AS undocumented_marriage_codes,
    SUM(CASE WHEN BILL_AMT1 < 0 THEN 1 ELSE 0 END)          AS negative_september_bills,
    SUM(CASE WHEN BILL_AMT1 = 0 THEN 1 ELSE 0 END)          AS zero_september_bills,
    SUM(CASE WHEN BILL_AMT1 > LIMIT_BAL THEN 1 ELSE 0 END)  AS over_limit_customers
FROM raw_credit_card_clients;
