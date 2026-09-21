-- Macroeconomic Euribor 3M Rate Regime Elasticity on Term Deposit Subscription
SELECT m.euribor_regime,
       COUNT(*) AS contacts,
       ROUND(AVG(m.euribor3m), 2) AS avg_euribor3m,
       ROUND(AVG(m.emp_var_rate), 2) AS avg_emp_var_rate,
       SUM(f.converted) AS conversions,
       ROUND(100.0 * AVG(f.converted), 2) AS conversion_rate_pct
FROM fact_campaign_contacts f
JOIN dim_macro_economy m ON f.contact_id = m.contact_id
GROUP BY m.euribor_regime
ORDER BY m.euribor_regime;
