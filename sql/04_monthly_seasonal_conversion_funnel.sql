-- Monthly Outreach Volume vs. Conversion Efficiency (High-Volume Spring vs High-Yield Off-Peak)
SELECT month,
       COUNT(*) AS contacts,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_of_calls_pct,
       SUM(converted) AS conversions,
       ROUND(100.0 * AVG(converted), 2) AS conversion_rate_pct
FROM fact_campaign_contacts
GROUP BY month
ORDER BY contacts DESC;
