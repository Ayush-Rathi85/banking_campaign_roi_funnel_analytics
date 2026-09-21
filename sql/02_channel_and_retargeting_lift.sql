-- Channel (Cellular vs Telephone) x Prior Campaign Outcome Conversion Lift
SELECT contact, poutcome,
       COUNT(*) AS contacts,
       SUM(converted) AS conversions,
       ROUND(100.0 * AVG(converted), 2) AS conversion_rate_pct,
       ROUND(AVG(converted) / (SELECT AVG(converted) FROM fact_campaign_contacts), 2) AS lift_vs_base
FROM fact_campaign_contacts
GROUP BY contact, poutcome
ORDER BY conversion_rate_pct DESC;
