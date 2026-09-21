-- Top Performing Job x Age Segments by Conversion Rate (n >= 200)
SELECT p.job, p.age_band,
       COUNT(*) AS contacts,
       SUM(f.converted) AS conversions,
       ROUND(100.0 * AVG(f.converted), 2) AS conversion_rate_pct,
       ROUND(AVG(f.converted) / (SELECT AVG(converted) FROM fact_campaign_contacts), 2) AS lift_vs_base
FROM fact_campaign_contacts f
JOIN dim_prospects p ON f.contact_id = p.contact_id
GROUP BY p.job, p.age_band
HAVING COUNT(*) >= 200
ORDER BY conversion_rate_pct DESC
LIMIT 12;
