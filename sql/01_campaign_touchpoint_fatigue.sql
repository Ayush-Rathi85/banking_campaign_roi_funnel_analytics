-- Diminishing Returns & Contact Fatigue Cliff Across Campaign Call Attempts
WITH bucketed AS (
    SELECT CASE
               WHEN campaign = 1 THEN '1 call'
               WHEN campaign = 2 THEN '2 calls'
               WHEN campaign = 3 THEN '3 calls'
               WHEN campaign BETWEEN 4 AND 5 THEN '4-5 calls'
               WHEN campaign BETWEEN 6 AND 10 THEN '6-10 calls'
               ELSE '11+ calls'
           END AS attempt_bucket,
           MIN(campaign) OVER (PARTITION BY CASE WHEN campaign <= 3 THEN campaign WHEN campaign <= 5 THEN 4 WHEN campaign <= 10 THEN 6 ELSE 11 END) AS sort_key,
           campaign, converted
    FROM fact_campaign_contacts
)
SELECT attempt_bucket,
       COUNT(*) AS contacts,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS volume_share_pct,
       SUM(converted) AS conversions,
       ROUND(100.0 * AVG(converted), 2) AS conversion_rate_pct,
       ROUND(1.0 * SUM(campaign) / NULLIF(SUM(converted), 0), 1) AS calls_per_conversion
FROM bucketed
GROUP BY attempt_bucket, sort_key
ORDER BY sort_key;
