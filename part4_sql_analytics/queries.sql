-- BiteSpeed Hyperlocal - SQL Retention & Funnel Analytics Queries (SQLite)
-- Ticket: DA-0002-W3-02 (Monthly Cohort Retention & Repeat Order Gap)
-- Ticket: DA-0002-W3-03 (Multi-Stage Order Lifecycle Conversion Funnel)

-- 1. Order-level customer retention & consecutive order interval analysis
WITH customer_cohorts AS (
    SELECT
        c.customer_id,
        strftime('%Y-%m', c.created_at) AS cohort_month
    FROM customers AS c
),
ranked_orders AS (
    SELECT
        o.order_id,
        o.customer_id,
        cc.cohort_month,
        o.order_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY o.customer_id
            ORDER BY o.order_timestamp
        ) AS order_rank,
        LAG(o.order_timestamp) OVER (
            PARTITION BY o.customer_id
            ORDER BY o.order_timestamp
        ) AS prev_order_timestamp
    FROM orders AS o
    INNER JOIN customer_cohorts AS cc
        ON o.customer_id = cc.customer_id
),
order_intervals AS (
    SELECT
        order_id,
        customer_id,
        cohort_month,
        order_timestamp,
        order_rank,
        prev_order_timestamp,
        CASE
            WHEN prev_order_timestamp IS NULL THEN NULL
            ELSE ROUND(
                julianday(order_timestamp) - julianday(prev_order_timestamp),
                2
            )
        END AS days_since_prev_order
    FROM ranked_orders
)
SELECT
    order_id,
    customer_id,
    cohort_month,
    order_timestamp,
    order_rank,
    prev_order_timestamp,
    days_since_prev_order,
    ROUND(
        AVG(days_since_prev_order) OVER (PARTITION BY customer_id),
        2
    ) AS customer_avg_gap_days,
    ROUND(
        AVG(days_since_prev_order) OVER (PARTITION BY cohort_month),
        2
    ) AS cohort_avg_gap_days
FROM order_intervals
ORDER BY customer_id, order_rank;

-- 2. Cohort-level summary of repeat ordering gap (in days)
WITH customer_cohorts AS (
    SELECT
        c.customer_id,
        strftime('%Y-%m', c.created_at) AS cohort_month
    FROM customers AS c
),
ranked_orders AS (
    SELECT
        o.customer_id,
        cc.cohort_month,
        o.order_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY o.customer_id
            ORDER BY o.order_timestamp
        ) AS order_rank,
        LAG(o.order_timestamp) OVER (
            PARTITION BY o.customer_id
            ORDER BY o.order_timestamp
        ) AS prev_order_timestamp
    FROM orders AS o
    INNER JOIN customer_cohorts AS cc
        ON o.customer_id = cc.customer_id
),
order_intervals AS (
    SELECT
        customer_id,
        cohort_month,
        order_rank,
        CASE
            WHEN prev_order_timestamp IS NULL THEN NULL
            ELSE julianday(order_timestamp) - julianday(prev_order_timestamp)
        END AS days_since_prev_order
    FROM ranked_orders
)
SELECT
    cohort_month,
    COUNT(DISTINCT customer_id) AS cohort_customers,
    COUNT(DISTINCT CASE WHEN order_rank > 1 THEN customer_id END) AS repeat_customers,
    COUNT(*) AS total_orders,
    COUNT(days_since_prev_order) AS repeat_orders,
    ROUND(AVG(days_since_prev_order), 2) AS avg_repeat_gap_days
FROM order_intervals
GROUP BY cohort_month
ORDER BY cohort_month;

-- 3. Multi-stage order lifecycle conversion funnel (DA-0002-W3-03)
WITH stage_counts AS (
    SELECT
        COUNT(DISTINCT CASE WHEN event_type = 'CREATED' THEN order_id END) AS created_cnt,
        COUNT(DISTINCT CASE WHEN event_type = 'ASSIGNED' THEN order_id END) AS assigned_cnt,
        COUNT(DISTINCT CASE WHEN event_type = 'PICKED_UP' THEN order_id END) AS picked_up_cnt,
        COUNT(DISTINCT CASE WHEN event_type = 'DELIVERED' THEN order_id END) AS delivered_cnt
    FROM order_events
),
funnel_stages AS (
    SELECT 1 AS stage_order, 'CREATED' AS stage, created_cnt AS stage_count, NULL AS prev_stage_count, created_cnt FROM stage_counts
    UNION ALL
    SELECT 2 AS stage_order, 'ASSIGNED' AS stage, assigned_cnt AS stage_count, created_cnt AS prev_stage_count, created_cnt FROM stage_counts
    UNION ALL
    SELECT 3 AS stage_order, 'PICKED_UP' AS stage, picked_up_cnt AS stage_count, assigned_cnt AS prev_stage_count, created_cnt FROM stage_counts
    UNION ALL
    SELECT 4 AS stage_order, 'DELIVERED' AS stage, delivered_cnt AS stage_count, picked_up_cnt AS prev_stage_count, created_cnt FROM stage_counts
)
SELECT
    stage,
    stage_count,
    COALESCE(
        ROUND(100.0 * stage_count / NULLIF(created_cnt, 0), 2),
        0.0
    ) AS conversion_from_created_pct,
    CASE
        WHEN prev_stage_count IS NULL THEN 0.0
        ELSE COALESCE(
            ROUND(100.0 * (prev_stage_count - stage_count) / NULLIF(prev_stage_count, 0), 2),
            0.0
        )
    END AS stage_dropoff_pct
FROM funnel_stages
ORDER BY stage_order;
