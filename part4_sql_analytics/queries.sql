-- BiteSpeed Hyperlocal - SQL Retention & Funnel Analytics Queries (SQLite)
-- Ticket: DA-0002-W3-02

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
    COUNT(*) AS total_orders,
    COUNT(days_since_prev_order) AS repeat_orders,
    ROUND(AVG(days_since_prev_order), 2) AS avg_repeat_gap_days
FROM order_intervals
GROUP BY cohort_month
ORDER BY cohort_month;
