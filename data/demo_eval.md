# Demo evaluation set

Run these gold queries against the sanitized demo tables. User-facing questions
use business language; table and column names appear only in the gold SQL.

## Business questions

### 1. What is our total revenue?

```sql
SELECT ROUND(SUM(total_order_value), 2) AS revenue
FROM orders
WHERE order_status = 'delivered';
```

Expected: `652694.96`

### 2. How many customers placed at least one order?

```sql
SELECT COUNT(DISTINCT customer_id) AS customers
FROM orders;
```

Expected: `260`

### 3. What percentage of each month's first-time buyers returned the following month?

```sql
WITH cohort_sizes AS (
    SELECT cohort_month, active_customers AS cohort_size
    FROM cohort_data
    WHERE cohort_month = order_month
),
month_one AS (
    SELECT cohort_month, active_customers
    FROM cohort_data
    WHERE
        (CAST(substr(order_month, 1, 4) AS INT)
         - CAST(substr(cohort_month, 1, 4) AS INT)) * 12
        + CAST(substr(order_month, 6, 2) AS INT)
        - CAST(substr(cohort_month, 6, 2) AS INT) = 1
)
SELECT
    c.cohort_month,
    c.cohort_size,
    COALESCE(m.active_customers, 0) AS returning_customers,
    ROUND(100.0 * COALESCE(m.active_customers, 0) / c.cohort_size, 2)
        AS month_one_retention_pct
FROM cohort_sizes AS c
LEFT JOIN month_one AS m ON m.cohort_month = c.cohort_month
ORDER BY c.cohort_month;
```

Expected: 24 cohort rows; missing month-one observations count as zero. For
example, `2022-01` has 1 returning customer out of 17 (5.88%), and `2022-02`
has 0 out of 11 (0%).

### 4. Which customer group has the most members?

```sql
SELECT customer_segment, COUNT(*) AS customers
FROM rfm_segments
GROUP BY customer_segment
ORDER BY customers DESC, customer_segment
LIMIT 1;
```

Expected: `Champions`, `65`

### 5. How much revenue came from delivered electronics orders?

```sql
SELECT ROUND(SUM(total_order_value), 2) AS revenue
FROM orders
WHERE order_status = 'delivered'
  AND product_category = 'Electronics';
```

Expected: `132072.92`

### 6. What share of delivered revenue came from Champions?

```sql
SELECT ROUND(
    100.0 * SUM(o.total_order_value) /
        (SELECT SUM(total_order_value)
         FROM orders
         WHERE order_status = 'delivered'),
    2
) AS champions_revenue_pct
FROM orders AS o
JOIN rfm_segments AS r ON r.customer_id = o.customer_id
WHERE o.order_status = 'delivered'
  AND r.customer_segment = 'Champions';
```

Expected: `46.44%`

### 7. How do delivery times compare with churn rates across product categories?

```sql
SELECT product_category, avg_delivery_days, churn_rate
FROM category_summary
ORDER BY product_category;
```

Expected: 8 categories; `churn_rate` values are percentages, not fractions.

### 8. How many customers placed more than one order?

```sql
SELECT COUNT(*) AS repeat_customers
FROM (
    SELECT customer_id
    FROM orders
    GROUP BY customer_id
    HAVING COUNT(*) > 1
);
```

Expected: `147`

## Required data checkpoints

| Check | Gold SQL | Expected |
|---|---|---:|
| All orders | `SELECT COUNT(*) FROM orders;` | 500 |
| Delivered orders | `SELECT COUNT(*) FROM orders WHERE order_status = 'delivered';` | 471 |
| Delivered revenue | `SELECT ROUND(SUM(total_order_value), 2) FROM orders WHERE order_status = 'delivered';` | 652694.96 |
| Delivered Toys orders | `SELECT COUNT(*) FROM orders WHERE order_status = 'delivered' AND product_category = 'Toys';` | 40 |
| RFM customers | `SELECT COUNT(*) FROM rfm_segments;` | 253 |
| Champions | `SELECT COUNT(*) FROM rfm_segments WHERE customer_segment = 'Champions';` | 65 |
