# Demo data notes

This dataset is **synthetic**. Never describe its results as real e-commerce
behavior.

## Revenue and order scope

- For revenue or sales questions, use delivered orders only
  (`orders.order_status = 'delivered'`) unless the user explicitly asks for
  another status or all statuses.
- Delivered revenue, calculated as `SUM(orders.total_order_value)`, is
  **652,694.96**. Revenue across all statuses is **696,087.68**.
- `total_order_value` is stored in the data. Do not recalculate it from
  `price * order_quantity + freight_value`; that will not reproduce the stored
  values.
- `delivery_days` is present for delivered, cancelled, and unavailable orders.
  Exclude non-delivered orders from delivery-time analysis.

## Customer and category scope

- `rfm_segments` and `category_summary` are based on delivered orders only.
- `rfm_segments` contains 253 customers. `orders` contains 260 distinct
  customers; 7 customers have no delivered orders and therefore have no RFM
  segment.
- `category_summary.churn_rate` is already a percentage: for example, `38.7`
  means **38.7%**. The raw CSV header is `churn_rate_%`; after header
  sanitizing, use `churn_rate` consistently in SQL and schema descriptions.
- Join customer segments with
  `orders.customer_id = rfm_segments.customer_id`.
- Join category summaries with
  `orders.product_category = category_summary.product_category`.

## Cohort retention

- `cohort_data` is keyed by calendar month. Its cohort-month join key is
  `orders.cohort_month = cohort_data.cohort_month`.
- Calculate months since cohort start with:

  ```sql
  (CAST(substr(order_month, 1, 4) AS INT)
   - CAST(substr(cohort_month, 1, 4) AS INT)) * 12
  + CAST(substr(order_month, 6, 2) AS INT)
  - CAST(substr(cohort_month, 6, 2) AS INT)
  ```

- Retention is the active-customer count for a given cohort and month offset
  divided by that cohort's own month-0 size (the row where
  `cohort_month = order_month`).
- A month with no row means **zero returning customers**, not missing data.

## Dates and categorical values

- `orders.order_purchase_date` is TEXT in `YYYY-MM-DD` format. Use SQLite
  `strftime` or `substr` for date handling.
- `orders.order_quarter` is formatted like `Q3 2023`.
- Observed order statuses: `delivered` (471), `cancelled` (15), and
  `unavailable` (14).
- Payment types: `credit_card`, `boleto`, `debit_card`, and `voucher`.
- Customer states: `PE`, `PR`, `SC`, `BA`, `GO`, `RJ`, `RS`, `SP`, `CE`, and
  `MG`.
- Product categories are exactly `Electronics`, `Clothing`,
  `Home & Garden`, `Beauty`, `Sports`, `Books`, `Toys`, and
  `Food & Beverage`. Preserve spaces and the ampersand.
- Customer segments are exactly `Champions`, `Loyal Customers`,
  `Potential Loyalists`, `At Risk`, and `Lost`.
- Order dates range from `2022-01-01` to `2023-12-30`.
