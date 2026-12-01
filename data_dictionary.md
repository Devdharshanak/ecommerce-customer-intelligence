# E-Commerce Customer Intelligence – Data Dictionary

## 1. Dataset Overview

This project uses the REES46 e-commerce behavior dataset (`2019-Oct.csv`) to develop a prototype for predicting:

1. Whether a visitor will make a purchase during a session.
2. The estimated value of a completed order.

### Dataset information

| Property | Description |
|---|---|
| Original dataset | REES46 E-Commerce Behavior Data – October 2019 |
| Original records | 42,448,764 events |
| Sampled records | 50,000 events |
| Session-level records | 49,606 sessions |
| Dataset type | E-commerce event data |
| Sampling approach | Event-level sampling |
| Synthetic features | Discount percentage, device type, traffic source |

**Important:** The 50,000 records are sampled events, not 50,000 complete sessions. The resulting session-level dataset may therefore contain incomplete session information.

## 2. Feature Classification

The columns are classified into four categories:

- **Real:** Directly obtained from the original dataset.
- **Derived:** Calculated from the original event records.
- **Approximate:** Calculated using sampled data and may not represent complete historical information.
- **Synthetic:** Artificially generated because the original dataset did not contain the required information.

## 3. Column Definitions

| Column | Data type | Description | Classification |
|---|---|---|---|
| `session_id` | String | Unique identifier for a browsing session. Mapped from `user_session`. | Real |
| `visitor_id` | Integer | Identifier of the visitor. Mapped from `user_id`. | Real |
| `event_time` | Datetime | Timestamp representing the first observed event in the sampled session. | Derived |
| `product_category` | String | Most frequently observed product category in the session. | Derived |
| `product_page_views` | Integer | Number of observed product view events in the sampled session. | Derived |
| `session_duration` | Float | Difference in seconds between the earliest and latest observed event timestamps in the sampled session. | Derived |
| `cart_additions` | Integer | Number of observed cart events in the sampled session. | Derived |
| `product_price` | Float | Average price of observed viewed products in the sampled session. | Derived |
| `prior_orders_observed` | Integer | Number of earlier sampled purchase sessions observed for the same visitor. | Approximate |
| `purchased` | Integer | Indicates whether a purchase event was observed in the sampled session. 1 = Purchased, 0 = Not purchased. | Derived |
| `completed_order_value` | Float | Sum of observed purchase-event prices in the sampled session. | Derived |
| `discount_percent` | Integer | Discount percentage assigned using predefined synthetic probabilities. | Synthetic |
| `device_type` | String | Artificially assigned device category: Mobile, Desktop, or Tablet. | Synthetic |
| `traffic_source` | String | Artificially assigned visitor source: Organic Search, Paid Search, Social Media, Direct, or Referral. | Synthetic |
| `discount_percent_is_synthetic` | Boolean | Indicates that the discount percentage was synthetically generated. | Synthetic indicator |
| `device_type_is_synthetic` | Boolean | Indicates that the device type was synthetically generated. | Synthetic indicator |
| `traffic_source_is_synthetic` | Boolean | Indicates that the traffic source was synthetically generated. | Synthetic indicator |

## 4. Synthetic Feature Generation

The original REES46 dataset does not contain discount percentage, device type, or traffic source.

These features were generated artificially using NumPy with a fixed random seed (`42`) to make the generation reproducible.

### 4.1 Discount Percentage

Possible values:

`0, 5, 10, 15, 20, 25, 30`

| Discount | Probability |
|---|---:|
| 0% | 20% |
| 5% | 15% |
| 10% | 20% |
| 15% | 15% |
| 20% | 15% |
| 25% | 10% |
| 30% | 5% |

### 4.2 Device Type

| Device | Probability |
|---|---:|
| Mobile | 65% |
| Desktop | 30% |
| Tablet | 5% |

### 4.3 Traffic Source

| Traffic Source | Probability |
|---|---:|
| Organic Search | 30% |
| Paid Search | 20% |
| Social Media | 20% |
| Direct | 20% |
| Referral | 10% |

**Important:** These synthetic values do not represent actual customer behavior. They must not be used to claim that device type, discounts, or traffic sources influence purchase decisions in the real world.

## 5. Important Data Limitations

### 5.1 Event-Level Sampling

The original dataset contains more than 42 million event records. A sample of 50,000 individual events was selected.

Because events were sampled individually, some sessions may have missing events. Consequently:

- Product views may be undercounted.
- Cart additions may be undercounted.
- Session duration may be shorter than the actual duration.
- Purchase values may not represent the complete order value.

### 5.2 Prior Orders

`prior_orders_observed` is calculated using earlier purchase sessions found in the sampled dataset.

It does not represent the visitor's complete historical purchase count.

### 5.3 Missing Product Prices

Some sessions have no observed product view events. Their `product_price` is therefore missing. Missing values should be handled using an appropriate training-data-fitted imputation method, not automatically replaced with zero.

### 5.4 Synthetic Features

The three synthetic features are included to satisfy the project's requested feature structure. They are not original REES46 customer records.

## 6. Machine Learning Target Variables

### Classification Target

**Column:** `purchased`

- 1 = Purchase observed.
- 0 = No purchase observed.

Purpose: Predict whether a visitor will make a purchase during a session.

### Regression Target

**Column:** `completed_order_value`

Purpose: Estimate the value of a completed order.

Regression training and evaluation use only sessions where `purchased = 1`.

The target is based on observed sampled purchase events, so the estimated values may be incomplete.

## 7. Machine Learning Data Integrity

The primary models use observed and derived features:

- `product_page_views`
- `session_duration`
- `cart_additions`
- `product_price`
- `product_category`
- `prior_orders_observed`

The synthetic features are excluded from the primary model training to avoid presenting artificially generated information as genuine predictive evidence.

The following columns are also excluded as model inputs:

- `session_id`
- `visitor_id`
- `event_time`
- `purchased` when predicting purchase conversion
- `completed_order_value` when predicting purchase conversion
- Synthetic indicator columns

A visitor-based train-test split is used to reduce the possibility of the same visitor appearing in both training and testing data.

## 8. Conclusion

This dataset combines real e-commerce event records, session-level engineered features, approximate historical information, and clearly labelled synthetic features.

It provides a structured dataset for demonstrating classification and regression techniques in an e-commerce customer intelligence prototype.

The results should be interpreted as preliminary experimental results because event-level sampling produces incomplete sessions and the synthetic features do not represent real customer information.