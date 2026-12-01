
# Synthetic Feature Generation Documentation

Dataset: E-Commerce Customer Intelligence

Source dataset:
REES46 October 2019 e-commerce events.

The following three features are synthetic.
They were not present in the original dataset.

## 1. discount_percent

Possible values:
0, 5, 10, 15, 20, 25, 30

Generation method:
Random categorical sampling with assumed probabilities.

## 2. device_type

Possible values:
Mobile, Desktop, Tablet

Generation method:
Random categorical sampling with assumed probabilities.

## 3. traffic_source

Possible values:
Organic Search, Paid Search, Social Media,
Direct, Referral

Generation method:
Random categorical sampling with assumed probabilities.

## Important limitations

- These values are simulated, not real customer observations.
- The assumed distributions are illustrative, not measured
  from REES46.
- Synthetic values are generated independently of
  purchase outcomes, prices and other session features.
- They must not be interpreted as evidence of actual
  customer behaviour.
- Model evaluation should use real-derived features as
  the primary baseline. Synthetic features should not be
  used to claim improved predictive performance.
