# Data

The expected dataset schema is:

```text
Query,Intent,DatasetType
```

`Intent` must be one of:

- Product Details
- Product Condition
- Product Availability
- Irrelevant Intent
- Prompt Injection
- Offensive Intent
- Price Negotiation

`sample_intent_data.csv` is a tiny public-safe example for tests and CLI smoke checks.
For full experiments, place your private or course dataset at:

```text
data/buyer_intent_dataset_final.csv
```

Do not commit API tokens or private datasets unless you have permission to publish them.
