# BiteSpeed Logistics - Operational Intelligence System

**Team-Epsilon** · Internectual Project Team · Sprint 2026-12-07 to 2026-12-13

## Client: BiteSpeed Hyperlocal

BiteSpeed Hyperlocal is an Indian dark-kitchen food delivery startup operating across Bengaluru and Hyderabad. The company faces high operational costs caused by delayed deliveries, uncoordinated customer support routing, messy order object management, and a lack of deep SQL visibility into repeat customer retention. BiteSpeed needs an integrated software solution combining predictive ML delay scoring, an agentic support tool loop, a robust OOP core order engine, and advanced SQL analytical reporting.

**Sprint goal:** Build an integrated operational platform to predict delivery delay risks, automate support resolution via agent tools, manage orders using structured Python OOP, and run SQL customer retention analytics.

## Team and parts

- **Ajithkumar**: AI & Machine Learning (Delay Risk Prediction)

- **Chaithanya Kumar Mandula**: Agentic AI Development (Support Execution Agent)

- **Divi Venkata Jeswanth Kumar **: Python Development (Core Order Engine & Integration) (integration owner this week)

- **Vignesh Aadepu**: Data Analytics (SQL Retention & Funnel Analytics)

## Contract between the parts

### Repository Structure
```text
bitespeed-system/
├── part1_ml_delay/
│   ├── sample_delivery_data.csv
│   ├── train_model.py
│   └── predict_service.py
├── part2_agentic_support/
│   ├── tools.py
│   └── support_agent.py
├── part3_python_oop/
│   ├── models.py
│   ├── engine.py
│   └── test_engine.py
├── part4_sql_analytics/
│   ├── schema.sql
│   ├── queries.sql
│   └── analytics_runner.py
└── README.md
```

### Interfaces & Contracts
#### 1. ML Delay Service (`part1_ml_delay`)
- **Function**: `predict_delay_risk(distance_km: float, driver_rating: float, order_prep_time_min: float, peak_hour_flag: int) -> dict`
- **Response JSON**:
```json
{
  "high_delay_risk": 1,
  "delay_probability": 0.82
}
```

#### 2. Agentic AI Support (`part2_agentic_support`)
- **Function**: `execute_support_query(query: string) -> dict`
- **Tool Schemas**: `track_order(order_id: str)`, `calculate_refund(order_amount: float, delay_minutes: int)`
- **Output JSON**:
```json
{
  "status": "success",
  "actions_taken": ["track_order"],
  "response": "Order BS-9021 is currently delayed by 25 mins."
}
```

#### 3. Core Python OOP Engine (`part3_python_oop`)
- **Dataclasses**: `Order(order_id: str, customer_id: str, item_total: float, status: str)`
- **Interface**: `OrderManager.process_cancellation(order_id: str) -> bool`

#### 4. Shared Files Table
| File | Produced by | Used by | Ready by | Sample copy each consumer starts with |
| --- | --- | --- | --- | --- |
| `orders_export.csv` | Part 3 (Divi) | Part 1 (Ajithkumar), Part 4 (Vignesh) | Day 2 | `part1_ml_delay/sample_delivery_data.csv` and `part4_sql_analytics/sample_orders.csv` created locally on Day 1 with columns: `order_id,customer_id,distance_km,driver_rating,order_prep_time_min,peak_hour_flag,order_amount,delivered_late,order_timestamp` |

### How to Run
- Each part runs independently using `python part_name/main_script.py` with mock/sample data.
- Integration runs via `python part3_python_oop/engine.py` connecting the modules in memory.

## How we work

1. Create a branch named after your ticket key (for example `aiml-07-w5-02`). Never push directly to `main`.

2. Build your ticket in your part's folder. Commit often with clear messages.

3. Open a pull request into `main` and submit the PR link on your ticket in the Internectual workspace.

4. Review one teammate's pull request every week (comment and approve).

5. The integration owner merges approved pull requests, makes everything run together, updates this README with run steps and the live demo link.



_This repository is private during the sprint and becomes public afterwards so you can show it in your portfolio._