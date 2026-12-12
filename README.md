# BiteSpeed Logistics — Operational Intelligence System (`PY-0002-W3-04`)

> **Team:** Team-Epsilon · **Role:** Python Development (Core Order Engine & Integration) · **Developer:** Jeswanth Kumar  
> **Ticket:** `PY-0002-W3-04` — Integrate Team Subsystems and Setup Local Execution

BiteSpeed Hyperlocal is an Indian dark-kitchen food delivery startup operating across **Bengaluru** and **Hyderabad**. This repository integrates all four team subsystems into a single runnable end-to-end operational pipeline:

1. **Part 1 (`part1_ml_delay`)** — Predictive ML delay risk scoring (`predict_delay_risk`).
2. **Part 2 (`part2_agentic_support`)** — Agentic customer support tool loop (`dispatch_tool_call`, `process_tool_calls`, `track_order`, `calculate_refund`).
3. **Part 3 (`part3_python_oop`)** — Core OOP Order Engine (`Order`, `OrderItem`, `OrderManager`, `OrderStatus`) & end-to-end integration (`part3_python_oop/engine.py`).
4. **Part 4 (`part4_sql_analytics`)** — SQLite-backed SQL retention & conversion funnel analytics (`build_database`, `run_sql_analytics`).

---

## Folder Architecture Diagram

```text
dev-01-2026-12-07-bitespeed-logistics-operational-intellig/
├── main.py                          # Root unified entry point (imports & runs Parts 1-4)
├── pyproject.toml                   # Project metadata & dependencies (Python >= 3.12)
├── README.md                        # Architecture, setup, and execution guide
├── part1_ml_delay/                  # Part 1: Predictive ML Delay Scoring
│   ├── predict_service.py           # predict_delay_risk() + fallback_prediction()
│   ├── delay_model.pkl              # Trained scikit-learn pipeline
│   ├── train_model.py / data_prep.py
│   └── test_data_prep.py / test_predict_service.py
├── part2_agentic_support/           # Part 2: Agentic Customer Support Tools
│   ├── __init__.py                  # Exports tools & dispatcher functions
│   ├── tools.py                     # track_order, calculate_refund, Gemini schemas
│   ├── support_agent.py             # dispatch_tool_call, process_tool_calls
│   └── test_tools.py                # Unit tests for tools & dispatcher
├── part3_python_oop/                # Part 3: Core OOP Order Engine & Integration
│   ├── __init__.py                  # Exports Order, OrderItem, OrderManager, OrderStatus
│   ├── engine.py                    # Core OOP engine + run_end_to_end_demo()
│   └── test_engine.py               # Unit & E2E integration tests
└── part4_sql_analytics/             # Part 4: SQL Retention & Funnel Analytics
    ├── __init__.py                  # Exports build_database, run_sql_analytics
    ├── schema.sql / queries.sql     # SQLite DDL & cohort/funnel SQL queries
    ├── analytics_runner.py          # Database loader & KPI report runner
    └── test_analytics.py            # SQL schema, loader & query tests
```

---

## System Integration Flow

```text
[Order Created (Part 3: OrderManager)]
        │
        ▼
[Part 1: predict_delay_risk] ──► high_delay_risk (0/1) & delay_probability
        │
        ▼
[Part 2: process_tool_calls] ──► track_order + calculate_refund (if high risk)
        │
        ▼
[Part 4: build_database + run_sql_analytics] ──► Cohort Retention & Funnel KPIs
```

---

## Local Setup & Execution Steps

### Prerequisites
- **Python 3.12+**
- Dependencies from `pyproject.toml`: `joblib`, `numpy`, `pandas`, `scikit-learn` (or `uv sync`).

### 1. Install Dependencies
```bash
pip install joblib numpy pandas scikit-learn pytest
```
*(Or with `uv`: `uv sync`)*

### 2. Run the Root Entry Point
```bash
python main.py
```

### 3. Run the Part 3 End-to-End Integration Demo Directly
```bash
python -m part3_python_oop.engine
```

### 4. Run All Tests
```bash
python -m pytest -v
```

---

## Acceptance Criteria

- [x] All member folders (`part1_ml_delay`, `part2_agentic_support`, `part3_python_oop`, `part4_sql_analytics`) merged clean into repository root
- [x] Execution script (`main.py` and `part3_python_oop/engine.py`) imports and calls interfaces from parts 1, 2, 3, and 4
- [x] Root `README.md` contains setup steps, command examples, and folder architecture diagram
- [x] Local end-to-end test run finishes with zero errors
