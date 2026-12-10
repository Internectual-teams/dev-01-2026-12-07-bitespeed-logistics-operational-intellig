-- BiteSpeed Hyperlocal - SQL Retention & Funnel Analytics Schema (SQLite)
-- Ticket: DA-0002-W3-01

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    city TEXT NOT NULL CHECK (city IN ('Bengaluru', 'Hyderabad')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    distance_km REAL NOT NULL CHECK (distance_km > 0),
    driver_rating REAL NOT NULL CHECK (driver_rating BETWEEN 1.0 AND 5.0),
    order_prep_time_min REAL NOT NULL CHECK (order_prep_time_min > 0),
    peak_hour_flag INTEGER NOT NULL CHECK (peak_hour_flag IN (0, 1)),
    order_amount REAL NOT NULL CHECK (order_amount > 0),
    delivered_late INTEGER NOT NULL CHECK (delivered_late IN (0, 1)),
    order_timestamp TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

CREATE TABLE IF NOT EXISTS order_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN ('CREATED', 'ASSIGNED', 'PICKED_UP', 'DELIVERED', 'DELAYED')
    ),
    event_timestamp TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id)
);

CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_timestamp ON orders (order_timestamp);
CREATE INDEX IF NOT EXISTS idx_order_events_order_id ON order_events (order_id);
