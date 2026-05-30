-- ============================================================
-- ChurnGuard · Database Schema
-- Run once to initialise the database from scratch
-- ============================================================

-- ── customers ───────────────────────────────────────────────
-- One row per customer. Updated in place as behaviour changes.
CREATE TABLE IF NOT EXISTS customers (
    customer_id        VARCHAR(12)  PRIMARY KEY,
    signup_date        DATE         NOT NULL,
    contract_type      VARCHAR(20)  NOT NULL CHECK (contract_type IN ('Month-to-month','One year','Two year')),
    payment_method     VARCHAR(30)  NOT NULL,
    has_streaming      BOOLEAN      NOT NULL DEFAULT FALSE,
    has_support_plan   BOOLEAN      NOT NULL DEFAULT FALSE,
    is_churned         BOOLEAN      NOT NULL DEFAULT FALSE,
    churn_date         DATE,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ── daily_activity ──────────────────────────────────────────
-- One row per customer per day. Appended daily by simulate.py.
-- This is the raw event log that feature engineering reads.
CREATE TABLE IF NOT EXISTS daily_activity (
    id                 BIGSERIAL    PRIMARY KEY,
    customer_id        VARCHAR(12)  NOT NULL REFERENCES customers(customer_id),
    activity_date      DATE         NOT NULL,
    logins             INT          NOT NULL DEFAULT 0,
    support_tickets    INT          NOT NULL DEFAULT 0,
    monthly_charges    NUMERIC(8,2) NOT NULL,
    gb_used            NUMERIC(8,2) NOT NULL DEFAULT 0,
    recorded_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    UNIQUE (customer_id, activity_date)   -- no duplicate days
);

-- ── features ────────────────────────────────────────────────
-- Output of build_features.py. One row per customer snapshot.
-- Overwritten on every pipeline run.
CREATE TABLE IF NOT EXISTS features (
    customer_id             VARCHAR(12)  PRIMARY KEY,
    tenure_months           INT          NOT NULL,
    avg_monthly_charges     NUMERIC(8,2) NOT NULL,
    total_support_tickets   INT          NOT NULL,
    avg_logins_30d          NUMERIC(6,2) NOT NULL,
    avg_gb_used             NUMERIC(8,2) NOT NULL,
    contract_month_to_month BOOLEAN      NOT NULL,
    contract_one_year       BOOLEAN      NOT NULL,
    contract_two_year       BOOLEAN      NOT NULL,
    has_streaming           BOOLEAN      NOT NULL,
    has_support_plan        BOOLEAN      NOT NULL,
    payment_credit_card     BOOLEAN      NOT NULL,
    payment_bank_transfer   BOOLEAN      NOT NULL,
    payment_electronic      BOOLEAN      NOT NULL,
    is_churned              BOOLEAN      NOT NULL,
    snapshot_date           DATE         NOT NULL DEFAULT CURRENT_DATE,
    updated_at              TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ── model_metrics ───────────────────────────────────────────
-- One row per training run. Written by evaluate.py.
CREATE TABLE IF NOT EXISTS model_metrics (
    id              BIGSERIAL    PRIMARY KEY,
    run_id          VARCHAR(40)  NOT NULL,   -- MLflow run ID
    model_version   VARCHAR(20)  NOT NULL,
    auc_roc         NUMERIC(6,4) NOT NULL,
    f1_score        NUMERIC(6,4) NOT NULL,
    precision       NUMERIC(6,4) NOT NULL,
    recall          NUMERIC(6,4) NOT NULL,
    stage           VARCHAR(20)  NOT NULL DEFAULT 'Staging',
    trained_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ── drift_alerts ────────────────────────────────────────────
-- Written by drift_detector.py when PSI exceeds threshold.
CREATE TABLE IF NOT EXISTS drift_alerts (
    id              BIGSERIAL    PRIMARY KEY,
    feature_name    VARCHAR(50)  NOT NULL,
    psi_score       NUMERIC(8,4) NOT NULL,
    threshold       NUMERIC(8,4) NOT NULL DEFAULT 0.20,
    status          VARCHAR(10)  NOT NULL CHECK (status IN ('warn','critical')),
    detected_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ── predictions ─────────────────────────────────────────────
-- Written by the FastAPI serving layer on every /predict call.
CREATE TABLE IF NOT EXISTS predictions (
    id                  BIGSERIAL    PRIMARY KEY,
    customer_id         VARCHAR(12)  NOT NULL,
    churn_probability   NUMERIC(6,4) NOT NULL,
    risk_tier           VARCHAR(10)  NOT NULL CHECK (risk_tier IN ('high','medium','low')),
    model_version       VARCHAR(20)  NOT NULL,
    latency_ms          INT,
    predicted_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ── indexes ─────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_daily_activity_customer ON daily_activity(customer_id);
CREATE INDEX IF NOT EXISTS idx_daily_activity_date     ON daily_activity(activity_date);
CREATE INDEX IF NOT EXISTS idx_predictions_customer    ON predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_date        ON predictions(predicted_at);
CREATE INDEX IF NOT EXISTS idx_drift_alerts_date       ON drift_alerts(detected_at);

-- done
SELECT 'Schema created successfully' AS status;
