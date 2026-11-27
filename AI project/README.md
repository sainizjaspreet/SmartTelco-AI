# SmartTelco AI

SmartTelco AI is a student portfolio demo of a telecom order-to-activation
workflow. It simulates customer order validation, network qualification,
provisioning risk assessment, billing, and service activation. It does not
connect to real telecom or payment systems. The application works without an
LLM API key.

## Features

- Create, list, and inspect telecom service orders.
- Validate customer data, product selection, and product bandwidth.
- Qualify orders against deterministic simulated network availability.
- Estimate provisioning failure risk with a scikit-learn Random Forest trained
  on synthetic data.
- Process orders through a LangGraph workflow with bounded provisioning and
  billing retries.
- Require operator approval for high-risk orders; keep services inactive after
  billing failure.
- Save order status, activation estimates, billing results, and agent history
  to SQLite.
- Use optional OpenAI-compatible LLM insights for explanations and customer
  summaries, with a deterministic fallback when the key is missing or the
  service is unavailable.
- Operate the full demo through a Streamlit dashboard.

## Architecture

```text
Streamlit dashboard
        |
        | HTTP
        v
FastAPI backend ---- SQLite database
        |
        +---- LangGraph agents ---- simulated network, provisioning, billing
        |
        +---- scikit-learn synthetic risk model
        |
        +---- Optional LLM explanations (not used for fulfillment decisions)
```

- `frontend/` contains the Streamlit order dashboard.
- `backend/` contains FastAPI routes, Pydantic validation, SQLite storage, and
  optional LLM insight generation.
- `agents/` contains the LangGraph workflow and simulated service functions.
- `ml/` contains synthetic data generation, Random Forest training, and risk
  prediction.
- `tests/` contains API, database, workflow, ML, and LLM fallback tests.

## Run locally

Use Python 3.11 or newer. From the project root, create a virtual environment
and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Start the API and dashboard in separate terminals, with the virtual environment
activated in each:

```powershell
uvicorn backend.main:app --reload
```

```powershell
streamlit run frontend/app.py
```

Open the dashboard at <http://localhost:8501>. The API and interactive API
documentation are at <http://localhost:8000> and
<http://localhost:8000/docs>. The API health endpoint is
<http://localhost:8000/health>.

The default SQLite file is `data/smarttelco.db`. Its parent directory is
created automatically. Override this location with `DATABASE_PATH`.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | API health status |
| `POST` | `/orders` | Validate and create an order |
| `GET` | `/orders` | List orders, newest first |
| `GET` | `/orders/{order_id}` | Get order and workflow details |
| `POST` | `/orders/{order_id}/process` | Run validation, qualification, and fulfillment |
| `POST` | `/orders/{order_id}/approve` | Approve a high-risk order and resume fulfillment |
| `POST` | `/orders/{order_id}/billing/retry` | Resume billing after a billing failure |
| `POST` | `/orders/{order_id}/insights` | Generate customer summary and issue explanation |

`POST /orders` expects `customer_name`, `email`, `location`, `product`, and
`bandwidth`. Supported product and bandwidth pairs are `Fiber 100 Mbps` / 100,
`Fiber 500 Mbps` / 500, and `Fiber 1 Gbps` / 1000.

Order creation example:

```powershell
curl.exe -X POST http://localhost:8000/orders `
  -H "Content-Type: application/json" `
  -d '{"customer_name":"Avery Customer","email":"avery@example.com","location":"Springfield","product":"Fiber 500 Mbps","bandwidth":500}'
```

## Workflow and demo scenarios

The workflow validates the order, checks simulated network availability,
assesses ML risk, provisions eligible orders, creates a simulated billing
subscription, then activates service. Low, Medium, and High risk map to
estimated activation windows of 2, 8, and 24 hours. High-risk orders pause for
explicit operator approval before provisioning.

Temporary provisioning and billing errors are retried up to three times.
`Retry Zone` and `Billing Retry Zone` simulate a temporary failure followed by
success. `Outage Zone` and `Billing Outage Zone` simulate repeated failures.
A persistent billing failure leaves the order in manual review and the service
inactive; the billing retry endpoint resumes without provisioning again.

The provisioning model uses generated synthetic examples only. To train it and
print holdout metrics:

```powershell
python -m ml.train
```

If the model file is absent, risk prediction trains and saves it automatically.
The model file is generated locally and excluded from the Docker build context.

## Environment variables

Copy `.env.example` to `.env` for local defaults. Values are optional except
that a user-supplied API key is needed to make live LLM requests. Do not commit
real keys.

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_PATH` | `data/smarttelco.db` | SQLite database file |
| `API_BASE_URL` | `http://localhost:8000` | FastAPI URL used by Streamlit |
| `LLM_PROVIDER` | `openai` | `openai` or `openai_compatible` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for optional insights |
| `OPENAI_API_KEY` | Empty | Optional API key |
| `OPENAI_BASE_URL` | Empty | Optional base URL for compatible providers |

The dashboard's API-key field is password-masked. A key entered there is kept
in Streamlit session memory and sent only with the insights request; it is not
stored in SQLite, application logs, or files. LLM output is limited to
explanations and summaries. Application logic controls validation, risk,
approval, billing, and activation.

## Docker Compose

Docker Desktop with Docker Compose is required. From the project root:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

The API is available at <http://localhost:8000>, and the dashboard at
<http://localhost:8501>. Compose health checks use `/health` for the API and
Streamlit's `/_stcore/health` endpoint for the dashboard. The frontend waits
for the API to become healthy before starting.

SQLite data is stored in the named `smarttelco-data` volume mounted at
`/app/data`, so rebuilding or recreating containers does not remove order data.
Useful commands:

```powershell
docker compose logs -f
docker compose down
docker compose up --build -d
```

`docker compose down` preserves the named data volume. To remove it
intentionally, use `docker compose down --volumes`; this permanently deletes
the demo database. The `.dockerignore` excludes local `.env` files, databases,
virtual environments, caches, and generated model files from image builds.

## Tests

With the virtual environment activated:

```powershell
python -m pytest -q
```

Tests cover order creation and validation, database migration and persistence,
ML training and prediction, normal and high-risk workflow paths, network and
provisioning failures, billing retries, and LLM fallback/privacy behavior.
They use temporary databases and model files; no live telecom services or LLM
API key is required.

## Portfolio screenshots

Capture screenshots from the running dashboard, for example:

1. The dashboard overview and new-order form.
2. A completed order showing risk, activation estimate, billing subscription,
   and agent execution history.
3. An order awaiting review or billing retry, showing that service is inactive.
4. The deterministic customer summary with no LLM key configured.

Use only synthetic names, email addresses, and locations in portfolio
screenshots.

## Deployment notes

This project includes local Docker Compose configuration; it has not been
deployed to a hosting provider. For a portfolio deployment, use a
Docker/Compose-compatible host with persistent storage for `/app/data`, set
configuration through the host's environment/secret manager, and route the
dashboard and API through an HTTPS reverse proxy. Restrict or authenticate
public API access before exposing it beyond a demo.

SQLite and this single-host Compose setup are intended for a small demo, not
horizontal scaling or production telecom operations. Do not expose real
customer data, payment information, or secrets in this simulator.
