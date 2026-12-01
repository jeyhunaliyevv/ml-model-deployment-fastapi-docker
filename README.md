# Medical Insurance Risk — FastAPI Model Deployment

[![API Tests and Docker Build](https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker/actions/workflows/ci.yml/badge.svg)](https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker/actions/workflows/ci.yml)

An end-to-end **Machine Learning Engineering portfolio project** demonstrating how a trained CatBoost classifier can be served through a FastAPI application, containerized with Docker, and deployed to AWS EC2.

The project extends the [Medical Insurance Cost Risk Prediction](https://github.com/jeyhunaliyevv/medical-insurance-cost-risk-prediction) repository by focusing on model serving, API design, automated testing, authentication, cloud deployment, and interactive inference.

## Live Demo

### [Try the Live Medical Insurance Risk Predictor](https://medical-risk-jeyhun.duckdns.org/demo)

**Live URL:** https://medical-risk-jeyhun.duckdns.org/demo

The interactive demo allows visitors to enter sample customer information and generate real-time predictions using the CatBoost model running on AWS EC2.

**Demo features:**
- Real-time machine learning predictions
- Interactive customer input form
- High-cost probability and classification output
- No login or API key required for public demo access
- HTTPS-secured connection
- Request rate limiting
- Responsive web interface

The public demo is intended for educational and portfolio evaluation purposes only.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Machine Learning | CatBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Containerization | Docker |
| Cloud Infrastructure | AWS EC2, Ubuntu 24.04 LTS |
| HTTPS & Reverse Proxy | Caddy |
| Domain / DNS | Duck DNS |
| Authentication | API Key Authentication |
| Testing | Pytest, FastAPI TestClient |
| Continuous Integration | GitHub Actions |
| Version Control | Git, GitHub |

## Architecture

The application separates public demo access from authenticated API access.

```text
                User / Recruiter
                       |
                       v
            HTTPS Public Demo URL
                       |
                       v
               Duck DNS Domain
                       |
                       v
              AWS EC2 (Ubuntu)
                       |
                       v
             Caddy Reverse Proxy
                       |
                       v
              Docker Container
                       |
                       v
                   FastAPI
                       |
              Pydantic Validation
                       |
              Feature Engineering
                       |
           Trained CatBoost Model
                       |
                       v
              Prediction Result
             (Probability + Flag)
```

**Public inference flow:**

`Browser → HTTPS → Caddy → /demo/predict → FastAPI → CatBoost → Prediction`

**Protected API flow:**

`Authorized Client → X-API-Key → /predict → FastAPI → CatBoost → Prediction`

The protected API is available through the application service, but the public Caddy configuration exposes only the demo routes. Direct external access to the internal API ports is disabled.

## Machine Learning Model

The application serves a CatBoost classifier trained to predict whether medical insurance charges exceed a predefined illustrative threshold.

**Prediction target:**

```text
High Cost = Insurance Charges >= $20,000
```

**Input features:**

| Feature | Description |
|---|---|
| `age` | Customer age |
| `sex` | Customer sex |
| `bmi` | Body Mass Index |
| `children` | Number of covered children |
| `smoker` | Smoking status |
| `region` | Geographic region |

The model outputs:
- Probability of exceeding the high-cost threshold
- Binary high-cost classification
- The illustrative cost threshold
- The classification decision threshold

The classification threshold is `0.5`, while the illustrative high-cost threshold is `$20,000`.

The CatBoost algorithm was selected in the [source modeling project](https://github.com/jeyhunaliyevv/medical-insurance-cost-risk-prediction). This deployment repository retrains the selected algorithm using the available public dataset for inference. It does not rerun model selection or claim new independent holdout performance.

## Example Prediction

**Sample input:**

```json
{
  "age": 55,
  "sex": "male",
  "bmi": 36.5,
  "children": 2,
  "smoker": "yes",
  "region": "southeast"
}
```

**Example response from the deployed model:**

```json
{
  "high_cost_probability": 0.9903,
  "predicted_high_cost": true,
  "threshold_usd": 20000.0,
  "decision_threshold": 0.5,
  "disclaimer": "Educational prediction only; not a medical or underwriting decision."
}
```

For this specific example, the deployed model estimates a **99.03% probability** of belonging to the high-cost class.

This is an example prediction, not a model accuracy score, clinical risk estimate, or insurance premium quote.

## API Endpoints

| Method | Endpoint | Description | Authentication |
|---|---|---|---|
| GET | `/health` | Model readiness check | Not required internally |
| POST | `/predict` | Protected prediction API | API key required |
| GET | `/demo` | Public interactive demo | Not required |
| POST | `/demo/predict` | Public demo inference | Not required |
| GET | `/docs` | Interactive API documentation | Internal/local access |

Public HTTPS traffic is restricted to the demo routes through the Caddy reverse proxy.

**API response codes:**

- `200` — Successful request
- `401` — Invalid or missing API key on protected predictions
- `422` — Invalid input data
- `429` — Public demo request limit exceeded
- `500` — Prediction processing failure
- `503` — Model unavailable or API authentication not configured

## API Security

The protected `/predict` endpoint uses API Key Authentication through the `X-API-Key` request header.

The application reads its expected key from the `PREDICTION_API_KEY` environment variable.

Security measures include:

- API keys are not hardcoded into source files.
- The production API key is not committed to GitHub.
- Public HTTPS access is handled by Caddy.
- Docker application ports are bound to the EC2 loopback interface.
- Public access is limited to the demo endpoints.
- SSH access is restricted through AWS Security Group rules.
- Input data is validated using Pydantic.
- The public demo includes request rate limiting.

The demo implements a basic in-memory limit of **12 prediction requests per 60 seconds per application process**, shared across all demo visitors. This is a lightweight safeguard rather than a distributed, per-user abuse-prevention system.

The public demo does not expose the production API key to the browser.

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker.git
cd ml-model-deployment-fastapi-docker
```

### 2. Create a Python environment

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

### 3. Download the dataset

Download the public educational insurance dataset:

[Insurance Dataset — Upstream Source](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv)

Save it to:

```text
data/insurance.csv
```

The original CSV is not distributed in this repository. See [data/README.md](data/README.md) for additional information.

### 4. Train the model

```bash
python -m scripts.train_model --data data/insurance.csv
```

The trained model is saved as:

```text
models/best_model.joblib
```

The trained model artifact is excluded from Git version control.

Only load model artifacts generated from trusted sources, because joblib/pickle-based deserialization can execute code.

### 5. Start FastAPI

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the local demo:

http://127.0.0.1:8000/demo

Interactive API documentation:

http://127.0.0.1:8000/docs

The public demo endpoint works without an API key.

To test the protected `/predict` endpoint, configure the `PREDICTION_API_KEY` environment variable before starting the application.

For example, in PowerShell:

```powershell
$env:PREDICTION_API_KEY = "replace-with-a-local-test-key"
```

Use a separate, strong secret for a real deployment.

## Docker Deployment

The application can be packaged and executed using Docker.

First, train the model locally so that `models/best_model.joblib` exists.

Build the image:

```bash
docker build -t medical-risk-api:local .
```

Run the application locally:

```bash
docker run --rm \
  --name medical-risk-api \
  -p 127.0.0.1:8000:8000 \
  -e PREDICTION_API_KEY=local-test-key \
  medical-risk-api:local
```

The value above is a demonstration-only key, not the production secret.

Open:

http://127.0.0.1:8000/demo

The Docker image includes the trusted locally generated model artifact. Review data and artifact redistribution rights before publishing model-equipped images.

## AWS EC2 Deployment

**Deployment status: Live — successfully tested on AWS EC2.**

The project is deployed on an Ubuntu EC2 instance in the AWS Europe (Stockholm) region.

**Infrastructure configuration:**

- AWS EC2 virtual machine
- Ubuntu 24.04 LTS
- Docker container running FastAPI and CatBoost
- Caddy reverse proxy for HTTPS
- Duck DNS for domain resolution
- AWS Security Group rules restricting exposed ports
- Separate environment-based API secret configuration

**Public demo:**

https://medical-risk-jeyhun.duckdns.org/demo

**Deployment workflow:**

1. Train and validate the selected model.
2. Transfer the trusted trained model artifact to the EC2 server.
3. Clone or update the application repository on EC2.
4. Build the Docker image with the trained model.
5. Run the container using private environment configuration.
6. Bind the application port to the local interface.
7. Configure Caddy to expose only the intended public demo routes.
8. Enable HTTPS for the public domain.
9. Verify application health and live predictions.
10. Review Docker logs and resource usage.

The deployment was validated with successful health checks and real CatBoost predictions.

**Observed deployment checks:**

| Check | Result |
|---|---|
| Model readiness | Successful |
| Docker container | Running |
| FastAPI `/health` | HTTP 200 |
| FastAPI `/demo` | HTTP 200 |
| Demo prediction | HTTP 200 |
| HTTPS public demo | Accessible |
| CatBoost inference | Verified |

The demo requires the EC2 instance to remain running. Availability depends on AWS instance state, networking, and service health.

## Automated Testing

The project uses Pytest and FastAPI TestClient to verify application behavior.

**18 automated tests passed locally**, covering:

- Health endpoint responses
- Successful model inference
- API key authentication
- Missing or invalid API keys
- Model availability failures
- Prediction error handling
- Input schema validation
- Feature engineering
- High-cost classification threshold
- Public demo page availability
- Anonymous demo predictions
- Demo rate limiting

Run the test suite:

```bash
python -m pytest tests -v
```

The tests use a dummy model where appropriate, avoiding dependence on the real model artifact for basic API behavior checks.

## GitHub Actions — Continuous Integration

The repository includes an automated CI workflow:

`.github/workflows/ci.yml`

GitHub Actions runs on pushes and pull requests to the `main` branch, and supports manual workflow execution.

**CI workflow:**

1. Check out the repository.
2. Configure Python 3.11.
3. Install development dependencies.
4. Execute unit and API tests.
5. Generate a temporary model using fully fictional test records.
6. Build a Docker image.
7. Start a container with a CI-only API key.
8. Verify model readiness and authenticated prediction responses.

The CI-only model is used to validate the serving infrastructure. It is **not** a substitute for real model evaluation.

CI images and the production model artifact are not published by this workflow.

**Important:** GitHub Actions currently provides continuous integration and Docker verification. AWS deployment updates are performed manually; automatic continuous deployment to EC2 has not been implemented.

## Monitoring and Resource Usage

The deployed application can be inspected through Docker commands.

Check running containers:

```bash
sudo docker ps
```

Review recent API logs:

```bash
sudo docker logs --tail 50 medical-risk-api-demo
```

Inspect current CPU and memory usage:

```bash
sudo docker stats --no-stream medical-risk-api-demo
```

During a low-traffic monitoring check, the earlier API container used approximately **122 MiB RAM** and **0.15% CPU**. These were point-in-time observations, not load-test results or performance guarantees.

AWS billing and credit usage should be monitored separately. A zero-spend budget notification can provide cost alerts but is not a universal hard spending limit.

## Dataset and Model Provenance

This project uses a publicly available educational insurance dataset containing 1,338 records.

The original dataset is sourced from:

[Machine Learning with R Datasets — insurance.csv](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv)

The model-serving project uses the same six predictor variables as the source modeling repository.

No confidential employer dataset is distributed with this project.

The trained model is generated separately and is not committed to the public repository.

## Limitations and Responsible Use

This is an educational machine learning and deployment demonstration.

- The dataset is small and does not represent real-world insurance claims history.
- The `$20,000` threshold is illustrative.
- Model probabilities should not be interpreted as clinically validated risk measures.
- The model is not validated for real insurance pricing or underwriting decisions.
- Fairness, calibration, privacy, and external validation would be necessary for real-world deployment.
- No demonstrated business cost savings are claimed.
- CI synthetic test results must not be interpreted as model accuracy benchmarks.
- The current demo rate limiter is in-memory and intended for a small portfolio application.
- The public deployment is not designed or claimed to be a production-grade regulated insurance system.

**Do not enter real patient information or confidential customer data into the public demo.**

## Related Project

**[Medical Insurance Cost Risk Prediction — Model Development](https://github.com/jeyhunaliyevv/medical-insurance-cost-risk-prediction)**

The source project documents data analysis, feature engineering, model training, evaluation, and CatBoost model selection.

This repository focuses on the next stage: making a trained model available through a tested API and a live cloud-hosted demonstration.

## Author

**Jeyhun Aliyev**

Data Scientist | AI/ML Engineer

[GitHub Profile](https://github.com/jeyhunaliyevv)

---

*Built as an independent machine learning engineering portfolio project demonstrating model serving, API security, Docker containerization, automated testing, and AWS cloud deployment.*
