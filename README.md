# Medical Insurance Risk — ML Model Deployment


[![API Tests and Docker Build](https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker/actions/workflows/ci.yml/badge.svg)](https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker/actions/workflows/ci.yml)

An end-to-end ML engineering project demonstrating **CatBoost model deployment on AWS EC2** using FastAPI, Docker, HTTPS, and automated testing.

Built upon the [Medical Insurance Cost Risk Prediction](https://github.com/jeyhunaliyevv/medical-insurance-cost-risk-prediction) project, with a focus on model serving, API security, containerization, and cloud deployment.

## Live Demo

**[Try the Live Prediction Demo](https://medical-risk-jeyhun.duckdns.org/demo)**

Enter sample customer details and generate real-time predictions using the CatBoost model hosted on AWS.

- Interactive prediction interface
- No login or API key required for demo access
- HTTPS-secured connection
- Rate-limited public endpoint

## Tech Stack

| Component | Technology |
|---|---|
| Machine Learning | CatBoost, Scikit-learn |
| Backend | Python, FastAPI, Pydantic |
| Data Processing | Pandas, NumPy |
| Cloud | AWS EC2, Ubuntu |
| Containerization | Docker |
| HTTPS / Proxy | Caddy |
| Security | API Key Authentication, Rate Limiting |
| Testing & CI | Pytest, GitHub Actions |

## Architecture

**Public Demo:**

Browser → HTTPS (Caddy) → FastAPI → Feature Engineering → CatBoost → Prediction

**Protected API:**

Authorized Client → X-API-Key → FastAPI → CatBoost → Prediction

The application runs inside a Docker container on AWS EC2. Only the demo routes are publicly accessible through the HTTPS reverse proxy.

## Model & Predictions

The model predicts the probability of medical insurance charges exceeding an illustrative **$20,000 threshold**.

**Input features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`

Example prediction for a 55-year-old smoker with BMI 36.5:

| Output | Result |
|---|---|
| High-cost probability | **99.03%** |
| Predicted high cost | True |
| Decision threshold | 0.50 |

This is an example inference result, not a model accuracy metric.

## API Endpoints

| Endpoint | Purpose | Access |
|---|---|---|
| `GET /health` | Model readiness | Internal |
| `POST /predict` | Authenticated inference | API key |
| `GET /demo` | Interactive demo | Public |
| `POST /demo/predict` | Demo predictions | Public, rate-limited |
| `GET /docs` | Swagger documentation | Internal |

Protected API requests use the `X-API-Key` header. The production key is stored outside the repository.

## Run Locally

**1. Clone and install:**

```bash
git clone https://github.com/jeyhunaliyevv/ml-model-deployment-fastapi-docker.git
cd ml-model-deployment-fastapi-docker
pip install -r requirements-dev.txt
```

**2. Train the selected model:**

Download the [public insurance dataset](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) to `data/insurance.csv`, then run:

```bash
python -m scripts.train_model --data data/insurance.csv
```

**3. Run the API:**

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/demo`.

**4. Run tests:**

```bash
python -m pytest tests -v
```

## Docker & AWS Deployment

The application is deployed on **AWS EC2 (Ubuntu 24.04)** using Docker.

Deployment includes:

- Dockerized FastAPI inference service
- Trained CatBoost model hosted on EC2
- HTTPS reverse proxy with Caddy
- Restricted AWS Security Group rules
- Environment-based API key configuration
- Public interactive prediction demo
- Docker logs and resource monitoring

**Docker build:**

```bash
docker build -t medical-risk-api .
```

The trained model artifact (`best_model.joblib`) is excluded from GitHub and must be generated before building the image.

## Testing & GitHub Actions

**18 automated tests passed locally**, covering model inference, input validation, authentication, error handling, demo access, and rate limiting.

GitHub Actions automatically runs tests, builds the Docker image, and verifies container inference using a temporary model trained on fictional data.

AWS deployment updates are currently performed manually; automated deployment to EC2 is not implemented.

## Limitations

This project uses a small public educational dataset and an illustrative high-cost threshold. Predictions are not suitable for clinical, insurance pricing, or underwriting decisions.

Model artifacts and production API secrets are not published. Do not submit real patient or confidential customer data to the demo.

## Author

**Jeyhun Aliyev**  
Data Scientist | AI/ML Engineer

[GitHub](https://github.com/jeyhunaliyevv) | [Live Demo](https://medical-risk-jeyhun.duckdns.org/demo)
