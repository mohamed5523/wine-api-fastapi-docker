# wine-api

A FastAPI service that predicts which of three grape cultivars (`class_0`, `class_1`, `class_2`) a wine comes from, using four lab measurements, with input validation, pytest tests and a Docker image.

## Project layout

```
wine-api/
├── src/train.py          trains the model and writes models/wine_model.joblib
├── app/main.py           FastAPI app: GET /health and POST /predict
├── app/schemas.py        request and response schemas (Pydantic)
├── models/               the saved model bundle
├── tests/test_api.py     API tests
├── pytest.ini
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Setup (Windows, Command Prompt)

Python 3.13 is used, the same minor version as the `python:3.13-slim` image in the Dockerfile.

```
cd wine-api
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Train

```
python src/train.py
```

This writes `models/wine_model.joblib`, a dictionary with the keys `model` (a `StandardScaler` + `LogisticRegression` pipeline) and `classes` (the three class names). The features are used in this order: alcohol, flavanoids, color_intensity, proline. The model is trained on all 178 wines in scikit-learn's wine dataset for teaching only. It is not evaluated, so it should not be treated as a validated model.

## Test

```
python -m pytest -v
```

11 tests run: the health check, one valid prediction, seven invalid values over all four fields (including a word instead of a number), an extra field and a missing field. Every rejected request must return 422 with `loc` pointing to the field at fault, and the tests also check that the model is never called for it.

## Build and run with Docker

Docker Desktop must be running.

```
docker build -t wine-api:0.1 .
docker run -d --name wine-api -p 8080:8000 wine-api:0.1
```

Inside the container, uvicorn listens on port 8000 (`EXPOSE 8000`). On my machine port 8000 is already taken by another service, so the container's port 8000 is published on host port 8080, as the brief's troubleshooting section suggests. Where port 8000 is free, `-p 8000:8000` serves the same API at http://localhost:8000/docs.

Open http://localhost:8080/docs and send a request to `POST /predict`. To check the port mapping and the user inside the container:

```
docker ps --filter name=wine-api
docker run --rm wine-api:0.1 whoami
```

`whoami` prints `appuser`: the container does not run as root. Stop and remove the container with:

```
docker stop wine-api
docker rm wine-api
```

## API

`GET /health` returns `{"status": "ok"}`.

`POST /predict` takes:

```json
{"alcohol": 13.2, "flavanoids": 2.8, "color_intensity": 5.0, "proline": 1000}
```

and returns:

```json
{"prediction": "class_0", "probability": 0.95}
```

`probability` is the model's probability for the predicted class, rounded to 3 decimals.

Input limits. Each one sits a little outside the range seen in the wine data, so real wines pass and impossible or far-off values get a 422:

| Field | Range in the data | Accepted |
|---|---|---|
| alcohol (% vol) | 11.03 to 14.83 | 8 to 16 |
| flavanoids | 0.34 to 5.08 | 0 to 6 |
| color_intensity | 1.28 to 13.0 | above 0, up to 15 |
| proline (mg/L) | 278 to 1680 | 0 to 2000 |

Any field that is not in the schema is rejected (`extra="forbid"`).

## Notes

- An AI assistant helped write the code and this README. One thing that was checked and corrected: `src/train.py` calls `load_wine(as_frame=True)`, which needs pandas, and pandas is not in the brief's package list. In a fresh environment the training script would fail, so `pandas` is pinned in `requirements.txt`. `pydantic` is pinned too, because `app/schemas.py` imports it directly.
- Starlette 1.10 warns that its `TestClient` should use `httpx2` instead of `httpx`. The assignment asks for `httpx`, so `pytest.ini` ignores that one warning by its exact message.
- The data is scikit-learn's built-in wine dataset, so no personal data is involved.
