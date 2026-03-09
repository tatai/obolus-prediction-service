# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
uv pip install -e ".[dev]"

# Run development server
uvicorn application.app:app --reload --port 8000
# or
python main.py

# Run all tests
pytest

# Run a single test file
pytest test/api/test_api.py -v

# Run a single test
pytest test/api/test_api.py::test_health_check -v

# Add dependency
uv add <package-name>
uv add --dev <package-name>
```

Models must exist at `models/normalization_model.bin` and `models/categorization_model.bin` before starting the app. They can be trained via the `/models/name` and `/models/category` API endpoints.

## Architecture

This is a FastAPI service that uses FastText models for transaction text classification. It exposes two capabilities:

1. **Name normalization** — given raw transaction text (e.g. `"mercadona cizur"`), predicts a normalized name and optional place using a multi-label FastText model. Labels use prefixes: `__label__name_<value>` and `__label__place_<value>`.

2. **Category prediction** — given a normalized name, predicts a spending category using a separate FastText model with `__label__<category>` format.

### Key design decisions

- `core/model_loader.py` — `ModelLoader` is a singleton that loads both FastText models at startup. It fails hard if model files are missing.
- Models are retrained at runtime via POST endpoints (`/models/name`, `/models/category`). Training writes a timestamped `.txt` file, trains a new FastText model, saves it to `models/`, and hot-reloads it via `model_loader.reload_*()`.
- `core/` contains pure business logic (models, prediction, training) with no FastAPI dependency.
- `application/` contains the FastAPI layer: controllers map HTTP requests to `core/` functions, and translate `core/` dataclasses to Pydantic response models.
- Validation errors from Pydantic are caught by a custom handler in `application/exceptions.py` and returned as `{"errors": [{"field": "...", "code": "..."}]}`.

### Layer structure

```
application/controller/<domain>/  → FastAPI router, request/response Pydantic models
core/prediction/predictor.py      → calls model_loader, returns core dataclasses
core/training/*_trainer.py        → writes training file, calls fasttext.train_supervised, hot-reloads model
core/model_loader.py              → singleton holding loaded fasttext models
config/settings.py                → model paths, server config (env vars: HOST, PORT, RELOAD, LOG_LEVEL)
```

### JSON serialization convention

All Pydantic models in `application/` use explicit `Field(alias="...")` on every field, even when the alias matches the Python name. This makes the JSON contract visible in the code.

- Fields whose JSON name differs from the Python name use camelCase alias: e.g. `name_label: str = Field(..., alias="nameLabel")`, `samples_count: int = Field(..., alias="samplesCount")`.
- All models carry `model_config = ConfigDict(populate_by_name=True)` so FastAPI can instantiate them by Python name or alias.
- `application/exceptions.py` uses `.model_dump(by_alias=True)` for manual serialization.
- FastAPI serializes response models with `by_alias=True` by default.

### Test conventions

- Tests live in `test/` with files named `*_test.py`
- Tests use `fastapi.testclient.TestClient` directly against the app — no mocking of models, so trained model files must exist to run tests
