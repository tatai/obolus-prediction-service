# Transaction ML Service

Machine Learning service for transaction normalization and categorization using FastText.

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager

## Installation

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Adding dependencies

```bash
uv add <package-name>
uv add --dev <package-name>
```

## Running the Application

```bash
# Development
uvicorn application.app:app --reload --port 8000

# Production
uvicorn application.app:app --host 0.0.0.0 --port 8000 --workers 4
```

The models (`models/normalization_model.bin` and `models/categorization_model.bin`) must exist before starting. They are created via the training endpoints.

## Configuration

| Variable    | Default       | Description                                        |
|-------------|---------------|----------------------------------------------------|
| `HOST`      | `127.0.0.1`   | Host address                                       |
| `PORT`      | `8000`        | Port number                                        |
| `LOG_LEVEL` | `INFO`        | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`)|
| `RELOAD`    | `False`       | Auto-reload on code changes (development only)     |

## API

Interactive documentation available at `http://localhost:8000/docs`.

### Predict name and place

**`POST /transactions/name/predict`**

```json
// Request
{ "text": "mercadona cizur" }

// Response
{
  "names": [{ "label": "mercadona", "confidence": 0.984 }],
  "places": [{ "label": "cizur", "confidence": 0.942 }]
}
```

### Predict category

**`POST /transactions/category/predict`**

```json
// Request
{ "nameLabel": "mercadona" }

// Response
{
  "categories": [{ "label": "supermercados", "confidence": 0.962 }]
}
```

### Train name model

**`POST /models/name`**

```json
// Request
{
  "data": [
    { "text": "mercadona cizur", "labels": { "name": "mercadona", "place": "cizur" } },
    { "text": "telpark",         "labels": { "name": "telpark" } }
  ]
}

// Response
{ "samplesCount": 2 }
```

### Train category model

**`POST /models/category`**

```json
// Request
{
  "data": [
    { "name": "mercadona", "label": "supermercados" },
    { "name": "telpark",   "label": "parking" }
  ]
}

// Response
{ "samplesCount": 2 }
```

### Health check

**`GET /health`** → `{ "status": "ok" }`

### Error responses

Validation errors return HTTP 400:

```json
{ "errors": [{ "field": "text", "code": "required" }] }
```

## Testing

```bash
pytest
```

## License

MIT
