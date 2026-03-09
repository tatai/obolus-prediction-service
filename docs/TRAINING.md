# Training

Models are trained via API endpoints. Training writes a timestamped `.txt` file, fits a new FastText model, saves it to `models/`, and hot-reloads it in memory.

## Train name model

**`POST /models/name`**

Trains the normalization model to predict a normalized name and optional place from raw transaction text.

```json
// Request
{
  "data": [
    { "text": "eroski esquiroz", "labels": { "name": "eroski", "place": "esquiroz" } },
    { "text": "fnac",            "labels": { "name": "fnac" } }
  ]
}
```

```json
// Response
{ "samples_count": 2 }
```

**FastText format generated:**
```
__label__name_eroski __label__place_esquiroz eroski esquiroz
__label__name_fnac fnac
```

Multi-label classification with `loss='ova'` (one-vs-all).

## Train category model

**`POST /models/category`**

Trains the categorization model to predict a spending category from a normalized name.

```json
// Request
{
  "data": [
    { "name": "eroski",   "label": "supermercados" },
    { "name": "telpark",  "label": "parking" }
  ]
}
```

```json
// Response
{ "samples_count": 2 }
```

**FastText format generated:**
```
__label__supermercados eroski
__label__parking telpark
```

## Model parameters

Both models are trained with the same hyperparameters:

| Parameter     | Value | Description                      |
|---------------|-------|----------------------------------|
| `lr`          | 0.1   | Learning rate                    |
| `epoch`       | 300   | Training epochs                  |
| `wordNgrams`  | 2     | Bigrams                          |
| `dim`         | 50    | Vector dimension                 |
| `ws`          | 3     | Context window size              |
| `minCount`    | 1     | Minimum word occurrences         |
| `minn`/`maxn` | 0     | Character n-grams disabled       |

The name model additionally uses `loss='ova'` for multi-label support.

## Notes

- No concurrency control — avoid simultaneous training requests
- Previous model is overwritten with no backup
- Training data files are kept on disk (not deleted after training)
- FastText training progress is printed to stdout (`verbose=2`)
