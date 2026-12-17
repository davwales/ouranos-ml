# ouranos-ml

## Description

This project houses both the experimentation and hosting stages of Ouranos machine learning projects. These projects are used to facilitate intelligent features in the Ouranos Pantheon application, such as providing chat completions for the Hermes module.

## Prerequisites

- You must have `uv` installed

## Usage

### Running the API locally

1. If you have not already, create a virtual environment.

```bash
uv venv
```

2. Install dependencies.

```bash
uv sync
```

3. Run using uvicorn. Either of the following commands will work.

```bash
uv run start
uv run ouranos_ml
```

For local development, `uv run dev` serves on `127.0.0.1` and reloads when files under `src/` change.

4. Run using docker.

```bash
docker build -t ouranos-ml .
docker run --gpus=all -d -p 8000:8000 ouranos-ml
```

### Local telemetry

`compose.yml` runs a local Grafana stack (`grafana/otel-lgtm`: Loki, Tempo and Prometheus). `telemetry.env` points a source run at it:

```bash
podman compose up -d
uv run --env-file telemetry.env opentelemetry-instrument ouranos_ml
```

Grafana is at http://localhost:3001 (admin/admin), and logs are under `{app="Ouranos.Ml"}`. Plain `uv run dev` has no OpenTelemetry, but it still ships logs if you set `LOKI_BASE_URL=http://localhost:3100`.

### Deployment

Production runs the published image as a rootless Podman quadlet, `deploy/ouranos-ml.container`, which carries the production environment and GPU passthrough. Install it once on the host:

```bash
loginctl enable-linger                     # keep user services running without a login session
mkdir -p ~/.config/containers/systemd
cp deploy/ouranos-ml.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start ouranos-ml
systemctl --user enable --now podman-auto-update.timer
```

Every merge to `main` publishes `ghcr.io/davwales/ouranos-ml:latest` and `:sha-<short commit sha>`, and each release also publishes `:<version>` (see `CHANGELOG.md`). `podman-auto-update.timer` checks `:latest` daily, pulls a new image and restarts the service. If the new container doesn't pass `/health` within 5 minutes, it rolls back to the previous image. For more frequent checks, set `OnCalendar` with `systemctl --user edit podman-auto-update.timer`.

- **Check:** `podman auto-update --dry-run`, then `journalctl --user -u ouranos-ml`.
- **Roll back:** set `Image=` in the installed quadlet to a `:<version>` or `:sha-<sha>` tag, then run `systemctl --user daemon-reload && systemctl --user restart ouranos-ml`.
- **Change config:** edit `deploy/ouranos-ml.container`, copy it again, then reload and restart.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat/completions` | OpenAI-compatible chat completions, streamed (SSE) or not |
| POST | `/responses` | OpenAI-compatible Responses API, proxied to the LLM backend |
| POST | `/embeddings` | OpenAI-compatible embeddings |
| GET | `/models` | Lists the models available on the LLM backend |
| POST | `/images/generations` | Generates images through SwarmUI, streamed (SSE) or not, with optional LoRAs |
| POST | `/images/edits` | Edits an image by instruction with optional reference images (edit models), or redraws it or a masked area (img2img, inpainting), through SwarmUI |
| POST | `/images/animations` | Animates an image into a short clip (animated WebP or GIF) with a SwarmUI image-to-video model |
| GET | `/images/models` | Lists the SwarmUI image models and their defaults |
| GET | `/images/loras` | Lists the SwarmUI LoRAs that image requests can apply |
| POST | `/plutus/forecast` | Forecasts prices and volume from 30-point daily sequences, optionally as p10/p50/p90 bands (`samples`). `model` picks `plutus-forecasting-v2` (default; up to 7 days) or `plutus-forecasting-v1` (the original LSTM; no horizon limit) |
| GET | `/plutus/model` | Describes a forecast model (`model`, default the configured one): sequence length, feature order, horizon, and the hold-out metrics its training run recorded |
| GET | `/health` | Reports the health of the service and its backends |

### Configuration

Settings are read from environment variables or a `.env` file in the working directory.

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | empty | When set, every endpoint except `/health` requires `Authorization: Bearer <key>` and answers a 401 without it; empty leaves the API open |
| `LLM_OPENAI_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible LLM backend (llama.cpp, Ollama, ...) |
| `LLM_API_KEY` | `ouranos_ml` | Bearer key sent to the LLM backend, for one started with `--api-key`; backends without a key ignore it |
| `HEALTH_CHECK_TIMEOUT_SECONDS` | `5.0` | Timeout for each backend probe in `/health` |
| `PORT` | `8000` | Port the API listens on |
| `MODELS_DIR` | `models` | Directory holding trained model artifacts |
| `PLUTUS_FORECAST_MODEL_NAME` | `plutus-forecasting-v2` | Model subdirectory `/plutus/forecast` uses when a request sets no `model` |
| `LOG_LEVEL` | `INFO` | Minimum log level |
| `LOG_JSON` | unset | JSON console logs; unset means JSON when `LOKI_BASE_URL` is set, pretty otherwise |
| `LOG_APP_NAME` | `Ouranos.Ml` | The `app` label on Loki log lines |
| `LOKI_BASE_URL` | empty | Loki server to push logs to; empty disables the Loki sink |
| `LOKI_TENANT_ID` | `tenant1` | Loki tenant, sent as `X-Scope-OrgID` |
| `SWARMUI_BASE_URL` | empty | SwarmUI server for `/images`; empty disables image generation |
| `SWARMUI_TOKEN` | empty | Sent as the `swarm_token` cookie, for SwarmUI servers that require accounts |
| `SWARMUI_DEFAULT_MODEL` | `flux-2-klein-9b` | Image model used when a request names none |
| `SWARMUI_GENERATION_TIMEOUT_SECONDS` | `600.0` | Maximum time for one image generation request |
| `LOW_VRAM_MODE` | `false` | For an LLM backend and SwarmUI that share a GPU without the VRAM to hold their models at once: text, image and video requests take turns, and the models of the others are unloaded when the turn changes |

OpenTelemetry tracing and metrics are configured with the standard `OTEL_*` environment variables and only apply when the app runs under `opentelemetry-instrument`, as the Docker image does. See `deploy/ouranos-ml.container` for the values used in production and `telemetry.env` for local ones.

### Running an experiment

1. Create your experiment within the `src/experiments` directory, declaring its options in `add_arguments`.
2. Add your experiment class to `EXPERIMENTS` in `src/experiments/main.py`.
3. Execute your experiment. Experiment-only dependencies (polars) live in the `experiments` dependency group, which `uv sync` and the Docker image leave out.

```bash
uv run --group experiments experiment {your_experiment_name} [options]
```

Alternatively, install every group once with `uv sync --all-groups` and run `uv run experiment {your_experiment_name}`. `uv run experiment {your_experiment_name} --help` lists the experiment's options. For example, a quick development run of the forecasting model on 50 symbols that writes to a scratch directory instead of over the served model:

```bash
uv run experiment plutus_forecasting --symbol-limit 50 --epochs 20 --output-dir /tmp/plutus-scratch
```

### Plutus forecasting

The experiment trains on a daily CSV of one market. Export it from a pantheon database (a local one seeded from production with pantheon's `dev/seed-from-prod.sh` keeps daily VWAP, min, max and volume exact). Leave out today's partial day:

```bash
mkdir -p datasets && psql postgresql://psql:psql@localhost:5432/pantheon -c "\copy (
  SELECT d.symbol_id AS \"symbolId\", d.bucket, d.total_spent / d.volume AS \"averagePrice\",
         d.min_price AS \"minPrice\", d.max_price AS \"maxPrice\", d.volume
  FROM plutus.trades_daily d
  JOIN plutus.symbols s ON s.id = d.symbol_id JOIN plutus.markets m ON m.id = s.market_id
  WHERE m.name = 'OSRS' AND d.volume > 0 AND d.bucket < date_trunc('day', now())
  ORDER BY 1, 2) TO 'datasets/plutus.trades.training.daily.csv' CSV HEADER"
uv run experiment plutus_forecasting --output-dir models/plutus-forecasting-v2
```

It keeps complete 30-day windows (as pantheon sends them) whose median daily traded value reaches `--min-traded-value` (50M). It splits them by date: the last `--test-days` (42) window end days are held out, the `--val-days` (21) before them stop training early, and a gap of 8 days between splits keeps targets from leaking. A run takes a few minutes on a GPU. It writes `metrics.json`, which scores the held-out average price per horizon for the model, last value and the 3-day median:

- `median_error_pct` and `median_bias_pct`: of the predicted price against the realised one.
- `direction_accuracy_pct`: on days the price moved.
- `rank_ic`: Spearman correlation across symbols, per day, of the predicted and realised move from the last price. This is what pantheon's margin ranks by.
- `path_rank_ic`: the same for the move from day 1 to day *h*, which a buyer who sees the forecast can still catch. This is the number to watch when choosing what to trade.
- `coverage`: the share of outcomes below each predicted quantile (ideally 10/50/90).

## Contributing

At this point in time I am not interested in having additional contributors.
