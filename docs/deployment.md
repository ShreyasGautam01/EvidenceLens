# Deployment (single node, low/mid capacity)

This is the deployment shape the project targets today: **one machine, a handful of
users, SQLite, one API process and one worker process**. It is designed to be robust
and private, not horizontally scalable. Scale-up triggers are listed at the end.

## Prerequisites

- Docker with Compose v2
- A domain (or `localhost`) for TLS
- An LLM endpoint (hosted OpenAI-compatible API, or a local Ollama/vLLM server)
- ~10 GB disk for the image, models and data

## Quickstart

1. Create `.env` next to `docker-compose.yml`:

   ```dotenv
   DOMAIN=localhost
   EVIDENCELENS_API_TOKEN=change-me-to-a-long-random-value

   EVIDENCELENS_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
   EVIDENCELENS_LLM_MODEL=gemini-3.5-flash-lite
   EVIDENCELENS_LLM_API_KEY=...
   # EVIDENCELENS_LLM_PROFILE=openai
   ```

   Generate the token with:
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

2. Build and start:

   ```powershell
   docker compose up -d --build
   ```

3. Initialize the database (migrations run here, never implicitly):

   ```powershell
   docker compose exec evidencelens evidencelens db init
   ```

4. Add and index documents:

   ```powershell
   docker compose cp .\paper.pdf evidencelens:/tmp/paper.pdf
   docker compose exec evidencelens evidencelens add /tmp/paper.pdf
   docker compose exec evidencelens evidencelens index
   ```

   The first index downloads the embedding and reranker models into the
   `model-cache` volume (~150 MB).

5. Open `https://<domain>/` (or `http://localhost/`). Enter the API token in the UI
   header when the API is token-protected.

## What runs where

| Service | Role | Exposure |
|---|---|---|
| `evidencelens` | FastAPI + UI, SQLite, indexing CLI | Internal only (`expose: 8000`) |
| `caddy` | TLS termination, reverse proxy | Publishes 80/443 |

The app binds `0.0.0.0` **inside** the Compose network and refuses to do so without a
token; Caddy is the only externally published service.

## Background jobs

Ingestion and indexing can be queued instead of blocking:

```powershell
docker compose exec evidencelens evidencelens add --queue /tmp/paper.pdf
docker compose exec evidencelens evidencelens worker --once
docker compose exec evidencelens evidencelens jobs list
```

For continuous processing run a worker service (add a second Compose service with
`command: ["evidencelens", "worker"]`) or a scheduled `worker --once`.

## Backups

The database is the state; ANN artifacts and model caches are rebuildable.

```powershell
docker compose exec evidencelens evidencelens db backup /data/backups/manual.db
docker compose cp evidencelens:/data/backups/manual.db .\backup.db
```

Schedule this daily and copy it off the host. Restore:

```powershell
docker compose down
docker compose cp .\backup.db evidencelens:/data/evidencelens.db
docker compose up -d
```

Test a restore before you need one.

## Retention

```powershell
docker compose exec evidencelens evidencelens db prune --traces-days 90 --cache-days 30
docker compose exec evidencelens evidencelens db gc
```

## Upgrades

1. Back up.
2. `docker compose build && docker compose up -d`.
3. `docker compose exec evidencelens evidencelens db init` to apply migrations.
4. If the embedding model changed, `evidencelens index --rebuild`.

Migrations are checksummed and transactional; a modified migration is refused.

## Security posture

- Keep Caddy (TLS) in front; never publish the app port directly.
- Add proxy authentication (basic auth, OAuth proxy) before exposing to the internet.
  The API bearer token is a shared secret, not user identity.
- Documents are private; a hosted LLM receives retrieved text. Decide this explicitly
  or point `EVIDENCELENS_LLM_BASE_URL` at a local model.
- Retrieved documents are treated as untrusted data in prompts, but prompt injection
  is mitigated, not eliminated. Do not give the generation model tools.
- Use disk encryption for the data volume and restrict `.env` permissions.
- There are no user accounts or per-user isolation yet: one token sees all data.

## Scaling triggers (upgrade only when measured)

| Trigger | Action |
|---|---|
| More than ~3 concurrent users or `database is locked` | Postgres, multiple API workers |
| Documents larger than ~10 GB | Object storage |
| Long ingest backlog | Dedicated queue (RQ/Celery) and worker pool |
| More than 1M units or ANN p95 > 100 ms | Dedicated vector service |
| Multiple organisations | Accounts, workspaces, quotas, billing |

The ports (`Embedder`, `Reranker`, `LLM`, `VectorIndex`, `Store`) keep each upgrade an
adapter change rather than a rewrite.
