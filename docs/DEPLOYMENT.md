# Production Deployment Guide

Findwise runs as a single non-root Docker container bound to `127.0.0.1:6060` behind Caddy automatic HTTPS.

## 1. Prepare Environment & Dataset

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
python scripts/ingest_dataset.py
python scripts/precompute_embeddings.py --limit 60
```

## 2. Run via Docker Compose

```bash
docker compose up -d --build
docker compose logs -f findwise
curl -s http://127.0.0.1:6060/api/v1/health | python3 -m json.tool
```

Resource limits in `docker-compose.yml` cap the container at `768M` RAM and `2.0` vCPUs. Runtime data and SQLite WAL databases persist in `./data` mounted at `/app/data`.

## 3. Caddy Reverse Proxy Configuration

```caddyfile
ragsystem.shikhabhadoria.online, ragsystem.yashgoyal.site {
    tls {
        on_demand
    }
    encode zstd gzip
    reverse_proxy 127.0.0.1:6060 {
        flush_interval -1
        header_up Host {host}
        header_up X-Forwarded-Proto https
        transport http {
            dial_timeout 10s
            response_header_timeout 60s
        }
    }
}
```

> Note: `flush_interval -1` ensures Server-Sent Events (`/api/v1/agent/stream`) flush immediately to the browser without proxy buffering.
