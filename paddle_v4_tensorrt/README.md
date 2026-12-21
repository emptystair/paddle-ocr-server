# paddle_v4_tensorrt

GPU-accelerated OCR server and production client for processing PDF documents using PP-OCRv4/v5 models via ONNX Runtime with TensorRT.

## Architecture

The system has two main components:

1. **Server** — A FastAPI service running inside Docker that renders PDF pages and performs OCR using direct ONNX Runtime inference with TensorRT acceleration. No RapidOCR or PaddlePaddle dependency.
2. **Client** — An async Python application that streams documents from a Supabase database, submits batches to the server, and writes results back.

### OCR Pipeline

```
PDF file
  → pypdfium2 renders page at configured DPI
  → Detection model locates text regions (DB postprocessing)
  → Text regions cropped and sorted top-to-bottom
  → Recognition model decodes text per crop (CTC greedy decode)
  → Results returned as structured JSON
```

The orientation classifier is **disabled** — it's unreliable at DPI=100 on thin crops and was the single biggest source of accuracy loss.

### Server Internals

- **Threaded shared-engine workers**: `NUM_WORKERS` (default `8`) worker threads share `NUM_ENGINES` (default `2`) thread-safe `OCREngine` instances — cutting idle RAM from ~21 GiB to ~3.5 GiB and VRAM from ~9.2 GiB to ~2.6 GiB while scaling to ~49 pages/sec wall-clock (~59 pages/sec server-side).
- **Serialized PDFium LRU renderer**: A shared LRU `PDFRenderer` serializes `pypdfium2` calls behind a lock (required for `libpdfium` thread safety) and avoids re-opening each PDF across dispatcher and worker threads.
- **Explicit TensorRT dynamic profiles**: `DET` (`64×64` → `1408×832` opt → `1920×1920`) and `REC` (`1×3×48×64` → `4×3×48×512` opt → `16×3×48×3200`) compile into 2 cached dynamic-shape TRT 10 engines (~6 min cold build once, <1s warm restart) with zero aspect-ratio shape snapping.
- **Fused GPU `TopK(k=1)` recognition head + width-grouped batching**: `ch_PP-OCRv5_mobile_rec_argmax.onnx` (generated via `build_rec_argmax_model.py`) computes argmax + max probability directly on the GPU, shrinking per-crop D2H transfer from 3.4–28 MB to ~1–5 KB and enabling `REC_BATCH_SIZE=8` width-grouped batching with 100% parity to `batch=1`.

## Quality

Validated against Google Cloud Vision API at 300 DPI as the gold standard:

| Dataset | TRT Accuracy | Paddle V3 Accuracy |
|---------|-------------|-------------------|
| 20-doc tuning set | 99.0% | 99.1% |
| 50-doc validation set | 98.9% (median 98.3%) | 99.1% (median 98.7%) |

The remaining ~1% gap is character-level recognition errors on degraded pre-2000 scans — a model limitation at DPI=100, not a pipeline issue.

See [FINDINGS.md](FINDINGS.md) for the full tuning journey and parameter experiments.

## Throughput

At DPI=100 with 8 worker threads, 2 shared engines, `REC_BATCH_SIZE=8`, and the fused GPU `TopK(k=1)` recognition head on a single RTX 4090 (CUDA 12.6 / TensorRT 10.9 / ONNX Runtime 1.23.2):

- **49.3 pages/sec** wall-clock (**58.7 pages/sec** server-side) on 100 Wake/Durham/Orange PDFs (800 pages)
- **2.6 GiB idle / 3.1 GiB peak VRAM** (coexists cleanly with a 17 GiB local LLM on the same 24 GiB 4090)
- **3.5 GiB idle / 4.0 GiB peak host RAM** (down from 20.7–22.6 GiB under the old 8-process server)

| Config | Host RAM (peak) | GPU VRAM (peak) | Wall Pages/sec |
|--------|-----------------|-----------------|----------------|
| Legacy 8-process (TRT 8.6, raw logits) | 22.6 GiB | 9.7 GiB | 10.2 |
| Threaded + GPU TopK + batch=8 (TRT 8.6) | 2.7 GiB | 2.6 GiB | 44.3 |
| **Threaded + GPU TopK + batch=8 (TRT 10.9)** | **4.0 GiB** | **3.1 GiB** | **49.3** |

## Quick Start

### Start the server

First, if `models/PP-OCRv5/ch_PP-OCRv5_mobile_rec_argmax.onnx` isn't present yet (`.onnx` files are gitignored), generate it from the base v5 recognition model:

```bash
python3 paddle_v4_tensorrt/build_rec_argmax_model.py \
  paddle_v4_tensorrt/models/PP-OCRv5/ch_PP-OCRv5_mobile_rec.onnx \
  paddle_v4_tensorrt/models/PP-OCRv5/ch_PP-OCRv5_mobile_rec_argmax.onnx \
  --mode topk
```

Then build and start the server:

```bash
cd paddle_v4_tensorrt
docker compose up -d --build
```

This builds the image (if needed) and starts the server on port **8003**. PDF files are mounted read-only from the shared roots `/mnt/models` and `/mnt/storage`. First startup compiles the 2 dynamic TensorRT engines into `paddle_v5_trt_cache_trt10` (~6 min); subsequent restarts take <1s.

To use PP-OCRv4 models instead of v5:

```bash
docker compose -f docker-compose.v4.yml up -d
```

### Cloud deployment (low memory)

A threaded variant in `cloud/` trades ~12% throughput for ~85% memory savings (~3 GB vs ~21 GB). See [cloud/README.md](cloud/README.md) for details.

```bash
cd paddle_v4_tensorrt/cloud
docker compose up -d
```

### Run the client

Process new (unprocessed) documents:

```bash
python3 -m paddle_v4_tensorrt.client.main --mode new
```

Reprocess existing documents:

```bash
python3 -m paddle_v4_tensorrt.client.main --mode reprocess
```

### Check server health

```bash
curl http://localhost:8003/health
```

## Server API

### `POST /process`

Submit PDFs for OCR processing.

```json
{
  "pdf_paths": ["/mnt/storage/nc/durham/2026/04/13/DOC264S131_202600261-1.pdf"],
  "priority": 0,
  "dpi": 100
}
```

Returns `{ "job_id": "..." }`.

### `GET /status/{job_id}`

Poll job progress. Returns status (`queued`, `processing`, `completed`, `failed`, etc.), page counts, and timing.

### `GET /results/{job_id}`

Fetch completed results. Returns structured output keyed by PDF path and page number:

```json
{
  "results": {
    "/mnt/storage/.../file.pdf": {
      "1": {
        "text_lines": [
          {"text": "...", "confidence": 0.95, "bbox": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]}
        ],
        "status": "success"
      }
    }
  }
}
```

### `GET /health`

Server health including GPU memory, temperature, CPU/memory usage, ORT version, and available providers.

### `GET /stats`

Global statistics: total jobs, completed jobs, total pages, average throughput.

## Client CLI

```
python3 -m paddle_v4_tensorrt.client.main [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--mode new\|reprocess` | Process unprocessed documents or reprocess existing ones |
| `--target N` | Stop after N documents |
| `--start-date YYYY-MM-DD` | Filter by recorded_at start date |
| `--end-date YYYY-MM-DD` | Filter by recorded_at end date |
| `--year YYYY` | Shorthand for a full year range |
| `--uploaded-after YYYY-MM-DD` | Filter by created_at start date |
| `--uploaded-before YYYY-MM-DD` | Filter by created_at end date |
| `--today` | Only documents uploaded today |
| `--document-type TYPE [TYPE ...]` | Filter by document type (e.g., `"DEED OF TRUST"`) |
| `--server URL` | OCR server URL (default: `http://localhost:8003`) |
| `--batch-size N` | Documents per batch (default: 16) |
| `--max-concurrent N` | Max concurrent batches (default: 4) |
| `--pdf-path PATH` | Host PDF directory |
| `--container-path PATH` | Container PDF mount point |
| `-v, --verbose` | Debug logging |
| `-q, --quiet` | Errors only |

### Client Features

- **Streaming pipeline**: Producer fetches documents via keyset pagination (500 per chunk), consumer assembles and submits batches. Bounded buffer provides automatic backpressure.
- **Zero-text fallback**: Documents that return no text at DPI=100 are automatically resubmitted non-blocking at DPI=300 without stalling the main submission loop.
- **Non-blocking DB writes**: Results are queued to a background worker so database saves don't stall job polling.
- **Circuit breaker**: Database pool opens the circuit after 5 consecutive failures and attempts recovery after 60 seconds.

## Configuration

### Server Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_WORKERS` | 8 | Worker threads |
| `NUM_ENGINES` | 2 | Shared `OCREngine` instances |
| `DPI` | 100 | PDF rendering resolution |
| `INSTANCE_ID` | `v5_tensorrt` | Server identifier |
| `REC_BATCH_SIZE` | 8 | Width-grouped recognition batch size |
| `REC_WIDTH_STEP` | 128 | Recognition width quantization step (px) |
| `DET_DB_THRESH` | 0.3 | Detection binarization threshold |
| `DET_DB_BOX_THRESH` | 0.5 | Minimum detection box confidence |
| `DET_DB_UNCLIP_RATIO` | 1.6 | Text region expansion factor |
| `DET_LIMIT_SIDE_LEN` | 1920 | Max detection input dimension |
| `TEXT_SCORE` | 0.3 | Minimum recognition confidence |
| `DET_MODEL_PATH` | (v5 mobile det ONNX) | Detection model path |
| `REC_MODEL_PATH` | (v5 mobile rec TopK ONNX) | Recognition model path (supports both fused 2-output TopK/ArgMax and legacy 3D logits) |
| `REC_KEYS_PATH` | (v5 keys) | Character dictionary path |
| `DET_TRT_MIN_SHAPE` / `OPT` / `MAX` | `64×64` / `1408×832` / `1920×1920` | Explicit TensorRT dynamic profile for detection |
| `REC_TRT_MIN_SHAPE` / `OPT` / `MAX` | `1×3×48×64` / `4×3×48×512` / `16×3×48×3200` | Explicit TensorRT dynamic profile for recognition |
| `TRT_ENGINE_CACHE_PATH` | `/app/trt_cache` | TensorRT engine cache directory |

### Client Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_SERVER_URL` | `http://localhost:8003` | Server URL |
| `DATABASE_PASSWORD` | — | Supabase database password |
| `DB_MAX_CONNECTIONS` | 6 | Connection pool size |
| `HOST_PDF_PATH` | `/mnt/models` | Primary PDF root on host |
| `CONTAINER_PDF_PATH` | `/mnt/models` | Primary PDF root inside container |
| `FALLBACK_PDF_PATH` | `/mnt/storage` | Secondary PDF root on host |
| `CONTAINER_FALLBACK_PDF_PATH` | `/mnt/storage` | Secondary PDF root inside container |
| `BATCH_SIZE` | 16 | Documents per submission batch |
| `MAX_CONCURRENT_BATCHES` | 4 | Parallel batch limit |
| `FALLBACK_DPI` | 300 | DPI for zero-text retry |

## Stack

- **Runtime**: NVIDIA CUDA 12.6, cuDNN 9, TensorRT 10.9 (Ubuntu 24.04, Python 3.12)
- **Inference**: ONNX Runtime 1.23.2 (`TensorrtExecutionProvider`, FP16)
- **Models**: PP-OCRv5 mobile det + PP-OCRv5 mobile rec with fused GPU `TopK(k=1)` head (or PP-OCRv4)
- **PDF rendering**: `pypdfium2==5.15.2` (pinned, lock-serialized shared LRU cache)
- **Server**: FastAPI + uvicorn
- **Client**: asyncio + aiohttp + asyncpg
- **Database**: PostgreSQL (Supabase)

## Project Structure

```
paddle_v4_tensorrt/
├── server.py                  # FastAPI OCR server (threaded shared-engine + GPU TopK)
├── build_rec_argmax_model.py  # Appends fused GPU TopK(k=1)/ArgMax head to rec ONNX model
├── Dockerfile                 # CUDA 12.6 + cuDNN 9 + TensorRT 10.9 + ORT 1.23.2 image
├── docker-compose.yml         # PP-OCRv5 models, port 8003
├── docker-compose.v4.yml      # PP-OCRv4 models, port 8004
├── FINDINGS.md                # Optimization results and tuning history
├── models/
│   ├── PP-OCRv4/              # v4 det, rec, cls ONNX models + keys
│   └── PP-OCRv5/              # v5 mobile det, rec, rec_argmax ONNX models + keys
├── client/
│   ├── main.py                # CLI entry point
│   ├── client.py              # Main orchestrator (producer-consumer + non-blocking fallback)
│   ├── config.py              # Configuration from env/CLI args
│   ├── database.py            # Async PostgreSQL pool + document operations
│   ├── job_submitter.py       # HTTP client for server API
│   ├── path_builder.py        # PDF path resolution and validation
│   └── result_processor.py    # OCR result extraction and formatting
├── cloud/
│   ├── server.py              # Cloud server mirror (same threaded shared-engine code)
│   ├── Dockerfile             # Cloud Dockerfile
│   ├── docker-compose.yml     # Cloud PP-OCRv5 config
│   ├── docker-compose.v4.yml  # Cloud PP-OCRv4 config
│   └── README.md              # Cloud deployment docs
├── compare_accuracy.py        # Benchmark: TRT vs Paddle V3
└── compare_mobile_vs_server.py # Benchmark: v5 mobile vs server models
```
