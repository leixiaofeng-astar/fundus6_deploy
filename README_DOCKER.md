# Fundus AI Docker deployment

## Default test mode and a complete seven threshold request

Authentication is **disabled by default**: `FUNDUS_AUTH_ENABLED=false`. No API key
or Authorization header is required for upload, prediction, preview or CSV
export. `/api/v1/config` reports `auth_enabled=false`; the web key input is
disabled and displays the test-mode message. A configured old key alone no
longer enables authentication. Set the flag explicitly to true to require keys.
The service still binds to loopback by default. Enable authentication explicitly
when preparing the service for third-party access.

Run from the project root. The following Bash example sets all six disease
thresholds plus image quality, uploads one image and returns the saved AI result:

```bash
export API_BASE=http://127.0.0.1:5050
curl --fail-with-body -sS --max-time 120 \
  "$API_BASE/api/v1/predict" \
  -F 'file=@samples/FOJ-1000_L.jpg' \
  -F 'thresholds={"dr":0.377,"glaucoma":0.458,"amd":0.052,"myopia":0.063,"cataract":0.670,"dme":0.177}' \
  -F 'iqa_threshold=0.67'
```

Use `http://127.0.0.1:8056` for the current Mac preview; Docker defaults to 5050.
Replace the image path and values as needed. All thresholds must be finite and
strictly between zero and one. Keep IQA in the separate `iqa_threshold` field,
not inside the disease JSON. No image-ID registration step is needed.

| Setting | Returned JSON field | CSV column |
|---|---|---|
| DR | `diseases.dr.threshold` | `dr_threshold` |
| Glaucoma | `diseases.glaucoma.threshold` | `glaucoma_threshold` |
| AMD | `diseases.amd.threshold` | `amd_threshold` |
| Pathologic myopia | `diseases.myopia.threshold` | `myopia_threshold` |
| Cataract | `diseases.cataract.threshold` | `cataract_threshold` |
| DME | `diseases.dme.threshold` | `dme_threshold` |
| Image quality | `quality.threshold` | `iqa_threshold` |

For each disease `k`, JSON `diseases.k.probability` and `diseases.k.positive`
correspond to CSV `k_probability` and `k_positive`. The server computes positive
as probability >= threshold. Changing a threshold does not change raw model
probability. JSON `quality.poor_quality_probability` corresponds to CSV
`poor_quality_probability`; `quality.gradable` corresponds to `gradable`.
An image is ungradable when poor_quality_probability >= iqa_threshold; a lower
quality threshold is stricter. Ungradable images still return all six predictions.
The returned `image_id` and `prediction_id` identify the matching CSV row.

```bash
curl --fail-with-body -sS "$API_BASE/api/v1/config"
curl --fail-with-body -sS "$API_BASE/api/v1/reports/results.csv" -o results.csv
```

The CSV is `<FUNDUS_DATA_DIR>/results.csv`: native default `data/api/results.csv`,
current Mac preview `/private/tmp/fundus-api-preview-data/results.csv`, Docker
`/data/results.csv` in `fundus-ai_fundus-data`. Image bytes stay in UUID folders.
Each successful prediction has a row; count distinct image IDs for uploads.
The no-save endpoint accepts the same seven fields at `/api/v1/predict/no-save`
but retains no image/result/CSV row. In test mode CSV export is also unauthenticated.

### Opt in to API key authentication

Native service: set both variables **before starting/restarting Uvicorn**:

```bash
export FUNDUS_AUTH_ENABLED=true
export FUNDUS_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

Docker: `python3 scripts/init_docker_env.py --enable-auth` writes true and creates
or preserves a valid private key in `.env.docker`. Rebuild/recreate the container.
Use `-H "Authorization: Bearer $TOKEN"` or `-H "X-API-Key: $TOKEN"` on prediction
and CSV requests; set TOKEN to the effective server key. Without the flag, a key
header is unnecessary. Config and health remain public even in protected mode.
To disable an existing protected deployment, set FUNDUS_AUTH_ENABLED=false in
its environment or `.env.docker` and restart/recreate it. Browser refresh alone
does not change server authentication. Do not commit real keys.

Legacy or historical authenticated examples below can still be used in
protected mode. Their Authorization headers are optional in default test mode.
There is no global threshold mutation API; overrides apply to the current request.

## Prepare the deployment package

Docker supplies Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, FastAPI and
Uvicorn. Copy the complete source project, including `.dockerignore`, Dockerfile,
compose.yaml, compose.gpu.yaml, docker/, fundus_api/, infer.py, samples/ and scripts/.
Keep these actual binary checkpoints at their existing paths:

```text
weights/mermed6_ep41.pth
fundus_IQA/eyeqc_class_model4vit_base_lr1e-06-AUC9988-3DB-statedict.pth
```

The weights are mounted read-only, not embedded in the image or build context.
Do not transfer Git LFS pointer files as checkpoints. Credentials, uploaded images,
documents and repository history are excluded from the Docker build context.
Create the default test-mode environment file once:

```bash
python3 scripts/init_docker_env.py
```

It creates `FUNDUS_AUTH_ENABLED=false`, an empty key, loopback binding, port 5050
and two CPU threads. Existing files are preserved unless --enable-auth is used.
For an existing env file, explicitly set FUNDUS_AUTH_ENABLED=false for testing.
Shell environment variables override values in .env.docker during Compose startup.
The application does not automatically read env files during a native launch.

## Start or update CPU mode

```bash
docker compose --env-file .env.docker up -d --build --wait
docker compose --env-file .env.docker ps
docker compose --env-file .env.docker logs --tail 100 api
```

CPU mode does not need a GPU or CUDA installation and supports native Linux amd64
and arm64. Open http://127.0.0.1:5050. The container listens on 8000, the default
host port is 5050, and the separate Mac preview uses 8056. Keep the same Compose
project name, env file and volume during updates. Include the new settings.py
source when copying updates. The restart policy is unless-stopped; Docker itself
must be running. An unhealthy running process is not automatically restarted by
the health check. One worker loads both models; inference is serialized by a lock.

## Start or update NVIDIA GPU mode

On Linux x86_64, provide a compatible NVIDIA driver and Container Toolkit; verify
nvidia-smi on the host. On Windows 11 use Docker Desktop with WSL 2, Linux
containers and a compatible NVIDIA Windows driver; see the English Windows guide.

```bash
docker compose --env-file .env.docker \
  -f compose.yaml -f compose.gpu.yaml up -d --build --wait
```

The GPU override requests one NVIDIA GPU and uses CUDA 12.1 PyTorch wheels on
linux/amd64. It selects FUNDUS_DEVICE=cuda and does not silently fall back to CPU.
Actual GPU architecture support, memory and inference must be validated on the
target PC/server. Run one mode at a time against this database/volume.

## Verify without the web application

Run the complete seven-threshold curl example above from the project root.
Alternatively use the bundled scripts, without TOKEN in default test mode:

```bash
API_BASE=http://127.0.0.1:5050 bash scripts/predict_with_thresholds.sh samples/FOJ-1000_L.jpg
API_BASE=http://127.0.0.1:5050 bash scripts/predict_no_save.sh samples/FOJ-1000_L.jpg
# CPU container smoke test; host needs only Docker.
docker compose --env-file .env.docker exec -T api sh -c \
  'API_BASE=http://127.0.0.1:8000 TOKEN="$FUNDUS_API_KEY" bash scripts/smoke_test_api.sh'
```

For the GPU smoke test, add `-f compose.yaml -f compose.gpu.yaml` after the env
file. For protected mode, supply TOKEN to host scripts. Health checks allow two
minutes for startup and do not substitute for real disease inference. Confirm
all six disease entries and the actual seven thresholds in JSON/CSV. The UI is
English by default with Chinese switching; Pathologic myopia uses JSON key myopia.

## Data and lifecycle

Uploads and SQLite results are retained in the `fundus-ai_fundus-data` volume at
/data. `results.csv` is generated from SQLite, refreshed after persistent uploads
and predictions, and rebuilt at startup or download. A pending upload without a
successful prediction has `status=uploaded_without_prediction`. CSV rows have
relative source/normalized image paths, timestamps, IDs, quality fields and six
probability/threshold/positive triples. CSV is UTF-8 BOM for Excel. No-save requests
remain excluded. Back up the entire data volume consistently with the service
stopped; there is no automated retention or deletion policy.

```bash
docker compose --env-file .env.docker stop
docker compose --env-file .env.docker start
# Remove containers while retaining data:
docker compose --env-file .env.docker down
```

Include the GPU override for GPU lifecycle commands. **Do not add --volumes** if
data must remain. Log output rotates at 10 MB with three files. Use a durable
FUNDUS_DATA_DIR for native operation; /private/tmp preview storage is temporary.

## Transfer a prebuilt image

Build the CPU image for the target architecture, especially when moving from
Apple Silicon to an Intel/AMD Windows/Linux PC:

```bash
docker buildx build --platform linux/amd64 --load -t fundus-ai:cpu .
docker save -o fundus-ai-cpu-amd64.tar fundus-ai:cpu
# On the target host:
docker load -i fundus-ai-cpu-amd64.tar
docker compose --env-file .env.docker up -d --no-build --wait
```

Transfer checkpoint directories separately. For GPU build the GPU image with
Compose, save/load its fundus-ai:gpu tag and use the GPU override. Images do not
include patient uploads or the data volume.

## Optional direct docker run

Default test mode needs no key. From a Unix shell in the deployment root:

```bash
docker run -d --name fundus-ai --restart unless-stopped \
  -p 127.0.0.1:5050:8000 \
  -e FUNDUS_AUTH_ENABLED=false -e FUNDUS_DEVICE=cpu \
  -v "$PWD/weights:/app/weights:ro" \
  -v "$PWD/fundus_IQA:/app/fundus_IQA:ro" \
  -v fundus-ai-data:/data fundus-ai:cpu
```

For protected mode add -e FUNDUS_AUTH_ENABLED=true and pass the configured key.
For GPU use fundus-ai:gpu, FUNDUS_DEVICE=cuda and --gpus all. Docker run uses a
different volume name than Compose here; explicitly reuse the desired volume
when migrating rather than assuming it is the same history.

## Third-party access and troubleshooting

Default loopback binding is suitable for local testing. Before third-party
access, explicitly enable authentication, configure HTTPS and limit network
access to intended callers. For direct LAN access set FUNDUS_BIND_ADDRESS=0.0.0.0,
recreate the container and configure the host firewall. owner/patient_id are
metadata and do not provide tenant isolation.

- 401: protected mode is active; use the configured effective credential.
- Missing checkpoint: verify binary files, mounts and file permissions.
- CUDA unavailable: verify the GPU image, driver and runtime before changing code.
- Port conflict: change FUNDUS_PORT and use that port in API_BASE.
- No model output: inspect container logs and run the real inference smoke test.

The self-contained customer CPU release was built as Linux amd64 and verified
on Mac Docker Desktop through emulation: docker load, embedded models, real
inference, seven thresholds, CSV, no-save behavior, previews and persistence
after restart. A physical Windows 11 PC and NVIDIA GPU were not available; run
the supplied acceptance commands on the customer PC. See VALIDATION.txt in the
customer delivery package for the exact scope.


## Windows customer image package

Customer deployment is independent of Git, source code and configuration files.
The self-contained CPU image embeds both model checkpoints and runs on Linux
amd64 for Intel/AMD Windows 11 PCs. The customer ZIP contains only:

```text
fundus-ai-win11-cpu-amd64.tar
Fundus_AI_Windows_11_Deployment_Guide.docx
samples/FOJ-1000_L.jpg
```

Only the TAR is needed to run the application. The Word file provides the steps;
the sample is optional for API testing and may be replaced by a customer's own
image. No host Python, CUDA, model download or source build is needed. The image
does not include existing uploaded images, results or credentials.

After installing and starting Docker Desktop in WSL 2 / Linux container mode,
extract the ZIP to C:\FundusAI and run in PowerShell, one command per line:

```powershell
Set-Location C:\FundusAI
docker load --input .\fundus-ai-win11-cpu-amd64.tar
docker run -d --name fundus-ai --platform linux/amd64 --pull never --restart unless-stopped --init -p 127.0.0.1:8056:8000 -e FUNDUS_AUTH_ENABLED=false -e FUNDUS_DEVICE=cpu -v fundus-ai-customer-data:/data fundus-ai:win11-cpu-20261129
Start-Process "http://localhost:8056"
curl.exe --fail-with-body -sS http://localhost:8056/health
curl.exe --fail-with-body -sS --max-time 120 http://localhost:8056/api/v1/predict -F "file=@./samples/FOJ-1000_L.jpg"
curl.exe --fail-with-body -sS http://localhost:8056/api/v1/reports/results.csv -o results.csv
```

The customer port is 8056; the developer Compose example elsewhere in this file
uses 5050. Default customer testing needs no API key. Docker creates the
fundus-ai-customer-data volume; retain it when removing/updating the container.
Use docker stop fundus-ai and docker start fundus-ai for daily operation. Do not
run docker run repeatedly to start the same named container.

Maintainer build, verify and package commands:

```bash
python3 scripts/build_windows_package.py
python3 scripts/verify_windows_package.py
python3 scripts/finalize_windows_package.py
```

The build script constructs the amd64 runtime, stages only the two checkpoint
binaries in an isolated build context, and exports fundus-ai:win11-cpu-20261129.
The verifier exercises direct docker run without external configuration files.
Supplier manifests, checksums and validation records are retained under
release/internal/FundusAI_Windows11_CPU_20261129; they are not customer inputs and
are not shipped in the minimal ZIP. Finalization enforces the three-file allowlist.
The image itself is unchanged by this packaging simplification.
