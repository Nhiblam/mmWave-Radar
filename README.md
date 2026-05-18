# Distributed mmWave Radar Network for Real-Time 2D Floor Visualization

[![CI](https://github.com/yusuf1kose/radar-fusion-server/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuf1kose/radar-fusion-server/actions/workflows/ci.yml) ![Coverage](https://img.shields.io/badge/coverage-75%25-yellowgreen)

> A privacy-preserving distributed radar sensing system used fused data from radar nodes to generate 2D floor visualizations.

## Team

| Name | GitHub | Email |
|------|--------|-------|
| Yusuf Kose | [@yusuf1kose](https://github.com/yusuf1kose) | yusuf.kose@sjsu.edu |
| Ihsan Mehtabuddin | [@Nhiblam](https://github.com/Nhiblam) | ihsan.mehtabuddin@sjsu.edu |
| Ian Posada Kim | [@ijkkim](https://github.com/ijkkim) | ianmatthew.posadakim@sjsu.edu |
| Filho Tran | [@filhotran](https://github.com/filhotran) | filho.tran@sjsu.edu |

**Advisor:** Dr. Mahima Agumbe Suresh

## Problem Statement
In some cases, cameras and visual sensors mau cause privacy concerns like in classifies areas or healthcare facilities. Systems that require visual data may also struggle to operate in compromised conditions like in the dark or fog. Traditional single sensor systems lack accuracy and coverage.

## Solution
We developed a distributed radar sensing system that fuses point cloud data from three Texas Instruments IWR6843AOP radar sensors positioned in a triangle formation. The system processes the fused data through DBSCAN clustering to detect objects and projects results to a 2D floor visualization. The modular pipeline architecture enables prototyping with JSONL logs and scaling to provide live data via UDP data streams.

### Key Features

- Privacy-Preserving: Radar-only system captures location and size only—no visual imagery, no identifying information
- Multi-Sensor Fusion: Combines three independent radar point clouds with timestamp synchronization
- Noise Filtering: DBSCAN clustering removes multipath reflections and environmental noise
- Real-Time Detection: Processes 5-10 Hz frame rate with <150ms end-to-end latency
- 2D Floor Visualization: Interactive PyQt viewer displays sensor positions, fused point cloud, and persistent detected points that expire after 8-10 missed frames
- Modular Architecture: Data-agnostic pipeline works with JSONL log files or live UDP streams without code changes
- Graceful Degradation: Operates even if one sensor fails

---

## Demo

Sample log session:

https://github.com/user-attachments/assets/9f0ba50c-5947-4c33-9c1d-43a23daa96d9

Real Time testing demo:



https://github.com/user-attachments/assets/a9bbb06b-d211-46a9-90a2-8fe7f9778151



##### Features visible in demo:

- Blue triangles: Three radar sensor positions in triangle formation
- Small hollow circles: Per-sensor cluster centroids after noise filtering
- Larger hollow circles: Persistent fused object centroids
- Points persist for 8-10 missed frames, then disappear without drawing trails
- Info panel: Live frame count, active sensors, point count, objects detected

The system replays the sample 20-second log session at approximately 9-10 Hz matching the original recording speed.

##### Demo Evidence

The demo videos show the visual behavior of the radar viewer and fusion pipeline.
The terminal captures below show the services, outputs, and checks running during the demo.

| Terminal | What it should show | What it proves |
|----------|---------------------|----------------|
| **Terminal 1: Backend server** | FastAPI or WebSocket backend starts successfully, listens on the configured host/port, and stays running without errors. | The backend is available for health checks, frame queries, or streaming. |
| **Terminal 2: AWS IoT to SQLite bridge** | Radar frames are received from AWS IoT Core and written into the local SQLite database. | The AWS ingestion path is working and radar data is being persisted. |
| **Terminal 3: WebSocket streaming server** | WebSocket server starts and streams synchronized frame groups or heartbeat messages. | The real-time streaming layer is working. |
| **Terminal 4: Radar data capture / log replay publisher** | Incoming frames from radar nodes or saved logs are being generated and published. | The system has live or simulated radar input data. |
| **Terminal 5: Desktop viewer** | The PyQt6 desktop viewer launches and updates with fused radar points/clusters. | The frontend visualization can consume and display processed radar data. |
| **Terminal 6: Backend health check** | JSON response showing service status, database path, and latest frame counts. | The backend can read project data and report system health. |
| **Terminal 7: Latest frame query** | JSON response with recent radar frames for each node. | Radar frame data is being stored and retrieved correctly. |
| **Terminal 8: Test suite** | All tests pass. | The main fusion, database, synchronization, and backend logic are verified. |
---

## Tech Stack

| Category | Technology |
|----------|------------|
| Hardware | Texas Instruments IWR6843AOP mmWave radar sensors |
| Desktop Viewer | Python, PyQt6 |
| Point Cloud / Math | NumPy, Open3D |
| Clustering | scikit-learn DBSCAN |
| Data Storage | SQLite with WAL mode |
| Backend | FastAPI, WebSocket streaming |
| Cloud / Streaming | AWS EC2, AWS IoT Core |
| Testing | pytest, coverage, GitHub Actions |

---

## Getting Started

### Prerequisites
- Python 3.11
- pip
- numpy 2.4.2
- PyQt6 6.6+
- pyserial 3.5
- pyyaml >= 6.0
- open3d
- scikit-learn
- FastAPI
- uvicorn
- AWS ECS
- TI IWR6843AOP radars

### Installation

```bash
# Clone the repository
git clone https://github.com/yusuf1kose/radar-fusion-server.git
cd radar-fusion-server

# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Runtime Commands

These are the runtime commands used for the AWS-hosted radar fusion pipeline and local desktop viewer demo.
Private values such as AWS IP addresses, IoT endpoints, certificate names, key names, and topics are replaced with placeholders.

#### AWS Server Login

```bash
ssh -i <AWS_KEY_PATH> ubuntu@<AWS_EC2_PUBLIC_IP>
```

### On AWS Server

#### Terminal 1: AWS IoT to SQLite Bridge

This terminal receives radar frames from AWS IoT Core and writes them into the local SQLite database.

```bash
cd ~/radar-fusion-server-new

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-server.txt

rm -f radar.db radar.db-wal radar.db-shm

python src/aws_db_bridge.py \
  --endpoint <AWS_IOT_ENDPOINT> \
  --topic <AWS_IOT_TOPIC> \
  --ca certs/<AMAZON_ROOT_CA_FILE> \
  --cert certs/<DEVICE_CERT_FILE> \
  --key certs/<DEVICE_PRIVATE_KEY_FILE> \
  --db radar.db
```

#### Terminal 2: WebSocket Streaming Server

This terminal streams synchronized radar frame groups from the SQLite database to the local viewer.

```bash
cd ~/radar-fusion-server-new
source venv/bin/activate
export RADAR_DB_PATH=radar.db
python src/server_ws.py
```

#### Optional Terminal 3: REST API Server

This terminal runs the FastAPI REST backend for health checks and latest-frame queries.

```bash
cd ~/radar-fusion-server-new
source venv/bin/activate

python src/server_api.py --db radar.db --host 0.0.0.0 --port 8000
```

### Local Machine

#### Terminal 1: Desktop Viewer

This terminal runs the local desktop visualization and connects to the AWS WebSocket stream.

```bash
python ./src/main_live.py \
  --ws-url "ws://<AWS_EC2_PUBLIC_IP>:8765/ws/frames" \
  --view-mode fused
```

#### Optional: Single-Sensor Viewer Mode

This can be used to debug one radar sensor at a time.

```bash
python ./src/main_live.py \
  --ws-url "ws://<AWS_EC2_PUBLIC_IP>:8765/ws/frames" \
  --view-mode single \
  --sensor-id 1
```

### Optional Testing

#### Terminal 2: Log Replay Publisher

This terminal replays saved radar log files into AWS IoT Core for testing without live radar hardware.

```bash
python ./src/aws_log_replay_publisher.py \
  --endpoint <AWS_IOT_ENDPOINT> \
  --topic <AWS_IOT_TOPIC> \
  --ca certs/<AMAZON_ROOT_CA_FILE> \
  --cert certs/<DEVICE_CERT_FILE> \
  --key certs/<DEVICE_PRIVATE_KEY_FILE> \
  --log-dir logs/log10 \
  --loop \
  --speed 3
```

### Local Replay Mode

This runs the desktop viewer using local replay/sample data.

```bash
python src/main.py
```

### Local Test Suite

```bash
PYTHONPATH=src pytest tests -v
```

---

## API Reference

REST API is implemented in `src/server_api.py`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Lists available backend endpoints. |
| GET | `/health` | Returns service health, database path, and latest frame counts. |
| GET | `/frames/counts` | Returns latest row/frame counts from the radar database. |
| GET | `/frames/raw/latest?limit_per_node=5` | Returns latest raw frames per radar node. |

WebSocket streaming is implemented in `src/server_ws.py`.

| Protocol | Endpoint | Description |
|----------|----------|-------------|
| WS | `/ws/frames` | Streams synchronized 3-sensor frame groups and heartbeat messages. |

---

## Project Structure

```text
radar-fusion-server/
├── .github/workflows/ci.yml      # GitHub Actions CI/CD pipeline
├── certs/                        # Local certificate folder; private cert files should not be committed
├── docs/                         # Documentation and evaluation materials
├── logs/                         # Recorded 3-sensor JSONL sessions
├── scripts/                      # Helper scripts
├── src/
│   ├── aws_db_bridge.py          # AWS IoT to SQLite bridge
│   ├── aws_log_replay_publisher.py # Publishes saved logs to AWS IoT for testing
│   ├── db_store.py               # SQLite WAL ingestion helpers
│   ├── main.py                   # Replay-mode PyQt floor viewer
│   ├── main_live.py              # Live WebSocket viewer runner
│   ├── parser.py                 # JSONL frame parser
│   ├── server_api.py             # FastAPI REST API
│   ├── server_ws.py              # WebSocket streaming server
│   └── fusion/                   # Transforms, DBSCAN clustering, fusion, and PyQt display logic
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── requirements.txt
├── requirements-server.txt
└── requirements-ci.txt
```

---

## Troubleshooting

**`ModuleNotFoundError` when running scripts** — Run commands from the project root and set `PYTHONPATH=src` for tests, or run the application using `python src/main.py` or `python src/main_live.py`.

**Virtual environment does not activate on Windows** — Use `venv\Scripts\activate` or `venv\Scripts\Activate.ps1` depending on your shell.

**Viewer closes immediately** — Make sure you are in the project root directory and that the expected input source is available.

**WebSocket viewer cannot connect** — Confirm the AWS server is running `src/server_ws.py`, port `8765` is open in the EC2 security group, and the local viewer is using the correct `ws://<AWS_EC2_PUBLIC_IP>:8765/ws/frames` URL.

**No radar frames appear** — Confirm the AWS IoT bridge is running, certificates are valid, the topic name matches, and the SQLite database is being updated.

---

## Testing, CI/CD, and Evaluation

This repository includes a milestone-ready evaluation setup that matches the current project structure and PyQt desktop viewer. The automated tests focus on the headless core pipeline because GitHub Actions cannot safely open the PyQt GUI or connect to physical radar hardware.

### Local Test Commands

```bash
# Install lightweight CI/test dependencies
pip install -r requirements-ci.txt

# Run all tests
PYTHONPATH=src pytest tests -v

# Run tests with coverage
PYTHONPATH=src pytest tests -v --cov=src/fusion --cov=parser --cov=db_store --cov-report=term-missing --cov-report=html:docs/evaluation/coverage-report
```

Current automated coverage on the tested core modules is **75%**. The HTML report is generated in `docs/evaluation/coverage-report/`.

### Test Coverage by Type

```text
tests/
├── unit/
│   ├── test_clustering.py
│   ├── test_db_store.py
│   ├── test_fusion.py
│   ├── test_merge.py
│   ├── test_project_2d.py
│   └── test_transforms_3d.py
├── integration/
│   └── test_pipeline_integration.py
└── e2e/
    └── test_replay_workflow.py
```

### CI/CD Pipeline

The GitHub Actions workflow lives at `.github/workflows/ci.yml` and runs on every push and pull request. It performs:

1. Checkout
2. Python setup
3. dependency installation from `requirements-ci.txt`
4. lightweight Ruff syntax/lint validation
5. unit, integration, and end-to-end tests
6. coverage generation in terminal, XML, and HTML formats
7. coverage artifact upload
8. desktop release ZIP packaging as a staging deployment artifact

### Deployment / Release Artifact

Because this is a hardware-assisted desktop visualization project, deployment is handled as a downloadable desktop release artifact instead of a hosted web endpoint. GitHub Actions packages `src/`, `README.md`, `requirements.txt`, and `docs/` into `radar-fusion-desktop.zip`.

### Evaluation Documents

- Test/evaluation summary: `docs/evaluation/test-results.md`
- Stress-test results: `docs/evaluation/stress-test-results.md`
- Coverage report: `docs/evaluation/coverage-report/index.html`

---

## Contributing

1. Create a feature branch (`git checkout -b feature/amazing-feature`)
2. Commit your changes (`git commit -m 'Add amazing feature'`)
3. Push to the branch (`git push origin feature/amazing-feature`)
4. Open a Pull Request

### Branch Naming

- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring

### Commit Messages

Use clear, descriptive commit messages:

- `Add AWS IoT radar ingestion bridge`
- `Fix WebSocket frame streaming timeout`
- `Update README with runtime commands`

---

## Acknowledgments

- Texas Instruments mmWave radar documentation and IWR6843AOP resources
- San Jose State University CMPE 195A/B Senior Design program
- Dr. Mahima Agumbe Suresh for project advising
- Open-source Python libraries used for visualization, clustering, testing, and backend services

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

*CMPE 195A/B - Senior Design Project | San Jose State University | Spring 2026*
