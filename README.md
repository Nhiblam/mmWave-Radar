# Distributed mmWave Radar Network for Real-Time 2D Floor Visualization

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



Features visible in demo:

- Blue triangles: Three radar sensor positions in triangle formation
- Colored crosses: Per-sensor cluster centroids after noise filtering
- Colored rings: Persistent fused object centroids
- Points persist for 8-10 missed frames, then disappear without drawing trails
- Info panel: Live frame count, active sensors, point count, objects detected

The system replays the sample 20-second log session at approximately 9-10 Hz matching the original recording speed.

## Screenshots

| Feature | Screenshot |
|---------|------------|
| [Feature 1] | ![Screenshot](docs/screenshots/feature1.png) |
| [Feature 2] | ![Screenshot](docs/screenshots/feature2.png) |

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Hardware | IWR6843AOP |
| Frontend | Python |
| Point Cloud | Open3D |
| Clustering | scikit-learn DBSCAN |
| Data Processing | NumPy |
| Visualization | PyQt6  |
| Database | SQL |
| Deployment | AWS EC2 |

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
- flask
- AWS ECS
- TI IWR6843AOP radars

### Installation

```bash
# Clone the repository
git clone https://github.com/yusuf1kose/radar-fusion-server.git
cd radar-fusion-server

# Create virtual environment
py -3.11 -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Locally

```bash
# Run the 2D floor viewer with sample data
python -m visualization.viewer

# The viewer window will open showing real-time point cloud and detected objects
# Replays at ~10 Hz matching original recording speed
```

### Running Tests

```bash
# Run test suite (if available)
python -m pytest tests/

# Verify fusion pipeline with sample data
python -m fusion.pipeline
```
---

### API Reference

```bash
<details>
<summary>Click to expand API endpoints</summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/resource` | Get all resources |
| GET | `/api/resource/:id` | Get resource by ID |
| POST | `/api/resource` | Create new resource |
| PUT | `/api/resource/:id` | Update resource |
| DELETE | `/api/resource/:id` | Delete resource |

</details>
```

## Project Structure
```
radar-fusion-server/
├── data/
│   ├── log1/          # Sample session 1 (3 x ~20s JSONL files)
│   └── log2/          # Sample session 2 (redundant capture)
├── ingestion/
│   ├── log_replayer.py   # Syncs and replays 3-sensor JSONL logs by timestamp
│   └── database.py       # SQLite schema and insert helpers (WAL mode)
├── fusion/
│   └── pipeline.py       # DBSCAN filtering, point cloud fusion, 2D projection
├── visualization/
│   ├── viewer.py         # Simple OpenCV floor map viewer helper
│   └── floor_map.py      # Simple floor map (development reference)
├── tests/
├── config.yaml
└── requirements.txt
```

## Troubleshooting

**`ModuleNotFoundError: No module named 'ingestion'`** — Run scripts with `-m` flag from the project root: `python -m visualization.viewer`

**`venv` not activating on Windows** — Use `.\venv\Scripts\Activate.ps1` instead of `venv\Scripts\activate`

**Viewer closes immediately** — Make sure you are in the project root directory when running commands

### Delivarables
---
## Test Suite
 
```
tests/
├── unit/
│   ├── test_log_replayer.py
│   ├── test_fusion_pipeline.py
│   └── test_visualization.py
└── integration/
    └── test_full_pipeline.py
```
 
## Running Tests
 
```bash
# Run all tests
pytest tests/ -v
 
# Run with coverage report
pytest tests/ --cov=ingestion --cov=fusion --cov=visualization --cov-report=html
 
# View coverage
open htmlcov/index.html
```


## Testing

Run tests:
`pytest -v`

Run coverage:
`pytest --cov=src/fusion --cov-report=term-missing`

Current core coverage: 70%


## CI/CD
GitHub Actions runs the test suite automatically on push and pull request.
## CI/CD Pipeline

[![CI/CD](https://github.com/SJSU-CMPE-195/group-project-group-30/actions/workflows/ci.yml/badge.svg)](https://github.com/SJSU-CMPE-195/group-project-group-30/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/SJSU-CMPE-195/group-project-group-30/graph/badge.svg?token=YOUR_TOKEN)](https://codecov.io/gh/SJSU-CMPE-195/group-project-group-30)

The project uses GitHub Actions for continuous integration and testing.

**Automated Workflow**:
- Tests run automatically on every push and pull request
- Code quality checks (linting with flake8)
- Coverage reports generated and uploaded to Codecov
- Build verification for all Python modules

**Local Testing**:
```bash
# Run all tests locally
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=ingestion --cov=fusion --cov=visualization --cov-report=html

# View HTML coverage report
open htmlcov/index.html  # macOS/Linux
start htmlcov/index.html # Windows
```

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
- `Add user authentication endpoint`
- `Fix database connection timeout issue`
- `Update README with setup instructions`

---

## Acknowledgments

- [Resource/Library/Person]
- [Resource/Library/Person]

---

## License

This project is licensed under the <FILL IN> License - see the [LICENSE](LICENSE) file for details.

---

*CMPE 195A/B - Senior Design Project | San Jose State University | Spring 2026*
