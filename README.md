# NeuroGraph OS

NeuroGraph OS is an open-source brain connectome intelligence platform for multimodal neuroimaging analysis, graph-based biomarker discovery, perturbation simulation, and interactive visualization.

It combines a Python backend for data ingestion, graph construction, graph neural network inference, and explainability with a React frontend for clinical-style exploration of dynamic functional connectivity, lesion effects, drug perturbation hypotheses, and live EEG connectivity streams.

---

## Table of Contents

- [Why NeuroGraph OS](#why-neurograph-os)
- [Core Capabilities](#core-capabilities)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Backend Overview](#backend-overview)
- [Frontend Overview](#frontend-overview)
- [Modeling Stack](#modeling-stack)
- [Data Flow](#data-flow)
- [API Reference](#api-reference)
- [Demo Mode and Fallback Behavior](#demo-mode-and-fallback-behavior)
- [Datasets](#datasets)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Docker Deployment](#docker-deployment)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why NeuroGraph OS

The brain is not just a collection of isolated regions. It is a graph:

- roughly 86 billion neurons
- organized into functional systems and regions of interest
- connected by structural white matter pathways
- dynamically coordinated through changing functional connectivity patterns

Modern neuroimaging gives us time series from these systems, but extracting clinically and scientifically useful signal from that data is still fragmented across scripts, notebooks, and specialized tools.

NeuroGraph OS was built to provide one coherent stack for:

- ingesting fMRI and EEG data
- transforming those signals into graphs
- modeling spatiotemporal connectome structure with graph deep learning
- simulating perturbations such as lesions or drug effects
- visualizing the connectome interactively in a browser

The project is designed as an applied computational neuroscience platform with an interface that feels closer to a product than a research notebook.

---

## Core Capabilities

### Multimodal data ingestion

- Load 4D fMRI NIfTI volumes via `nibabel`
- Extract ROI-level BOLD time series using atlas-based parcellation
- Load EEG recordings from EDF files with `mne`
- Convert functional or coherence relationships into graph edges

### Connectome graph construction

- Static functional connectivity from Pearson correlation
- Dynamic functional connectivity from sliding windows
- Edge thresholding based on top absolute-weight percentile
- Export to `torch_geometric.data.Data` objects

### Graph deep learning

- Manual dilated temporal convolutions for ROI time series
- Spatial GCN layers over thresholded connectomes
- Graph transformer with Laplacian positional encoding
- Hierarchical graph pooling for multi-scale summaries
- Multi-task heads for disorder classification and cognitive state decoding

### Perturbation and simulation

- Gradient-free lesion simulation by ablating a selected ROI
- Drug-target simulation by perturbing masked ROI features
- Explainability through GNNExplainer integration

### Interactive frontend

- 3D connectome viewer with instanced ROI rendering
- Dynamic FC heatmap with time scrubbing
- Disorder and cognitive state charts
- Lesion and drug simulation panels
- Live EEG monitoring mode
- Clinical PDF export

---

## System Architecture

```text
                                     +----------------------+
                                     |  NIfTI / EDF Upload  |
                                     +----------+-----------+
                                                |
                                                v
                    +---------------------------------------------------+
                    | Data Ingestion + Preprocessing                    |
                    | nibabel / nilearn / mne / signal cleaning         |
                    +--------------------------+------------------------+
                                               |
                                               v
                    +---------------------------------------------------+
                    | Graph Builder                                      |
                    | static FC / dynamic FC / coherence / thresholding |
                    +--------------------------+------------------------+
                                               |
                                               v
                    +---------------------------------------------------+
                    | NeuroGraphOS Model                                 |
                    | ST-GCN -> Brain Graph Transformer -> Pooling      |
                    | -> Disorder / Cognitive / Reconstruction Heads    |
                    +-------------------+-------------------------------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
                    v                                       v
         +---------------------------+         +---------------------------+
         | Explainability + Sim      |         | FastAPI + Celery + Redis |
         | GNNExplainer / lesion     |         | auth / upload / predict  |
         | drug perturbation         |         | websocket stream         |
         +-------------+-------------+         +-------------+-------------+
                       \                             /
                        \                           /
                         v                         v
                     +-------------------------------------+
                     | React Frontend                      |
                     | 3D viewer / dashboard / EEG live    |
                     | D3 heatmap / charts / PDF export    |
                     +-------------------------------------+
```

---

## Repository Structure

```text
NeuroGraph OS — Brain Connectome Intelligence Platform/
├── backend/
│   ├── api/
│   ├── data/
│   ├── explain/
│   ├── models/
│   ├── tests/
│   ├── train/
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── pages/
│   │   ├── utils/
│   │   └── test/
│   ├── package.json
│   └── vite.config.ts
├── docker/
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   ├── docker-compose.yml
│   └── nginx.conf
└── README.md
```

---

## Backend Overview

### `backend/data`

#### `nifti_loader.py`

Handles fMRI ingestion and preprocessing:

- loads 4D `.nii` and `.nii.gz` files
- supports atlas-based ROI aggregation
- performs temporal cleaning
- computes static FC
- computes dynamic FC through sliding windows

Expected subject representation:

- ROI time series: `(n_timepoints, n_rois)`
- static FC matrix: `(n_rois, n_rois)`
- dynamic FC tensor: `(n_windows, n_rois, n_rois)`

#### `eeg_loader.py`

Handles EEG EDF loading and coherence estimation:

- loads EDF files through `mne`
- filters the signal in a configurable band
- computes channel-to-channel coherence
- builds dynamic coherence windows for streaming-like behavior

#### `graph_builder.py`

Converts connectivity matrices into graph objects:

- supports static and dynamic graph modes
- applies top-k edge thresholding by absolute weight
- exports PyTorch Geometric graphs with:
  - `x`: node features
  - `edge_index`: COO connectivity
  - `edge_attr`: edge weights
  - `fc`: original dense matrix

#### `augmentation.py`

Includes lightweight graph augmentation strategies:

- graph dropout
- edge masking
- feature jitter

---

## Frontend Overview

### `ConnectomeViewer`

Interactive 3D connectome viewer using React Three Fiber and Three.js:

- renders ROIs as instanced spheres for performance
- renders edges as fat line segments
- supports network, salience, and attention-based color modes
- supports threshold filtering
- lets the user click ROIs for focused analysis

### `FCHeatmap`

D3 heatmap for dynamic connectivity matrices:

- animated connectivity matrix rendering
- frame scrubbing via range slider
- suitable for dynamic FC or rolling EEG coherence

### `DisorderChart`

Built with Recharts:

- disorder probability bars
- cognitive state radar chart

### `Dashboard`

Main interface for:

- file upload
- demo mode
- connectome inspection
- lesion simulation
- drug simulation
- PDF export

### `EEGLive`

Live streaming EEG view for:

- WebSocket graph updates
- rolling connectivity heatmap
- anomaly status monitoring

---

## Modeling Stack

### 1. SpatioTemporalGCN

Implemented in [backend/models/stgcn.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\models\stgcn.py)

Design:

- manual 1D dilated temporal convolutions
- spatial GCN layers over the connectome graph
- gated fusion between temporal and spatial streams

Purpose:

- capture within-node temporal patterns
- capture between-node graph structure
- produce enriched node embeddings

### 2. Brain Graph Transformer

Implemented in [backend/models/brain_gt.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\models\brain_gt.py)

Design:

- Laplacian positional encoding per graph
- TransformerConv stack over nodes
- cross-layer attention pooling across transformer stages

Purpose:

- encode longer-range graph interactions
- inject graph geometry through spectral structure

### 3. Hierarchical Pooling

Implemented in [backend/models/pooling.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\models\pooling.py)

Design:

- dense MinCut pooling
- coarse summaries across levels
- concatenated graph embedding

Purpose:

- bridge ROI-level representation to graph-level diagnosis and decoding

### 4. Task Heads

Implemented in [backend/models/heads.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\models\heads.py)

Includes:

- disorder classifier
- cognitive state decoder
- reconstruction head
- lesion simulator
- drug target predictor

### 5. Unified Model

Implemented in [backend/models/full_model.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\models\full_model.py)

This is the main application model:

- accepts graph inputs
- switches encoder path by modality
- produces graph embeddings
- returns:
  - disorder logits and probabilities
  - cognitive logits and probabilities
  - reconstruction output

---

## Data Flow

### fMRI path

1. User uploads a NIfTI file
2. NIfTI loader extracts ROI BOLD signals
3. Signal is cleaned and normalized
4. Static and dynamic connectivity are computed
5. Graph builder thresholds and exports a graph
6. NeuroGraphOS runs inference
7. Frontend renders outputs and enables simulations

### EEG path

1. User uploads an EDF file
2. EEG loader reads channels and filters signals
3. Coherence is computed into a connectivity matrix
4. Dynamic coherence windows are generated
5. Graph builder exports the graph
6. Model and simulation endpoints become available
7. Frontend visualizes the result or falls back to demo mode if needed

---

## API Reference

The backend app lives in [backend/api/main.py](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\backend\api\main.py).

### `GET /health`

Simple health check.

Response:

```json
{"status":"ok"}
```

### `POST /auth/token`

Creates a bearer token for demo use.

Example:

```bash
curl -X POST "http://localhost:8000/auth/token?username=clinician"
```

### `POST /upload`

Accepts supported neuroimaging files:

- `.nii`
- `.nii.gz`
- `.edf`

Returns:

- an immediate graph
- or a background job id for polling

### `GET /jobs/{job_id}`

Polls a long-running preprocessing job.

### `POST /predict`

Runs inference on a serialized graph payload.

Request example:

```json
{
  "subject_id": "sub-001",
  "modality": "fmri",
  "node_features": [[0.1, 0.2], [0.3, 0.4]],
  "edge_index": [[0, 1], [1, 0]],
  "edge_attr": [0.9, 0.9],
  "fc_matrix": [[1.0, 0.9], [0.9, 1.0]]
}
```

### `POST /simulate/lesion`

Runs a gradient-free node ablation experiment.

Input:

- serialized graph
- ROI index

Output:

- delta functional connectivity
- ranked disrupted regions
- disorder score shift
- cognitive state shift

### `POST /simulate/drug`

Runs a masked perturbation simulation.

Input:

- serialized graph
- ROI mask
- mechanistic text description

Output:

- cognitive state shift
- disorder score change
- perturbed ROI list

### `GET /explain/{subject_id}`

Returns cached explanation masks for a processed subject.

### `WebSocket /stream`

Streams EEG connectivity updates at approximately 10 Hz.

---

## Demo Mode and Fallback Behavior

The frontend now includes explicit demo behavior so the UI is usable even when:

- the backend is unavailable
- upload preprocessing hangs
- long-running jobs do not finish
- simulation endpoints fail

Current fallback behavior:

- `Load fMRI Demo` immediately loads a synthetic 200-node connectome
- `Load EEG Demo` immediately loads a synthetic EEG graph
- stalled upload and prediction calls fall back after a timeout
- lesion and drug simulation also fall back to demo responses if the backend fails

This makes the project easier to demo, record, or present before production-grade backend stability is complete.

---

## Datasets

The platform is intended for use with datasets such as:

- Human Connectome Project
- ABIDE I and II
- ADNI
- OpenNeuro datasets such as `ds000030`
- BrainMap cognitive metadata

### Practical note

For local testing, EDF files are the easiest way to quickly get a supported real file into the app.

Examples of public sources:

- PhysioNet EDF resources
- OpenNeuro NIfTI datasets

---

## Installation

### Prerequisites

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- optional: Docker Desktop
- optional: NVIDIA Container Toolkit for GPU-backed containers

### Backend dependencies

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
```

In `cmd`:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r backend\requirements.txt
```

### Frontend dependencies

```cmd
cd frontend
npm install
```

---

## Running the Project

### 1. Start the backend

From the repository root in `cmd`:

```cmd
.venv\Scripts\activate.bat
set PYTHONPATH=%cd%
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
```

From PowerShell:

```powershell
.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend health endpoint:

- [http://localhost:8000/health](http://localhost:8000/health)

### 2. Start the frontend

In a second terminal:

```cmd
cd frontend
set VITE_API_BASE=http://localhost:8000
set VITE_WS_BASE=ws://localhost:8000/stream
npm run dev
```

Frontend URL:

- [http://localhost:5173](http://localhost:5173)

### 3. Use the app

You have two easy options:

#### Option A: Demo mode

Click:

- `Load fMRI Demo`
- or `Load EEG Demo`

This is the fastest way to verify:

- 3D viewer
- charts
- heatmap
- lesion simulation
- drug simulation
- PDF export

#### Option B: Real file upload

Upload:

- `.edf`
- `.nii`
- `.nii.gz`

If the backend hangs or takes too long, the frontend will automatically fall back to demo mode and tell you that it did.

---

## Docker Deployment

The Docker files live in [docker](C:\Users\Admin\Downloads\NeuroGraph OS — Brain Connectome Intelligence Platform\docker).

### Start with Docker Compose

```bash
cd docker
docker compose up --build
```

This starts:

- Redis
- backend API
- Celery worker
- frontend served through Nginx

### Endpoints

- frontend: [http://localhost:5173](http://localhost:5173)
- backend: [http://localhost:8000](http://localhost:8000)

---

## Testing

### Backend tests

```bash
pytest --cov=backend --cov-report=term-missing
```

Current backend tests cover:

- graph builder shape contracts
- model forward path basics
- API smoke tests

### Frontend tests

```bash
cd frontend
npm test
```

Current frontend tests cover:

- chart component rendering
- heatmap component rendering

---

## Troubleshooting

### `vite is not recognized`

Cause:

- frontend dependencies were not installed

Fix:

```cmd
cd frontend
npm install
npm run dev
```

### `datetime.UTC` import error

Cause:

- Python 3.10 does not support `datetime.UTC`

Status:

- already fixed in the current codebase by using `timezone.utc`

### `ReadTimeoutError` while installing requirements

Cause:

- pip timed out while talking to PyPI

Fix:

```cmd
pip install --default-timeout=120 -r backend\requirements.txt
```

### Backend hangs on file upload

Cause:

- long-running preprocessing
- missing heavy dependencies
- unsupported file internals

Fix:

- use demo buttons for immediate UI verification
- inspect backend terminal logs
- prefer a small EDF file for first real-data test

### Lesion or drug buttons appear inactive

Cause:

- no ROI was selected

Status:

- dashboard now auto-selects the first ROI when data loads

---

## Roadmap

Planned improvements include:

- real atlas metadata and network labeling
- support for additional neuroimaging file formats
- stronger background job state tracking
- persistent model weights and checkpoint loading
- better simulation result presentation
- richer explanation overlays in the 3D viewer
- stronger clinical report formatting
- expanded test coverage
- production-grade dataset ingestion workflows

---

## Contributing

Contributions are welcome in areas such as:

- computational neuroscience methods
- connectome modeling
- graph neural networks
- neuroimaging preprocessing
- visualization and UX
- deployment and DevOps

Suggested contribution workflow:

1. Fork the repository
2. Create a feature branch
3. Make focused changes
4. Add or update tests where relevant
5. Open a pull request with a concise summary

---

## License

This repository is currently presented as open source platform code. If you plan to publish it publicly, add an explicit license file such as:

- MIT
- Apache-2.0
- BSD-3-Clause

Until a `LICENSE` file is added, default copyright rules apply.

---

## Acknowledgment

NeuroGraph OS is built at the intersection of:

- computational neuroscience
- graph machine learning
- neuroimaging engineering
- clinical decision-support UX

If you use or build on this project, consider citing the underlying public datasets and the scientific software ecosystems that make this work possible:

- PyTorch
- PyTorch Geometric
- FastAPI
- Nilearn
- MNE
- React
- Three.js
- D3
