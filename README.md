# CHANDRA

**Auditable lunar image correspondence and registration**

CHANDRA is a research prototype developed for Smart India Hackathon problem statement 26166 (ISRO): correspondence between lunar optical images under changes in illumination, scale and viewpoint. The current evidence is based on small LRO NAC datasets, not the official Chandrayaan-2 benchmark.

The project integrates upstream [RoMa v2](https://github.com/Parskatt/RoMaV2) for dense correspondence. Its own engineering contribution is the lunar data and coordinate pipeline, reference retrieval, robust registration verification, evaluation protocol and interpretable evidence outputs. The learned matcher is not trained from scratch.

[Demo video](https://youtu.be/UrAcNeREPVo) · [Static interface preview](https://frontend-eight-puce-20.vercel.app/) · [Technical architecture](docs/ARCHITECTURE.md)

The hosted preview does not run the model or API. Live inference requires the separately prepared local data/model bundle.

![Verified correspondence example](results/validation_official_v2/diagnostics/accepted_positive_NAC_PHO_E074N3010_M1127569280L__NAC_PHO_E074N3010_M1127569280R.png)

## Architecture

```mermaid
flowchart LR
    A[Lunar imagery and metadata] --> B[Reference retrieval and crop]
    B --> C[Official RoMa v2]
    C --> D[Consistency and confidence filters]
    D --> E[RANSAC and spatial coverage]
    E --> F{Geometry gate}
    F --> G[Verified / uncertain / rejected]
    G --> H[Metrics, overlays and provenance]
```

Lunar coordinates use east-positive longitude and planetocentric latitude. The verifier tries similarity, affine and homography models in increasing complexity, checks inlier support, reprojection error, scale, rotation, shear, anisotropy and spatial coverage, then records the verdict and reasons. Low residual error alone is not enough to accept a registration.

A local FastAPI service exposes region metadata and the optional demo runtime. The frontend consists of static HTML inspection pages, not a React/Vite application.

## Evaluation evidence

The following are **separate protocols**; their rates must not be pooled or compared as if evaluated on the same pairs.

| Protocol | Positive VRR | Negative FAR | Evidence |
|---|---:|---:|---|
| LROC validation (20 observations) | 1/2 (50%) | 0/4 (0%) | [Baseline](results/validation_official_v2/baseline.md) |
| RP-001 precise held-out regional baseline | 2/4 (50%) | 0/3 (0%) | [Regional baseline](results/RP-001_official_romav2_baseline.md), [state](PROJECT_STATE.md) |

Zero observed false accepts on three or four negative cases does not establish a low population FAR. Shadow and terrain-semantic hard negatives are missing. Neither protocol establishes general lunar performance or sub-pixel Chandrayaan-2 registration.

The experimental LunarRoMa refiner did **not** pass the no-regression gate: on the separate curated smoke protocol, PCK@1 fell from 0.106502 to 0.104818 despite improved median EPE (4.000859 to 3.899777 px). The [comparison report](results/smoke_finetune_lroc_curated_v2_comparison.md) records all metrics. The regional D1 experiment also failed its promotion gate ([report](results/RP-001_DEMO_REPORT.md)). Official RoMa v2 remains the operational matcher.

[Rejected positive example](results/validation_official_v2/diagnostics/rejected_positive_NAC_PHO_E010N0230_M119699983L__NAC_PHO_E010N0230_M119699983R.png) · [Registration verification report](docs/REGISTRATION_VERIFICATION.md)

## Source verification

Use Python 3.12 with SQLite enabled (Python 3.10+ is the declared minimum). From the repository root on macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make lint
make test
```

The source tests check data contracts, geometry, model-coordinate conventions, losses and API metadata. They do not run live model inference or require its checkpoint. The optional real LROC raster test skips if the ignored raw fixture is absent.

For formatting checks use `python -m ruff format --check .` (or `make format` to apply formatting). Focused commands: `make test-geo`, `make test-matching`, `make test-training`, `make test-api`.

## Local runtime

For the metadata-only API, with dependencies installed:

```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

The prepared macOS arm64 demo bundle provides the offline model, reference data and setup/start scripts:

```bash
./scripts/setup_mac_m4.sh
./scripts/start_demo_mac.sh
```

This requires the independently prepared full bundle, not just the Git checkout. Some precomputed demo images are tracked for inspection; weights and the full runtime bundle are not. Physical Mac M4 validation is still pending in the recorded reports.

Official model checkpoint: [RoMa v2.0.1](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1). Place the official checkpoint at `checkpoints/romav2_official.pt` and verify SHA-256:

```text
1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7
```

See the [runbook](docs/RUNBOOK.md) and [Mac readiness report](results/MAC_M4_DEMO_READINESS.md) for runtime requirements and outstanding validation.

## Repository map

| Path | Purpose |
|---|---|
| `chandrappan/` | Data pipeline, lunar geometry, matching adapter, verification, evaluation and training |
| `api/`, `frontend/` | Local API and static inspection interface |
| `configs/` | Region, demo and acceptance configuration |
| `data/`, `benchmarks/` | Manifests, splits and project-defined T0 |
| `scripts/` | Acquisition, evaluation, packaging and experiments |
| `tests/` | Regression and scientific-contract checks |
| `docs/`, `results/` | Technical documentation and recorded evidence |

## Research roadmap

- Compare SIFT and ORB baselines against the frozen RoMa v2 on identical pairs and gates.
- Diagnose rejected regional positives without relaxing scientific thresholds.
- Expand geographically independent positives and hard negatives; report uncertainty.
- Integrate validated Chandrayaan-2 OHRC, TMC and IIRS data when available.
- Revisit adaptation only after the stricter training and evaluation gates pass.

Data sources: [LROC](https://lroc.im-ldi.com/images/downloads/) and [Chandrayaan-2 portal](https://chmapbrowse.issdc.gov.in/). Model provenance: [RoMa v2 paper](https://arxiv.org/abs/2511.15706) and [integration notes](docs/ROMAV2_INTERNALS.md).

## Hackathon contributors

CHANDRA was developed as a collaborative Smart India Hackathon project. Contributors to the original hackathon work include:

- [Safar Hashim (@safarhashim007)](https://github.com/safarhashim007)
- [Harinarayanan R (@hxr4)](https://github.com/hxr4)
