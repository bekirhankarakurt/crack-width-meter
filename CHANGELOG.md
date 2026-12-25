# Changelog

All notable changes to this project are documented here (Keep a Changelog format).

## [0.1.0] - 2026-12-10

### Added
- Synthetic concrete / asphalt crack generator with exact centreline and width ground truth, optional
  printed square marker, and PNG/NPZ/JSON export.
- Scale calibration from the printed marker (contour, quadrilateral and coverage-corrected area).
- Illumination flattening by closing-based background division.
- Multi-scale Frangi vesselness for dark ridges with a scale map.
- Hysteresis segmentation, gap bridging and elongation-based component filtering.
- Zhang-Suen skeletonisation, spur pruning and an endpoint/junction pixel-chain graph.
- Width along the skeleton: distance-transform baseline and sub-pixel profile fit with a blurred box
  model; per-crack maximum, mean and 95th percentile widths and severity classes.
- Evaluation: tolerance-based pixel precision/recall/F1, width MAE and RMSE by width bin, length error,
  scale error, black-hat baseline and a seeded benchmark.
- Command line tool `crackmeter` with `measure`, `synth`, `bench` and `demo` sub-commands.
- Unit and integration tests, GitHub Actions workflow (ruff, mypy, pytest).
