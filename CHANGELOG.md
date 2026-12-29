# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-29

### Changed

- **BREAKING:** Keyword-only arguments. Optional (mostly boolean) arguments across the
  public API must now be passed by name:
  - Metrics (`Metric`, `PytorchMetric`, `Accuracy`, `Error`, `TopK`, `BalancedAccuracy`,
    `Recall`, `Precision`, `F1`): `train`, `evaluate` and `minimize`.
  - `MetricsHandler.train`: `training`.
  - `PytorchTrainer`: every argument after `optimizer` (`scheduler`, `metrics_handler`,
    `device`, `logger`, `output_dir`, `save_mode`, `use_amp`).
  - `PytorchTrainer.train`: `epoch_size`.
  - `PytorchTrainer.load`: `strict`, `restore_optim_hp`.

  For example, `PytorchTrainer(model, optimizer, scheduler)` becomes
  `PytorchTrainer(model, optimizer, scheduler=scheduler)` and `Accuracy(True, False)`
  becomes `Accuracy(train=True, evaluate=False)`.
- Dropped support for Python 3.10.
- Officially added support for Python 3.15.

### Removed

- Dropped the `setuptools` dependency (previously pinned to `<82` to provide
  `pkg_resources` for TensorBoard, which no longer requires it).

[0.3.0]: https://github.com/raphaelreme/deep-trainer/compare/v0.2.0...v0.3.0
