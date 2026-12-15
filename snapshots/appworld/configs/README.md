# Configurations

Canonical experiment configs are organized by domain and agent model.

- `airline/<model>.json`: Tau Airline 50-base-task conditions.
- `retail/<model>.json`: Tau Retail 114-base-task conditions.
- `closurebench.json`: CPU-only mechanism evaluation.
- `result_sources.json`: the only active mapping from model/domain/method to current outcome, safety and census artifacts.
- `records/`: current source and authorization records; retired stage configurations live in `results/provenance/retired/`.

API keys are read only from the environment variables declared in each config. All third-party paths are project-relative.
