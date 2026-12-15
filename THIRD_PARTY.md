# Source notices and snapshot scope

- `vendor/tau2/`: local installed Tau2 source snapshot, package metadata version 2.0.0. Copyright statements and its MIT LICENSE are preserved. Upstream: https://github.com/sierra-research/tau2-bench . The local parent Git remote is not reliable evidence of this directory's upstream commit; per-file hashes are recorded instead.
- `snapshots/InterventionBench-stage01-20261203/third_party/InterventionBench/`: locally available upstream source and evaluation bridge files. Preserve source notices and consult the upstream project for licensing and data terms. No new license is asserted for copied files that lack a local license notice.
- Other `snapshots/` directories are research implementation snapshots supplied for this code review. No blanket license change is made by this packaging operation.
- Domain task/policy files are benchmark material, not real customer data. Tau synthetic benchmark databases are included; AppWorld application databases, large sandboxes and complete run histories are excluded. Do not publish runtime access tokens, login sessions, keys or private reasoning text.
- The requested Chinese method document is copied byte-for-byte. Its historical narrative and literature claims are not certified by packaging.
- `SOURCE_MANIFEST.json` records included source hashes; a test literal matching a credential pattern was replaced by `REDACTED_TEST_CREDENTIAL` in the publication copy only. Runtime code is not changed by this replacement.
- The wrapper scripts under `tools/` only resolve local paths and launch the selected snapshot. They do not merge the three runtime implementations or claim end-to-end validation.
