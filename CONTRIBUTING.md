# Contributing to Open Sundance

Thanks for helping. A few things to know first.

## Contributor licence agreement

Open Sundance is available under the Apache License 2.0 and also as part of a
commercially licensed Enterprise edition. To include contributions in both,
we ask every contributor to sign a contributor licence agreement (CLA) before
a pull request can be merged. A bot on the pull request will ask you to sign
the first time.

## What makes a good change

* **Correctness first.** Sundance's promise is that streamed training equals
  ordinary training. Any change to the engine must keep `pytest` passing; new
  features need a test that compares against a straightforward in-memory
  reference (see `tests/test_engine.py` and `tests/test_pt.py`).
* **Both backends.** If you change shared behaviour (the store, the optimizer
  rule, the data loaders), check the MLX and PyTorch backends still agree
  (`tests/test_pt.py` has cross-backend tests that run when both are installed).
* **Same file format.** The on-disk format is shared by both backends and by
  existing users' models. Changes to it need a format-version bump and a
  migration.
* **Plain, honest docs.** Say what a feature costs (memory, disk traffic, wear),
  not just what it does.

## Running the tests

```bash
pip install -e ".[dev,torch]"
pytest                          # MLX tests are skipped where MLX is not installed
SUNDANCE_HIDE_MLX=1 pytest      # run as a machine without MLX would
```

## Reporting bugs

Open an issue with: your OS and hardware, backend (`sundance verify` output is
ideal), the command you ran, and what happened. For security issues, see
[SECURITY.md](SECURITY.md).
