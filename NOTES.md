# Reproduction notes

Paper: S. Liu, Y. Zhou, J. Song, T. Zheng, K. Chen, T. Zhu, Z. Feng, M. Song,
"Contrastive Identity-Aware Learning for Multi-Agent Value Decomposition", AAAI 2023,
DOI [10.1609/aaai.v37i10.26370](https://doi.org/10.1609/aaai.v37i10.26370).
Original code: <https://github.com/liushunyu/CIA>

Target result: Fig. 4(b), learning curves of QMIX and QMIX (CIA) on the didactic **Turn** game.
The paper gives this result only as a plot (5 seeds, 2.05M steps), not as a table, so the
paper values in `results/paper_values.csv` were read from the plot by eye (about +/-3 return units).

All attempts below were run on Google Colab (see `SETUP.md`). Every attempt has a log in `logs/`.
Failed attempts are kept on purpose.

## Attempt 1: install exactly as the README says
Command: `pip install -r requirements.txt`
Log: `logs/attempt1_pip_install_requirements.log`
Outcome: **failed**. The file pins 2022 versions (`torch==1.8.1`, `numpy==1.23.2`, `grpcio==1.48.0`,
`PyYAML==5.4.1`, ...). Colab now runs Python 3.13, and pip stops with
`Failed to build 'grpcio' when getting requirements to build wheel`. Old wheels for these
versions do not exist for Python 3.13.

## Attempt 2: install only the packages the code imports, at current versions
Command: `pip install sacred pyyaml gym pysc2 absl-py pygame tensorboard_logger`
(torch and numpy are already installed on Colab.)
Logs: `logs/attempt2_pip_install_minimal.log`, `logs/attempt2_run.log`
Outcome: install **succeeded**, but running the README command **failed**:
`src/envs/__init__.py` imports the StarCraft II environment even for the Turn game, and the
`s2clientprotocol` stubs were generated for an old protobuf, so the import stops with
`TypeError: Descriptors cannot be created directly`.

## Attempt 3: pure-Python protobuf
Fix: `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` (the workaround suggested in the
protobuf error message). No code change.
Log: `logs/attempt3_run_protobuf_python.log`
Outcome: the protobuf error is gone, the run then **failed** with
`TypeError: load() missing 1 required positional argument: 'Loader'` in `src/main.py`.
PyYAML 6 requires an explicit loader.

## Attempt 4: PyYAML loader
Fix (code change, 2 lines in `src/main.py`):
`yaml.load(f)` -> `yaml.load(f, Loader=yaml.FullLoader)`
Log: `logs/attempt4_run_yaml_loader.log`
Outcome: **failed** with `AttributeError: module 'collections' has no attribute 'Mapping'`
(removed in Python 3.10).

## Attempt 5: collections.abc
Fix (code change in `src/main.py`): `collections.Mapping` -> `collections.abc.Mapping`
and `import collections.abc` at the top of the file.
Log: `logs/attempt5_run_collections_abc_gpu_smoke.log` (20k-step smoke test)
Outcome: **runs**. QMIX trains on the Turn game. Only deprecation warnings remain.

## Speed and what was reduced
* On the T4 GPU runtime the 20k-step smoke test took 106 s, slower than on CPU (86 s), because
  the networks are tiny and the environment is pure Python. All final runs therefore use
  `use_cuda=False`, one thread per process (`OMP_NUM_THREADS=1`), six processes in parallel.
* With six parallel runs on Colab's 2 vCPUs, each run trains at about 48 environment steps per second.
  The paper's 2.05M steps per run would take about 12 hours for all six runs.
* **Reduction:** `t_max` was cut from 2,050,000 to **500,000** steps (about 24% of the paper's training).
  Everything else (network sizes, learning rate, epsilon schedule, CIA loss weight alpha = 0.02,
  32 test episodes every 10k steps) is the authors' configuration.
* **Seeds:** 3 seeds (1, 2, 3) per method instead of the paper's 5.
* The comparison is therefore made at 0.25M and 0.5M steps against the paper's curve at the same
  steps. The paper's final values at 2.0M (QMIX about 38, QMIX (CIA) about 74) were not re-run.

## Other observations
* The README says `See requirments.txt` (typo; the file is `requirements.txt`).
* The README gives no Python version. The pins suggest Python 3.7 or 3.8.
* `src/envs/__init__.py` imports StarCraft II even when only the Turn game is used, which pulls in
  `pysc2` and the old protobuf stubs.
* The paper reports the Turn result only as a figure, so there is no exact number to compare with.
