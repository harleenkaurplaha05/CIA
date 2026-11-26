# Setup

| Item | Value |
|---|---|
| Platform | Google Colab (free tier), runtime type "T4 GPU" |
| Operating system | Ubuntu 24.04.4 LTS |
| Python | 3.13.16 |
| CPU / RAM | 2 vCPUs, about 12 GB RAM |
| GPU | Tesla T4 (available, but **not used** for the final runs: `use_cuda=False`, see NOTES.md) |
| PyTorch | 2.14.1+cu130 |
| NumPy | 2.4.6 |
| sacred | 0.8.7 |
| PyYAML | 6.0.3 |
| gym | 0.25.2 |
| Date of runs | 26 November 2026 (UTC), 27 November 2026 (IST) |
| Random seeds | 1, 2, 3 (passed as `seed=<n>` to sacred; the code seeds NumPy and PyTorch from it) |

## Environment

Colab gives a fresh, clean environment for every session. The packages were installed with

```bash
pip install -r requirements.txt
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

The full list of packages in the Colab session (`pip freeze`) is saved in `logs/pip_freeze_colab.txt`.
`requirements.txt` contains the subset of that list that this code needs, with the exact versions.
The authors' original pins are kept in `requirements_original.txt`.

## Training settings

Authors' configuration (`src/config/algs/qmix_turn.yaml`, `cia_grad_qmix_turn.yaml`,
`src/config/envs/turn.yaml`) with one change: `t_max = 500000` instead of 2,050,000.
Six runs (2 methods x 3 seeds) were run in parallel with `run_all.sh`, one CPU thread each.
