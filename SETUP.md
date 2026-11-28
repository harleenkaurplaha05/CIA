# Setup

Two Colab sessions were used. The final results come from session 2.

| Item | Session 1: attempts 1-5 (26 Nov 2026) | Session 2: final runs (28 Nov 2026) |
|---|---|---|
| Platform | Google Colab (free), runtime "T4 GPU" | Google Colab (free), runtime "CPU" |
| Operating system | Ubuntu 24.04.4 LTS | Ubuntu 24.04.5 LTS |
| Python | 3.13.16 | 3.13.18 |
| CPU / RAM | 2 vCPUs, about 12 GB | 2 vCPUs (Intel Xeon @ 2.20 GHz), about 12 GB |
| GPU | Tesla T4 (tested, slower, see NOTES.md) | none (`use_cuda=False`) |
| PyTorch | 2.14.1+cu130 | 2.14.1+cpu |
| NumPy | 2.4.6 | 2.4.6 |
| sacred | 0.8.7 | 0.8.7 |
| PyYAML | 6.0.3 | 6.0.3 |
| gym | 0.25.2 | 0.25.2 |
| protobuf | - | 6.33.6 (`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`) |
| matplotlib | - | 3.10.0 |

Random seeds: 1, 2 and 3, passed as `seed=<n>`; `src/main.py` seeds NumPy and PyTorch from it, and the
Turn environment uses NumPy's generator.

## Environment

Colab gives a fresh, clean environment for every session. Install and run:

```bash
git clone https://github.com/harleenkaurplaha05/CIA.git
cd CIA
pip install -r requirements.txt
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

`requirements.txt` was made with `pip freeze`, keeping only the packages this code needs, with exact
versions. The full `pip freeze` of session 1 is in `logs/pip_freeze_colab.txt`. The authors' original
pins are kept in `requirements_original.txt`.

## Training settings

Authors' configuration (`src/config/algs/qmix_turn.yaml`, `cia_grad_qmix_turn.yaml`,
`src/config/envs/turn.yaml`) with one change: `t_max = 500000` instead of 2,050,000.
Six runs (2 methods x 3 seeds) ran in parallel with `run_all.sh`, one CPU thread each, at about
45 environment steps per second per run; wall-clock time 3 h 01 min.
