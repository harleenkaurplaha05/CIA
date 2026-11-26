# Reproduction of CIA (AAAI 2023) on the Turn game

This is a fork of the authors' repository, made for a reproduction study. The authors' original README
is kept below as [README_original.md](README_original.md), and their licence (Apache-2.0) is unchanged.

## Overview

* **Paper:** S. Liu, Y. Zhou, J. Song, T. Zheng, K. Chen, T. Zhu, Z. Feng and M. Song,
  "Contrastive Identity-Aware Learning for Multi-Agent Value Decomposition",
  *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(10), 2023.
* **DOI:** [10.1609/aaai.v37i10.26370](https://doi.org/10.1609/aaai.v37i10.26370)
* **Original repository:** <https://github.com/liushunyu/CIA>
* **Reproduced result:** Fig. 4(b) of the paper, test return of QMIX and QMIX (CIA) on the didactic
  Turn game (no StarCraft II needed).
* **Outcome:** see [Differences from the paper](#differences-from-the-paper).

## Setup

Tested on Google Colab (Python 3.13, Ubuntu 24.04, 2 vCPUs). Full details are in [SETUP.md](SETUP.md).

```bash
git clone https://github.com/harleenkaurplaha05/CIA.git
cd CIA
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions used (taken from `pip freeze`). The authors' original
2022 pins are kept in `requirements_original.txt`; they do not install on Python 3.13 (see
[NOTES.md](NOTES.md), attempt 1).

## How to run

1. Quick check (about 1.5 minutes, 20k steps, one run):

   ```bash
   export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
   python src/main.py --config=qmix_turn --env-config=turn with env_args.map_name=turn t_max=20000 use_cuda=False
   ```

2. Full reproduction: QMIX and QMIX (CIA), seeds 1 to 3, 500k steps each, six runs in parallel
   (about 3 hours on free Colab):

   ```bash
   bash run_all.sh 500000
   ```

3. Collect the results and draw the figure:

   ```bash
   python collect_results.py 500000
   python make_figure.py
   ```

In Colab, put `!` in front of each command, or run them in a `%%bash` cell.

## Expected output

* `logs/qmix_turn_seed{1,2,3}.log` and `logs/cia_grad_qmix_turn_seed{1,2,3}.log`: training logs.
* `results/sacred/<id>/`: sacred records for each run (config, metrics).
* `results/my_results.csv`: test return of every run every 10k steps (columns
  `method, seed, t_env, test_return_mean`).
* `results/summary.csv`: mean and standard deviation over the three seeds, with the paper values.
* `fig1.pdf`: Figure 1 (one IEEE column wide, vector).

## Differences from the paper

RESULTS_PLACEHOLDER

Code changes needed to run on Python 3.13 (all in `src/main.py`, details in [NOTES.md](NOTES.md)):

* `yaml.load(f)` -> `yaml.load(f, Loader=yaml.FullLoader)` (PyYAML 6).
* `collections.Mapping` -> `collections.abc.Mapping` (Python 3.10+).
* Environment variable `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`, because the StarCraft II
  protobuf stubs are imported even for the Turn game.

Added files: `run_all.sh`, `collect_results.py`, `make_figure.py`, `SETUP.md`, `NOTES.md`,
`CITATION.cff`, `logs/`, `results/`, `fig1.pdf`.

## Citation

If you use this reproduction, please cite the original paper:

```bibtex
@article{Liu_2023,
  title={Contrastive Identity-Aware Learning for Multi-Agent Value Decomposition},
  volume={37}, number={10},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  author={Liu, Shunyu and Zhou, Yihe and Song, Jie and Zheng, Tongya and Chen, Kaixuan and Zhu, Tongtian and Feng, Zunlei and Song, Mingli},
  year={2023}, pages={11595--11603},
  DOI={10.1609/aaai.v37i10.26370}
}
```

The reproduction itself can be cited with [CITATION.cff](CITATION.cff).
