<div align="center">

<img src="https://humanoidworld.github.io/assets/logos/humanoid-world.png" width="360"></img>

<h2 align="center">Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World</h2>

<h2 align="center"><a href="https://humanoidworld.github.io/">Webpage</a> | <a href="https://humanoidworld.github.io/doc/">Document</a> | <a href="https://arxiv.org/abs/2612.11498">Paper</a> | <a href="https://huggingface.co/humanoid-benchmark">Hugging Face</a> | <a href="https://humanoidworld.github.io/leaderboard.html">Leaderboard</a></h2>

</div>

https://github.com/user-attachments/assets/25823df9-a67d-4bc4-97eb-c9f2d71b5ec3

## 📰 News

- **December 16, 2026** — Released the G1 evaluation code, the [simulation assets](https://huggingface.co/datasets/ntumars/HumanoidWorld), the expert datasets and the baseline checkpoints on [Hugging Face](https://huggingface.co/humanoid-benchmark).
- **December 2026** — Released the [Humanoid World paper](https://arxiv.org/abs/2612.11498).

## ✨ Highlights

> This branch is the **G1 release**: 22 loco-manipulation tasks on the Unitree G1 with INSPIRE hands.

- 🤖 **Humanoid loco-manipulation** — the robot walks, carries, opens, closes, pushes and places across 22 tasks in homes, offices and a factory.
- 🧭 **Generalization by design** — each task has 350 fixed cases in six categories: plain, appearance (A), layout (B), object geometry (C), initial robot state (D) and scanned rooms (E). 7,650 cases in total.
- 🌍 **Photorealistic simulation** — Newton physics, Gaussian-splat rooms and USD rendering, with the SONIC whole-body controller in the loop.
- 🔌 **Closed-loop policy interface** — a policy runs in its own process, receives head and chest images plus proprioception, and returns action chunks.
- 🧠 **Baselines and data** — expert datasets for every task and checkpoints for ACT, FLASH, ODE, GR00T N1.7, Psi-Zero and FastWAM.
- 📊 **Reproducible scores** — pinned code, assets and checkpoints; every run reports success rate and coverage.

## 📚 Documentation

The [Humanoid World documentation](https://humanoidworld.github.io/doc/) is the full reference.

| Section | Description |
| :-- | :-- |
| [Install & Download](https://humanoidworld.github.io/doc/install.html) | Host requirements, code and asset checkouts, and the three environments. |
| [Quick Evaluation](https://humanoidworld.github.io/doc/evaluation.html) | Run one case, a full task or all 22 tasks, and read the results. |
| [Simulation Tasks](https://humanoidworld.github.io/doc/simulation.html) | The 22 G1 tasks, their goals and success rules. |
| [Generalization Evaluation](https://humanoidworld.github.io/doc/randomization.html) | What each case category varies. |
| [Policy Interface & Training](https://humanoidworld.github.io/doc/policy.html) | Add your own model, use the published checkpoints, and train on the datasets. |
| [Configurations](https://humanoidworld.github.io/doc/config.html) | Task, scene, camera and runner options. |
| [Reporting Results](https://humanoidworld.github.io/doc/submission.html) | How to report scores and submit to the leaderboard. |
| [Common Issues](https://humanoidworld.github.io/doc/issues.html) | Installation, evaluation and training troubleshooting. |

## 🚀 Quick Start

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch main https://github.com/NTUMARS/HumanoidWorld.git hb_eval
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/ntumars/HumanoidWorld hw-data
git -C hw-data lfs install --local
git -C hw-data checkout --detach af6a8b9f0f5f297ab3a52b12c43d9bff772e2481 && git -C hw-data lfs pull --include "assets/**"

cd hb_eval
bash scripts/g1.sh --bundle ../hw-data/assets # install the assets and the three environments
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task b6 --fetch
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 --category plain --n 1 --results results/b6
```

See [Install & Download](https://humanoidworld.github.io/doc/install.html) for requirements and
[Quick Evaluation](https://humanoidworld.github.io/doc/evaluation.html) for full runs.

## 🗂️ Repository Structure

```text
scripts/g1.sh            install, check and evaluate
evaluation/tasks/g1/     the 22 task definitions
evaluation/policy/       policy adapters and checkpoint registries
evaluation/runners/      rollouts and scoring
training/                training entry point and adapters to upstream trainers
src/humanoid_newton/     simulation and rendering
whole_body_controller/   SONIC whole-body controller
configs/, assets/        task layouts and asset registry
```

## 📝 Citation

```bibtex
@misc{zuo2026humanoidworldcomprehensivebenchmark,
      title={Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World},
      author={Kuangji Zuo and Jiaqi Bai and Zhuoyuan Yu and Wenqi Liang and Chuhao Zhou and Bofan Lyu and Hengyu Dai and Junpeng Zhang and Tong Li and Yiyan He and Zhiqin Zhang and Fengrui Huang and Wenrui Hu and Daoyuan Zhu and Yuhang Zhang and Yuman Gao and Jindou Jia and Jiahua Dong and Jianfei Yang},
      year={2026},
      eprint={2612.11498},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.11498},
}
```

## ⚖️ License

The code is licensed under the [Apache License 2.0](LICENSE). Original benchmark assets, datasets, documentation
and illustrations are licensed under [CC BY 4.0](LICENSE-ASSETS.md). Third-party components, assets and model
weights keep their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).

<p align="center">
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree_G1-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Tasks 22" src="https://img.shields.io/badge/Tasks-22-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="License Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Assets CC BY 4.0" src="https://img.shields.io/badge/Assets-CC_BY_4.0-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
