<div align="center">

<img src="https://humanoidworld.github.io/assets/logos/humanoid-world.png" width="360"></img>

<h2 align="center">Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World</h2>

<h2 align="center"><a href="https://humanoidworld.github.io/">Webpage</a> | <a href="https://humanoidworld.github.io/doc/">Document</a> | <a href="https://arxiv.org/abs/2612.11498">Paper</a> | <a href="https://huggingface.co/humanoid-benchmark">Hugging Face</a> | <a href="https://humanoidworld.github.io/leaderboard.html">Leaderboard</a></h2>

</div>

https://github.com/user-attachments/assets/25823df9-a67d-4bc4-97eb-c9f2d71b5ec3

## 📰 News

- **December 20, 2026** — The simulation assets and the expert datasets are now one public Hugging Face dataset,
  [ntumars/HumanoidWorld](https://huggingface.co/datasets/ntumars/HumanoidWorld) (`assets/` and `data/`), with every
  file stored once. `scripts/g1.sh --download` installs `assets/` from its main branch without a login. The release
  is G1 only.
- **December 16, 2026** — Released the G1 evaluation code, the [simulation assets](https://huggingface.co/datasets/ntumars/HumanoidWorld), the expert datasets and the baseline checkpoints on [Hugging Face](https://huggingface.co/humanoid-benchmark).
- **December 2026** — Released the [Humanoid World paper](https://arxiv.org/abs/2612.11498).

## ✨ Highlights

> This branch is the **G1 release**: 22 loco-manipulation tasks on the Unitree G1 with INSPIRE hands.

- 🤖 **Humanoid loco-manipulation** — the robot walks, carries, opens, closes, pushes and places across 22 tasks in homes, offices and a factory.
- 🧭 **Generalization by design** — each task has 350 fixed cases in six categories: plain, appearance (A), layout (B), object geometry (C), initial robot state (D) and scanned rooms (E). 7,650 cases in total.
- 🌍 **Photorealistic simulation** — Newton physics, Gaussian-splat rooms and USD rendering, with the SONIC whole-body controller in the loop.
- 🔌 **Closed-loop policy interface** — a policy runs in its own process, receives head and chest images plus proprioception, and returns action chunks.
- 🧠 **Baselines and data** — [expert datasets](https://huggingface.co/datasets/ntumars/HumanoidWorld/tree/main/data) for every task and checkpoints for ACT, FLASH, ODE, GR00T N1.7, Psi-Zero and FastWAM.
- 📊 **Reproducible scores** — public code, models and assets (each from its repository's main branch); every run reports success rate and coverage.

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

**Requirements:** Linux x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or newer), an NVIDIA RTX-class GPU with at least
24 GB of memory and a driver that supports CUDA 13, about 200 GB of free disk, and network access to GitHub, Hugging
Face, PyPI, the PyTorch wheel index and NVIDIA. No GitHub or Hugging Face login is needed.
[TESTING.md](TESTING.md) has the full host checklist.

```bash
# 1. System packages and tools (Ubuntu 22.04)
sudo apt-get install git git-lfs gcc patch python3-pip vulkan-tools libvulkan1 libgl1 libopengl0 libegl1 \
  libglib2.0-0 libfontconfig1 libxft2 libxss1 libxext6 libxt6 libsm6 libice6
pip install -U uv huggingface_hub

# 2. Code
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch main https://github.com/NTUMARS/HumanoidWorld.git hb_eval
cd hb_eval

# 3. Checks the requirements, then downloads the assets (about 30 GB, to ../hw-assets) and installs the
#    three Python environments. Run it again to resume.
bash scripts/g1.sh --download

# 4. Check the installation
bash scripts/g1.sh --check-network
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check

# 5. Download one policy and run one episode
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task b6 --fetch
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 --category plain --n 1 --results results/b6
```

The first episode takes several extra minutes while TensorRT builds its engines. `coverage 1/1` in
`results/b6/diagnostic_summary.json` means the installation works, whether or not the robot succeeded at the task.
On a machine with several GPUs, choose one with `--gpus 0 --server-gpu 0`.

Next steps:

- [TESTING.md](TESTING.md): step-by-step checks and how to recover from errors
- [evaluation/G1_PAIR.md](evaluation/G1_PAIR.md): installation details, offline installation and controller network
- [evaluation/G1_MODELS.md](evaluation/G1_MODELS.md): published checkpoints for each task
- [evaluation/README.md](evaluation/README.md): full evaluation runs and adding your own policy
- [training/README.md](training/README.md): training on the expert datasets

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

The [Hugging Face dataset](https://huggingface.co/datasets/ntumars/HumanoidWorld) holds `assets/` (the 25 environments,
874 objects, the G1 runtime and the task inputs, installed by `scripts/g1.sh --download`) and `data/` (the expert
datasets, 100 episodes per task).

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
