# Psi0 for G1

Use the dedicated Psi0 interpreter for inference. Install the G1 simulator and the task assets first. Run the following commands from the benchmark checkout on Linux x86-64 with an NVIDIA GPU that supports BF16.

```bash
bash scripts/install_psi0.sh
.venv_sim/bin/python -B scripts/g1_model.py --model psi0 --list
.venv_sim/bin/python -B scripts/g1_model.py --model psi0 --task a3 --fetch --run -- --category plain --n 1 --results results/psi0-check
```

The example runs one ordinary A3 case. Its diagnostic output does not establish a benchmark success rate. For the full A3 suite, omit `--category plain --n 1` and choose a new results directory. On later runs omit `--fetch`. A direct call with already installed weights is also valid.

```bash
bash scripts/g1.sh --task a3 --policy PSI0/a3_v4_cmd_s11000 --category plain --n 1 --results results/a3-psi0
```

## Environment and downloads

* The installer checks out [Psi0 at cda3fdf](https://github.com/physical-superintelligence-lab/Psi0/tree/cda3fdfafe47cb6fa75400d013de1bd36e3cea05) in `upstream/Psi0-cda3fdf` and installs the inference dependencies in `.venvs/psi0` using Git and uv. It selects Python 3.11, PyTorch 2.7.0, torchvision 0.22.0, Transformers 4.57.1, diffusers 0.37.0 and the CUDA 12.8 wheels. Use `HB_PSI0_TORCH_BACKEND=cu126` for the CUDA 12.6 builds used in the original deployment. PyTorch SDPA handles attention.
* To reuse an environment, export `HB_ENV_PSI0` as the absolute path to its Python interpreter before setup and evaluation. The installer leaves its packages unchanged. Provide the pinned Psi0 source checkout or install the same revision in that environment. The local source tree takes precedence.
* `bash scripts/install_psi0.sh --check` checks interpreter dependencies. `bash scripts/install_psi0.sh --offline` uses a previously provisioned checkout and cached uv packages. Neither option fetches weights.
* The model fetcher installs five files per task from [the benchmark checkpoint release](https://huggingface.co/humanoid-benchmark/psi0/tree/b74ea56c024b12c2204c2b96f489d47c7cce5b04), about 11.22 GB per task, under `checkpoints/PSI0/<checkpoint>`. Allow additional space for the download cache. It also installs the [shared processor and tokenizer](https://huggingface.co/USC-PSI-Lab/psi-model/tree/39b231a71704b40563ec40c123a4506d0092f5e6/psi0/postpre.sonic1.1.unifolm.2609181726.40k) under `checkpoints/PSI0/psi0/postpre.sonic1.1.unifolm.2609181726.40k/`. The 11 shared files occupy 15.89 MB. The task checkpoint already includes both neural networks.
* For a local mirror, pass `--fetch --from-dir DIR` with the two original snapshot layouts at `DIR/humanoid-benchmark/psi0/` and `DIR/USC-PSI-Lab/psi-model/`. Verify a restored task with `.venv_sim/bin/python -B scripts/g1_model.py --model psi0 --task a3 --check`. This checks file integrity. A real rollout also exercises the simulator, GPU, policy and task checker.

## Supported checkpoints

The registry selects one checkpoint per task. The pinned file inventory and exact upstream paths are in [g1-models.lock.json](../../assets/g1-models.lock.json). Use [deploy.yml](deploy.yml) to inspect the task instructions and steps. Always specify a task and checkpoint.

| Training hand labels | Task IDs |
|---|---|
| Commanded Inspire hands | `a3`, `a4`, `a7`, `a12`, `b17` |
| Measured Inspire hands | `a9`, `a10`, `a20`, `a29`, `b1`, `b5`, `b6`, `b7a`, `b7b`, `b8`, `c6` |

A9 uses the earlier pedal-open release. A29 uses the black-marble v1 dataset. A12 uses a different data revision from the ACT reference. Report each model's training data and hand labels when comparing results. A12 and B5 use shared host loopback by default. Run `bash scripts/g1.sh --check-network` to verify it. See [controller networking](../../G1_PAIR.md#controller-network) for optional isolation. The published A1 ground-pickup checkpoint covers a different task from bread-to-microwave. A28 is a separate collection from A11. These and the remaining unmatched G1 tasks have no fallback in this registry.

## Inference contract

The adapter follows the original benchmark implementation. Each query supplies current 480 by 640 RGB uint8 frames in ego-view and chest order, a measured 44-value state and the request seed. The model resizes each view to 270 by 480 using nearest-neighbor sampling, applies the training bounds to the state and uses the lowercased instruction's cached CLIP vector. A different instruction or incompatible protocol is rejected.

Ten Euler flow steps generate 30 rows of 76 values. Each row contains a 64-value SONIC token followed by six left and six right hand channels. Both training label conventions use that wire format. The benchmark runner determines when to replan. The adapter uses the shared server's serialized inference lock when injecting seeded noise. It loads only local model files at evaluation time.

Run `python -B -m unittest evaluation.test_psi0` for CPU contract tests. These use a stub network and do not measure policy performance.
