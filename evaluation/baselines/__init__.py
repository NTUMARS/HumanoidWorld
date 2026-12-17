"""FM-DiT, DP (Diffusion Policy, DDPM-DiT), ACT, FLASH, ODE-MLP and ODE-DiT visuomotor baselines of the Humanoid
Benchmark.

FM-DiT, DP and ACT are ported from DextraVerse's imitation-learning core (`dextraverse/algorithms/il/models/
{fm_dit,ddpm_dit,act}.py` and their networks), FLASH and FM-DiT (FLASH) (FLASH-Policy's own FM-DiT; `fm_dit_flash.py`, a separate entry from the
DextraVerse FM-DiT) from NTUMARS/FLASH-Policy @ f47e490 (`flash.py`), ODE-MLP and
ODE-DiT after ODE Policy's G1 port (github.com/NTUMARS/ODE-POLICY real-g1; networks in ode_nets.py), each in its
authors' own configuration; torch only. `train.py` trains one on a task's LeRobot v2.1 expert dataset through a robot
contract (`data.CONTRACTS`: G1 state44/action76 or H2 state78/action75); `runtime.BaselinePolicy` serves a checkpoint
to the G1 evaluation adapters (`evaluation/policy/{FMDiT,FMDiT_FLASH,DP,ACT,FLASH,ODEMLP,ODEDiT}/model.py`, via `adapters.py`) and
to the H2 adapter
(`evaluation/runners/h2_policy_adapters/baseline.py`). Usage and the environment: evaluation/README.md#baselines.
"""
