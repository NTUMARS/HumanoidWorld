"""GPU/scene/Tk smoke check, without DDS publication or SONIC commands."""
import tkinter

from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from gear_sonic.utils.newton_sim.base_sim import NewtonEnv

root = tkinter.Tk()
root.withdraw()
root.update()
root.destroy()
config = SimLoopConfig(simulator='newton', wbc_version='sonic_model12_inspire')
env = NewtonEnv(config.load_wbc_yaml(), onscreen=False)
try:
    for _ in range(10):
        env.state_0.clear_forces()
        env.solver.step(env.state_0, env.state_1, env.control, env.contacts, env.sim_dt)
        env.state_0, env.state_1 = env.state_1, env.state_0
    print('PASS: packaged Tk + G1/INSPIRE + Newton GPU, 10 physics steps; no DDS control')
finally:
    env.close()
