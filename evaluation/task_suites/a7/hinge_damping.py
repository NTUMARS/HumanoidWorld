"""Hinge damping used by the A7 recorded execution."""

def apply_damping(scene, view, hinge, setting):
    model = view.solver.mj_model
    joint = next(j for j in range(model.njnt) if model.joint(j).name.endswith(hinge.replace('/', '_')))
    drives = [i for i in range(model.nu) if model.actuator_trnid[i, 0] == joint
              and model.actuator_gainprm[i, 0] > 0 and model.actuator_biasprm[i, 2] < 0]
    drive, = drives
    gains = view.solver.mjw_model.actuator_gainprm
    biases = view.solver.mjw_model.actuator_biasprm
    gain, bias = gains.numpy(), biases.numpy()
    model.actuator_gainprm[drive, 0] = gain[..., drive, 0] = setting['native_gain']
    model.actuator_biasprm[drive, 2] = bias[..., drive, 2] = setting['native_velocity_bias']
    gains.assign(gain)
    biases.assign(bias)
    kd = scene.model.joint_target_kd.numpy()
    kd[scene._qd_start[scene.joint_index(hinge)]] = setting['native_gain']
    scene.model.joint_target_kd.assign(kd)
