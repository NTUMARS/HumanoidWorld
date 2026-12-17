from pathlib import Path
import sys,runpy,copy
import humanoid_newton.runtime.project_catalog as catalog
from humanoid_newton.env.robot import RobotManager
load_original=catalog.load_project_task
def trial_profile(*args,**kwargs):
 task,scene=load_original(*args,**kwargs)
 if task['id']=='trolley_scan_contact':
  task=copy.deepcopy(task);task['physics']['num_substeps']=2;task['physics']['collision_decimation']=1
  task['objective']['notes']+='; isolated numerical-performance trial: 2 substeps, collision refresh every substep. Not approved production data.'
 return task,scene
catalog.load_project_task=trial_profile
init_original=RobotManager.__init__
def initialize(self,*args,**kwargs):
 kwargs['startup_timeout_s']=600.;return init_original(self,*args,**kwargs)
RobotManager.__init__=initialize
# Observe transport stalls without changing physics, actions, limits or planner input.
import json,time
def heartbeat_diagnostic(self):
 last_wake=time.monotonic()
 def event(kind, seconds):
  with (self.out_dir/'transport_heartbeat.jsonl').open('a') as stream:
   stream.write(json.dumps(dict(kind=kind,seconds=seconds,monotonic=time.monotonic()))+'\n')
 while not self.stopping.wait(.05):
  now=time.monotonic()
  if now-last_wake>.2:event('heartbeat_wake_gap',now-last_wake)
  last_wake=now
  with self.lock:
   acquired=time.monotonic()
   if acquired-now>.2:event('heartbeat_lock_wait',acquired-now)
   if self.last_obs is not None and acquired-self.last_state>.05:
    started=time.monotonic()
    self.bridge.PublishLowState(self.last_obs)
    elapsed=time.monotonic()-started
    if elapsed>.2:event('publish_duration',elapsed)
    self.last_state=acquired
   if self._packet is not None and acquired-self.last_sent>.1:
    self.socket.send(self._packet)
    self.last_sent=acquired
RobotManager._heartbeat=heartbeat_diagnostic
# Simulation-only single DDS writer; canonical SDK still constructs every message.
import os,shutil,hashlib
from lowstate_relay import LowStateRelay
from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
RELAY_SOURCE=Path(__file__).resolve().with_name('lowstate_relay.py')
EXPECTED_RELAY_SHA='000763cfa229b4df56030e07718875ebf601470f761f1cb81142a1531e33285d'
if hashlib.sha256(RELAY_SOURCE.read_bytes()).hexdigest()!=EXPECTED_RELAY_SHA:
 raise RuntimeError('Pinned LowState relay source changed')
relay_output=None
relay_robot_init_original=RobotManager.__init__
def initialize_relay_robot(self,*args,**kwargs):
 global relay_output
 out=kwargs.get('out_dir',args[1] if len(args)>1 else None)
 if out is None:raise ValueError('Relay provenance needs the native run output directory')
 relay_output=Path(out);relay_output.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(RELAY_SOURCE,relay_output/'lowstate_relay_source.py')
 (relay_output/'transport_relay_manifest.json').write_text(json.dumps(dict(
  source_sha256=EXPECTED_RELAY_SHA,wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  scope='Loopback DDS single writer; exact canonical SDK payload, same 50 ms heartbeat, unchanged 500 ms native watchdog',
  source_snapshot='lowstate_relay_source.py',physics_and_actions_unchanged=True),indent=2))
 return relay_robot_init_original(self,*args,**kwargs)
RobotManager.__init__=initialize_relay_robot
bridge_init_original=UnitreeSdk2Bridge.__init__
def initialize_relay_bridge(self,*args,**kwargs):
 bridge_init_original(self,*args,**kwargs)
 if relay_output is None:raise RuntimeError('Missing relay evidence directory')
 relay=LowStateRelay(int(os.environ['SONIC_DDS_DOMAIN']),relay_output)
 self._simulation_lowstate_relay=relay
 self.low_state_puber.Write=relay.write
UnitreeSdk2Bridge.__init__=initialize_relay_bridge
relay_robot_stop_original=RobotManager.stop
def stop_relay_robot(self):
 try:return relay_robot_stop_original(self)
 finally:
  relay=getattr(getattr(self,'bridge',None),'_simulation_lowstate_relay',None)
  if relay is not None:relay.close()
RobotManager.stop=stop_relay_robot

runpy.run_path(str(Path.cwd()/'evaluation/runners/trolley_push_collect.py'),run_name='__main__')
