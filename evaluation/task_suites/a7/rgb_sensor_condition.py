from pathlib import Path
import hashlib,json
import numpy as np
from .rgb_perturbation import transform_rgb

class RGBSensorCondition:
    '''Episode-fixed condition; call once per actual observation, never on physics.'''
    def __init__(self, name, seed, config_path=None):
        path=Path(config_path) if config_path else Path(__file__).with_name('rgb_sensor_conditions.json')
        payload=path.read_bytes();config=json.loads(payload)
        if config.get('schema_version') != 1: raise ValueError('unsupported condition schema')
        if name not in config['conditions']: raise ValueError('unknown condition')
        self.name=name;self.seed=int(seed);self.settings=dict(config['conditions'][name])
        self.rng={}
        self.metadata={'schema_version':1,'condition':name,'seed':self.seed,
                       'settings':self.settings.copy(),'config_sha256':hashlib.sha256(payload).hexdigest()}
    def apply(self, view, rgb):
        if view not in ('head','chest'): raise ValueError('view must be head or chest')
        if view not in self.rng:
            child=np.random.SeedSequence([self.seed,0 if view=='head' else 1])
            self.rng[view]=np.random.default_rng(child)
        return transform_rgb(rgb,rng=self.rng[view],**self.settings)
