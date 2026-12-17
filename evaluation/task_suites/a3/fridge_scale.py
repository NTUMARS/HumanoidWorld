"""Apply the recorded A3 whole-fridge physical scaling during scene construction.

This preserves the original affine mass/inertia rule and scopes the loader patch
to one worker. It must be verified on the actual simulator before production use.
"""
from contextlib import contextmanager, nullcontext
import inspect
import textwrap
import numpy as np


def context_for(case):
    v = case['variant']
    if v['kind'] != 'whole_fridge_scale':
        return nullcontext()
    return _scaled_loader((1., float(v['width']), float(v['height'])))


@contextmanager
def _scaled_loader(scale):
    import humanoid_newton.engine.scene_objects as module
    from pxr import Gf
    from . import fridge_scaled_mass
    values = tuple(float(x) for x in scale)
    if len(values) != 3 or any(not np.isfinite(x) or x <= 0 for x in values):
        raise ValueError('invalid refrigerator scale')
    original = module.add_prop_instances
    source = textwrap.dedent(inspect.getsource(original))
    pairs = [
        ("        target.GetPrim().GetReferences().AddReference(str(visual))",
         "        target.GetPrim().GetReferences().AddReference(str(visual))\n        if asset_name == 'refrigerator': target.AddScaleOp().Set(_a3_Gf.Vec3f(*_a3_fridge_scale))"),
        ("        physical_root.GetPrim().GetReferences().AddReference(str(visual))",
         "        physical_root.GetPrim().GetReferences().AddReference(str(visual))\n        if asset_name == 'refrigerator': physical_root.AddScaleOp().Set(_a3_Gf.Vec3f(*_a3_fridge_scale))"),
        ("            skip_mesh_approximation=not authored_approximation)",
         "            skip_mesh_approximation=not authored_approximation)\n        if asset_name == 'refrigerator': _a3_mass.apply(component, _a3_fridge_scale)")]
    for old, new in pairs:
        if source.count(old) != 1:
            raise RuntimeError('scene object loader changed; A3 physical scale must be revalidated')
        source = source.replace(old, new)
    namespace = module.__dict__
    keys = {'_a3_Gf': Gf, '_a3_fridge_scale': values, '_a3_mass': fridge_scaled_mass}
    if any(k in namespace for k in keys):
        raise RuntimeError('nested refrigerator scale patches are unsupported')
    namespace.update(keys)
    try:
        exec(compile(source, inspect.getsourcefile(original), 'exec'), namespace)
        yield
    finally:
        module.add_prop_instances = original
        for key in keys:
            namespace.pop(key, None)
