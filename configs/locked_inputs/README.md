Locked versions of shared JSON inputs, named by SHA-256. `src/humanoid_newton/runtime/locked_inputs.py`
reads them to compare a drifted JSON input (asset.json, scene configs) with the version an evaluation lock pins,
so the check works without the git history those versions were committed in.
