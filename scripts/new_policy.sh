#!/usr/bin/env bash
# Create evaluation/policy/<Name>/ from the template: an adapter (model.py) and its registry (deploy.yml).
#   bash scripts/new_policy.sh MyPolicy [--env <environment of evaluation/policy/envs.yaml> | --python <interpreter>]
# Then: fill in Model.__init__ / get_action (evaluation/README.md#the-model-interface), put a checkpoint at
# checkpoints/<Name>/<checkpoint>/ and run:
#   .venv_sim/bin/python evaluation/run.py --task <task> --policy <Name>/<checkpoint> --category plain --n 2
set -euo pipefail
name=${1:?usage: scripts/new_policy.sh <Name> [--env NAME | --python PATH]}
shift
[[ "$name" =~ ^[A-Za-z][A-Za-z0-9_]*$ ]] || { echo "policy name: letters, digits and _ only" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
dest="$root/evaluation/policy/$name"
[[ -e "$dest" ]] && { echo "$dest exists" >&2; exit 1; }
interpreter="env: baselines"
case "${1:-}" in
  --env) interpreter="env: ${2:?--env NAME}";;
  --python) interpreter="python: ${2:?--python PATH}";;
  "") ;;
  *) echo "unknown option $1" >&2; exit 2;;
esac
mkdir -p "$dest" "$root/checkpoints/$name"
sed -e "s/^policy_name: _template/policy_name: $name/" -e "s#^env: baselines#$interpreter#" \
    -e "/^  b7_dfx6_e10:/d" -e "s/^checkpoints:$/checkpoints: {}/" -e "/^default_checkpoint:/d" \
    "$root/evaluation/policy/_template/deploy.yml" > "$dest/deploy.yml"
cp "$root/evaluation/policy/_template/model.py" "$dest/model.py"
echo "created $dest (deploy.yml, model.py) and checkpoints/$name/"
