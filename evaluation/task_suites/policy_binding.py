"""Validate policy identity across a run receipt and its completed rollouts."""
import json
import re


def run_checkpoint(output, cases, policy, *, task, budget_s, reference, published_sha):
    """A11/A12 pin the weights before launch, independently of each worker."""
    path = output / 'evaluation_protocol.json'
    if not path.is_file():
        raise ValueError(f'Missing {task} run receipt: {path}')
    receipt = json.loads(path.read_text())
    expected = dict(task=task, policy=policy, budget_s=budget_s, cases=cases)
    if (not policy or not cases or not isinstance(receipt, dict)
            or any(receipt.get(k) != v for k, v in expected.items())):
        raise ValueError(f'{task} run receipt does not match the selected policy or cases')
    sha = receipt.get('checkpoint_sha256')
    if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
        raise ValueError(f'{task} requires a recorded SHA-256 for {policy} weights')
    if policy == reference and sha != published_sha:
        raise ValueError(f'{policy} does not match its published SHA-256')
    return sha


def matches_binding(result, sha):
    """Check the worker's model identity and case against the validated trial metadata."""
    binding = result.get('binding')
    return (isinstance(binding, dict) and binding.get('checkpoint_sha256') == sha
            and binding.get('case') == result['case_id']
            and all(binding.get(k) == result[k] for k in ('task', 'policy', 'seed', 'layout_seed', 'inference_seed')))
