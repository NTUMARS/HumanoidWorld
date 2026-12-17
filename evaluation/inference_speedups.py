"""Measured inference speed-ups shared by the policy adapters (evaluation/README.md#fast-evaluation).

A policy adapter (evaluation/policy/<name>/model.py, running in its own interpreter) loads this file by path and
passes torch in, so it imports nothing at module level:

    spec = importlib.util.spec_from_file_location('hb_inference_speedups', REPO/'evaluation/inference_speedups.py')

Each speed-up here fixes one cause found with bench_policy.py and a profiler, keeps the model's numbers (its record says
how close, measured on the loaded module), and is applied only where that cause was measured: the same model can be
fast in another environment.

fp32_patch_embed: the vision patch embedding of Qwen2.5-VL / Qwen3-VL (a Conv3d whose kernel equals its
stride) in bfloat16 fell back to aten::slow_conv_dilated3d on the RTX 5090 (sm_120) with torch 2.9.0+cu128 / cuDNN 9.10
(model/.venv): 2.09 s of CPU-bound copies per GR00T N1.7 request (Cosmos-Reason2-2B backbone), 98 % of it (py-spy).
In float32 cuDNN runs it: 0.044 s per request, the action chunk equal to 0.005 (cosine 0.99993; patch_embed_equivalence
in evaluation/runners/task_data/b6/20261112_b6_e20_rate/profile). PSI0's Qwen3-VL-2B in model/.venv_psi0 runs at 0.09-0.15 s per request
without it.
"""


def fp32_patch_embed(module, torch, *, verify=True, check_patches=64, seed=0):
    """Run a Qwen-VL vision PatchEmbed (`proj` Conv3d with kernel == stride; attributes in_channels,
    temporal_patch_size, patch_size, embed_dim) in float32 and cast the result back to the module dtype. The inputs are
    rounded to the module dtype first and the weights are the module's own (as float32), so only the accumulation and
    the single output rounding differ from the original convolution.

    verify: compare with the original forward on `check_patches` random patches before switching (one call each) and
    return the deviation; the record goes into the adapter's load report. Idempotent."""
    if getattr(module, '_hb_fp32_patch_embed', None):
        return dict(module._hb_fp32_patch_embed, already_applied=True)
    proj = module.proj
    if not isinstance(proj, torch.nn.Conv3d) or tuple(proj.kernel_size) != tuple(proj.stride):
        raise TypeError(f'{type(module).__name__}.proj is not a Conv3d with kernel == stride: {proj}')
    shape = (-1, module.in_channels, module.temporal_patch_size, module.patch_size, module.patch_size)
    weight = proj.weight.detach().float()
    bias = None if proj.bias is None else proj.bias.detach().float()
    dtype, original = proj.weight.dtype, module.forward

    def forward(hidden_states):
        x = hidden_states.view(*shape).to(dtype).float()
        # An outer policy autocast context must not cast this back to bf16.
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = torch.nn.functional.conv3d(x, weight, bias, stride=proj.stride,
                                          padding=proj.padding, dilation=proj.dilation, groups=proj.groups)
        return y.to(dtype).view(-1, module.embed_dim)

    record = dict(speedup='fp32_patch_embed', module=type(module).__name__, dtype=str(dtype).replace('torch.', ''),
                  kernel=list(proj.kernel_size))
    if verify:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        width = module.in_channels*module.temporal_patch_size*module.patch_size**2
        x = torch.randn(check_patches, width, generator=generator).to(device=proj.weight.device, dtype=dtype)
        with torch.inference_mode():
            a, b = original(x).float(), forward(x).float()
        cosine = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        record.update(check_patches=check_patches, max_abs_diff=round(float((a - b).abs().max()), 6),
                      scale=round(float(a.abs().max()), 4), cosine=round(float(cosine), 7))
    module.forward = forward
    module._hb_fp32_patch_embed = record
    return record


def apply_fp32_patch_embeds(root, torch, **kwargs):
    """fp32_patch_embed on every submodule of `root` whose class name ends in 'PatchEmbed' and whose `proj` is a
    Conv3d (Qwen2.5-VL, Qwen3-VL). Returns {module path: record}; empty when there is none."""
    return {name: fp32_patch_embed(m, torch, **kwargs) for name, m in root.named_modules()
            if type(m).__name__.endswith('PatchEmbed') and isinstance(getattr(m, 'proj', None), torch.nn.Conv3d)}
