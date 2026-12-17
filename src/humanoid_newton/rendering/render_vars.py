"""RenderVar lookup for project cameras on OVRTX 0.4 and 0.5."""


def render_var(frame, name):
    """Accept an exact output key or a unique USD sourceName within this product's frame."""
    outputs = frame.render_vars
    if name in outputs:
        return outputs[name]
    matches = [output for output in outputs.values() if getattr(output, 'source_name', None) == name]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f'Expected one RenderVar for {name!r}, found {len(matches)} in {list(outputs)}')
