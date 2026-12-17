"""Version-specific native SONIC deployment settings."""
from pathlib import Path
from collections.abc import Mapping


def motor_gain_arguments(models: Mapping[str, str]) -> list[str]:
    """Select official ankle-pitch tuning only for the SONIC v1.1 decoder."""
    decoder = models.get('decoder', 'policy/sonic_v1_1/model_decoder.onnx')
    if Path(decoder).parent.name != 'sonic_v1_1':
        return []
    return ['--motor-kp-scale', '4,10=1.5', '--motor-kd-scale', '4,10=1.5']
