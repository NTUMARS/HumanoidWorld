"""ONNX server for the synchronous Python SONIC (h2_sonic_python.py): runs the released H2 SONIC encoder
(model_encoder_full, 1751 -> 64 token) and decoder (model_decoder, 994 -> 29 action) on the CPU in an interpreter that
has onnxruntime (data/hb_models/stacks/sonic_ort/.venv), so the simulation environment stays unchanged.

Protocol on stdin/stdout, little-endian float32: request = encoder input (1751) followed by the decoder input without
its token (930); reply = token (64) followed by the action (29). An empty request (zero length) ends the server.
Each request is prefixed by its uint32 byte length.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    models = Path(sys.argv[1])
    manifest = json.loads((models / 'deployment_manifest.json').read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {}
    for name in ('model_encoder_full', 'model_decoder'):
        path = models / f'{name}.onnx'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['model_sha256'][name]:
            raise SystemExit(f'SHA256 mismatch: {name}')
        sessions[name] = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    stdout.write(b'R')
    stdout.flush()
    while True:
        head = stdin.read(4)
        if len(head) < 4:
            break
        (size,) = struct.unpack('<I', head)
        if size == 0:
            break
        data = np.frombuffer(stdin.read(size), '<f4')
        encoder_input, rest = data[:1751][None], data[1751:]
        token = sessions['model_encoder_full'].run(None, {'obs_dict': encoder_input})[0][0].astype('<f4')
        decoder_input = np.concatenate([token, rest])[None].astype(np.float32)
        action = sessions['model_decoder'].run(None, {'obs_dict': decoder_input})[0][0].astype('<f4')
        stdout.write(np.concatenate([token, action]).astype('<f4').tobytes())
        stdout.flush()


if __name__ == '__main__':
    main()
