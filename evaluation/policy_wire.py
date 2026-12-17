"""Messages between the simulation client (evaluation/policy_client.py, .venv_sim) and a policy server
(evaluation/serve_policy.py, the policy's environment): a JSON header and raw array bytes, over
multiprocessing.connection. No pickle crosses the two environments' numpy installs, and this file uses only the
standard library and numpy (the server loads it by path, outside its isolated sys.path).

An alias may reference an earlier array in the same message when the peer advertises support.
Decoded arrays, including aliases, are separate, writable, contiguous copies.
"""
import json
import struct

import numpy as np


def pack(meta, arrays=None, *, array_aliases=False):
    entries, buffers, names = [], [], {}
    for name, value in (arrays or {}).items():
        if array_aliases:
            first_name = names.setdefault(id(value), name)
            if first_name != name:
                entries.append((name, first_name))
                continue
        value = np.ascontiguousarray(value)
        entries.append((name, value.dtype.str, value.shape))
        buffers.append(memoryview(value.reshape(-1).view(np.uint8)))
    head = json.dumps(dict(meta=meta, arrays=entries)).encode()
    return b''.join([struct.pack('<Q', len(head)), head, *buffers])


def unpack(data):
    size = struct.unpack_from('<Q', data)[0]
    header = json.loads(bytes(data[8:8+size]))
    offset, arrays = 8+size, {}
    for entry in header['arrays']:
        # A two-field entry names an array already decoded in this message.
        if len(entry) == 2:
            name, source = entry
            arrays[name] = arrays[source].copy()
            continue
        name, dtype, shape = entry
        dtype, count = np.dtype(dtype), int(np.prod(shape))
        arrays[name] = np.frombuffer(data, dtype, count=count, offset=offset).reshape(shape).copy()
        offset += count*dtype.itemsize
    return header['meta'], arrays
