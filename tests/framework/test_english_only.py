"""Check tracked and non-ignored file names and text for Chinese characters."""
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Numeric bounds keep this file safe to scan after decoding escaped strings.
RANGES = (
    (0x3000, 0x303F), (0x3100, 0x312F), (0x31A0, 0x31BF),
    (0x3400, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF),
    (0x20000, 0x2EE5F), (0x2F800, 0x2FA1F), (0x30000, 0x3347F),
)
CHINESE = re.compile('[' + ''.join(chr(low) + '-' + chr(high) for low, high in RANGES) + ']')


def test_no_chinese_text():
    listing = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                             capture_output=True)
    if listing.returncode:
        pytest.skip('not a Git checkout')
    found = []
    for name in listing.stdout.decode().split('\0'):
        if CHINESE.search(name):
            found.append(name)
            continue
        path = ROOT / name
        if not name or not path.is_file():
            continue
        content = path.read_bytes()
        if b'\0' not in content and CHINESE.search(content.decode(errors='ignore')):
            found.append(name)
    assert not found
