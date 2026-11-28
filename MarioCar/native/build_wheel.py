"""Package a compiled PySTK2 extension and its runtime libraries."""
from pathlib import Path
import argparse
import base64
import csv
import hashlib
import io
import zipfile

VERSION = '0.7.4+lookback.1'

LOADER = '''from pathlib import Path
import os

_dll_handles = []
if os.name == "nt":
    _dll_handles.append(os.add_dll_directory(str(Path(__file__).parent / "stk_agent_native_runtime")))
from . import pystk2 as _engine
for _name in dir(_engine):
    if not _name.startswith("__") or _name in ("__version__", "__doc__"):
        globals()[_name] = getattr(_engine, _name)
'''


def build(binary, tag, source, output, dll_dirs=()):
    output.mkdir(parents=True, exist_ok=True)
    dist = f'pysupertuxkart2-{VERSION}.dist-info'
    files = {f'pystk2/{binary.name}': binary.read_bytes(), 'pystk2/__init__.py': LOADER.encode()}
    for folder in dll_dirs:
        for path in sorted(folder.glob('*.dll')):
            key = f'pystk2/stk_agent_native_runtime/{path.name}'
            if key in files and files[key] != path.read_bytes():
                raise ValueError(f'Conflicting DLL: {path.name}')
            files[key] = path.read_bytes()
    files[f'{dist}/METADATA'] = (
        f'Metadata-Version: 2.4\nName: PySuperTuxKart2\nVersion: {VERSION}\n'
        'Summary: PySuperTuxKart2 0.7.4 with optional look_back control\n'
        'Requires-Python: >=3.10\nRequires-Dist: numpy\nRequires-Dist: platformdirs\nRequires-Dist: requests\n'
        'License-Expression: GPL-3.0-or-later\nLicense-File: COPYING\n\n'
        'Based on upstream commit dd70f6823f248ae1df2ce513839a9b2c8c940c39.\n'
    ).encode()
    files[f'{dist}/WHEEL'] = f'Wheel-Version: 1.0\nGenerator: stk-agent-native\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode()
    files[f'{dist}/licenses/COPYING'] = (source/'COPYING').read_bytes()
    files[f'{dist}/licenses/README.md'] = (source/'README.md').read_bytes()
    record = io.StringIO()
    writer = csv.writer(record, lineterminator='\n')
    for name, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
        writer.writerow([name, 'sha256='+digest, len(data)])
    writer.writerow([f'{dist}/RECORD', '', ''])
    files[f'{dist}/RECORD'] = record.getvalue().encode()
    destination = output/f'pysupertuxkart2-{VERSION}-{tag}.whl'
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'wheels')
    parser.add_argument('--dll-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    print(build(args.binary, args.tag, args.source, args.output, args.dll_dir))
