from pathlib import Path
import hashlib
import json
import subprocess
import sys


def select_wheel(root):
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    supported = list(sys_tags())
    candidates = []
    for path in (root/'native'/'wheels').glob('*.whl'):
        _, version, _, tags = parse_wheel_filename(path.name)
        if str(version) != '0.7.4+lookback.1':
            continue
        positions = [supported.index(tag) for tag in tags if tag in supported]
        if positions:
            candidates.append((min(positions), path))
    if not candidates:
        raise RuntimeError('No hay wheel nativo compatible con este entorno. Esta entrega incluye Python 3.11 de 64 bits para Windows y Linux x86-64; revisa native/README.md.')
    return min(candidates)[1]


def main():
    root = Path(__file__).resolve().parent
    wheel = select_wheel(root)
    hashes = json.loads((root/'native'/'wheels'/'SHA256.json').read_text())
    expected = hashes.get(wheel.name)
    if not expected or hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
        raise RuntimeError('El wheel nativo no coincide con SHA256.json')
    subprocess.run([sys.executable, '-m', 'pip', 'install', str(wheel)], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', str(root)], check=True)
    subprocess.run([sys.executable, '-c', 'import pystk2; assert hasattr(pystk2.Action(), "look_back"); print("STK Agent instalado; look_back disponible")'], check=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise SystemExit(2)
