from __future__ import annotations
from pathlib import Path
import importlib.metadata
import platform
import time
import numpy as np
from .config import Participant
from .engine import Engine
from .util import atomic_json
from .video import ffmpeg_executable


def package_report():
    packages = {}
    for distribution in ('stk-agent', 'PySuperTuxKart2', 'numpy', 'h5py', 'pygame', 'gymnasium', 'imageio-ffmpeg'):
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = None
    try:
        ffmpeg = ffmpeg_executable()
    except Exception as e:
        ffmpeg = str(e)
    from . import __version__
    return {
        'library_source_version': __version__,
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': packages,
        'ffmpeg': ffmpeg,
        'note': 'Instalación y versiones no equivalen a una prueba de renderizado',
    }


def write_ppm(path, image):
    image = np.asarray(image, np.uint8)
    h, w, _ = image.shape
    with Path(path).open('wb') as f:
        f.write(f'P6\n{w} {h}\n255\n'.encode())
        f.write(image.tobytes())


def probe(settings, output, seconds=8, views=1, show=False):
    """Live integration diagnostic for RGB/cameras only."""
    if not 1 <= views <= min(4, settings.num_karts) or seconds <= 0:
        raise ValueError('views/seconds inválidos')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = package_report()
    ui = None
    result['requested_settings'] = settings.as_dict()
    engine_settings = settings.updated(seed=42) if settings.seed == 'random' else settings
    result['engine_settings'] = engine_settings.as_dict()
    try:
        with Engine(engine_settings) as engine:
            players = [Participant(f'probe_{i}', i, kind='bot') for i in range(views)]
            start = engine.reset(players)
            snap = start['snapshot']
            result['engine'] = start['provenance']
            result['roster'] = start.get('roster', [])
            checks = {p.name: {'rgb_changes': False} for p in players}
            initial = {name: image.copy() for name, image in snap['rgb'].items()}
            if show:
                from .input import HumanUI
                multiple = 1 if views == 1 else 2
                ui = HumanUI(settings.width * multiple, settings.height * multiple, scale=1)
            started = time.perf_counter()
            steps = max(1, int(seconds * settings.tick_hz))
            for _ in range(steps):
                snap = engine.step({}, render=True)
                for name, image in snap['rgb'].items():
                    checks[name]['rgb_changes'] |= bool(np.any(image != initial[name]))
                if ui:
                    from .evaluation import mosaic
                    ui.show(mosaic([snap['rgb'][p.name] for p in players]),
                            'Diagnóstico: comprobar orientación, HUD y cámaras')
                    ui.events()
                    if ui.quit:
                        break
            elapsed = time.perf_counter() - started
            valid = all(c['rgb_changes'] for c in checks.values())
            result.update(
                checks=checks,
                native_steps=snap['frame_id'],
                wall_seconds=elapsed,
                capture_steps_per_second=snap['frame_id'] / elapsed,
                realtime_factor=snap['sim_time'] / elapsed,
                valid=valid,
                valid_scope='RGB stepping + camera assignment',
                measured_workload='RGB+privileged numerical state each step; WITHOUT recorder/video encoder',
                hud_and_camera_assignment='REQUIRES_VISUAL_CONFIRMATION',
            )
            for name, image in snap['rgb'].items():
                write_ppm(output / f'{name}.ppm', image)
    except Exception as e:
        result.update(valid=False, error=f'{type(e).__name__}: {e}')
    finally:
        if ui:
            ui.close()
    atomic_json(output / 'doctor.json', result)
    return result


def probe_look_back(settings, output, show=False):
    from .types import Action
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = settings.updated(seed=42, num_karts=1, player_slot=0, kart='tux')
    result = package_report()
    ui = None
    try:
        with Engine(cfg) as engine:
            result['engine'] = engine.provenance
            if not engine.provenance.get('optional_controls', {}).get('look_back'):
                raise RuntimeError('El motor instalado no admite look_back; ejecuta python install.py desde la carpeta del paquete.')
            snap = engine.reset([Participant('probe', 0)])['snapshot']
            for _ in range(8*cfg.tick_hz):
                snap = engine.step({'probe': Action().as_dict()})
            frames = {'forward': snap}
            for label, action in (('backward', Action(look_back=True)),
                                  ('backward_fire', Action(look_back=True, fire=True)),
                                  ('forward_again', Action())):
                for _ in range(2):
                    snap = engine.step({'probe': action.as_dict()})
                frames[label] = snap
            modes = {key: value.get('camera_modes', {}).get('probe', 'UNKNOWN') for key, value in frames.items()}
            checks = {
                'forward_camera': modes['forward'] == 'NORMAL',
                'rear_camera': modes['backward'] == 'REVERSE',
                'rear_camera_with_fire': modes['backward_fire'] == 'REVERSE',
                'camera_returns_forward': modes['forward_again'] == 'NORMAL',
                'rear_rgb_differs': bool(np.any(frames['forward']['rgb']['probe'] != frames['backward']['rgb']['probe'])),
            }
            result.update(valid=all(checks.values()), checks=checks, camera_modes=modes,
                          valid_scope='Native look_back + fire control combination + actual camera mode and RGB; not successful item use')
            for label, value in frames.items():
                write_ppm(output / f'{label}.ppm', value['rgb']['probe'])
            if show:
                from .input import HumanUI
                ui = HumanUI(cfg.width, cfg.height)
                for label, value in frames.items():
                    ui.show(value['rgb']['probe'], label)
                    end = time.perf_counter() + 1
                    while not ui.quit and time.perf_counter() < end:
                        ui.events()
                        time.sleep(0.01)
    except Exception as e:
        result.update(valid=False, error=f'{type(e).__name__}: {e}')
    finally:
        if ui:
            ui.close()
    atomic_json(output / 'doctor.json', result)
    return result
