# Native extension

The bundled PySuperTuxKart2 0.7.4+lookback.1 extends upstream commit `dd70f6823f248ae1df2ce513839a9b2c8c940c39` with optional `Action.look_back`, native control readback, and `Race.get_camera_mode(index)`. Camera direction is updated before rendering, separately for each externally controlled kart. Original seven-argument actions and older action pickles remain accepted.

Run `python install.py` from the package root. No compiler is needed to install the included wheels.

| Build | Python | Validation |
|---|---|---|
| Windows x86-64 | CPython 3.11 | Cross compiled; PE imports checked. Native Windows execution and graphics still require the doctor check on Windows. |
| Linux x86-64, glibc 2.34+ | CPython 3.11 | Native integration: camera/RGB, independent views, reset, pickup and object use. |

Windows runtime DLLs are bundled alongside the extension. The installer checks wheel hashes in `wheels/SHA256.json`. The native wheels support Python 3.11; plain `pip install -e .` alone can retain the upstream engine without the new control.

Modified engine source, its bundled libraries, licenses and original build instructions are included in `source/pysupertuxkart2-0.7.4+lookback.1.tar.gz`. The engine is GPL-3.0-or-later. Windows runtime libraries originate from SuperTuxKart dependencies and LLVM-MinGW 20260616. Their original projects retain their respective licenses.

For a source rebuild, follow the engine's `INSTALL.md` for native dependencies, then build its wheel using `python -m build --wheel`. `build_wheel.py` packages an already compiled extension and optional DLL directories. Linux distribution wheels must also be processed with `auditwheel repair` on a compatible build toolchain. Disable ASTC and shaderc when using a newer dependency bundle with this pinned engine; the included builds use OpenGL.
