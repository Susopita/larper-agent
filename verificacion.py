import argparse
from collections.abc import Mapping
import importlib.util
import json
import math
import numbers
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile


LIMITE_MIB = 5120
ANCHO = 640
ALTO = 360
CONTROLES = {"steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue"}


def guardar_json(path, datos):
    temporal = path.with_suffix(".tmp")
    temporal.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    temporal.replace(path)


def ruta_interna(raiz, valor, nombre):
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{nombre} debe contener una ruta relativa.")
    normal = valor.replace("\\", "/")
    if PureWindowsPath(valor).drive or PurePosixPath(normal).is_absolute():
        raise ValueError(f"{nombre} debe ser una ruta relativa dentro de la entrega.")
    destino = (raiz / normal).resolve()
    if not destino.is_relative_to(raiz.resolve()):
        raise ValueError(f"{nombre} apunta fuera de la entrega.")
    return destino


def extraer_entrega(archivo, destino):
    with zipfile.ZipFile(archivo) as paquete:
        entradas = []
        nombres = set()
        for info in paquete.infolist():
            nombre = info.filename.replace("\\", "/")
            partes = PurePosixPath(nombre).parts
            if not partes or partes[0] == "__MACOSX" or partes[-1] == ".DS_Store":
                continue
            if PureWindowsPath(nombre).drive or nombre.startswith("/") or ".." in partes:
                raise ValueError(f"Ruta inválida dentro del ZIP: {info.filename}")
            modo = info.external_attr >> 16
            if stat.S_ISLNK(modo) or (stat.S_IFMT(modo) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError(f"El ZIP contiene un enlace o archivo especial: {info.filename}")
            normal = str(PurePosixPath(nombre))
            clave = normal.casefold()
            if clave in nombres:
                raise ValueError(f"Ruta duplicada dentro del ZIP: {info.filename}")
            nombres.add(clave)
            entradas.append((info, partes))
        archivos = [(info, partes) for info, partes in entradas if not info.is_dir()]
        carpetas = {partes[0] for _, partes in archivos}
        if len(carpetas) != 1 or any(len(partes) < 2 for _, partes in archivos):
            raise ValueError("El ZIP debe contener una única carpeta nombre_grupo/ con la entrega dentro.")
        total = sum(info.file_size for info, _ in archivos)
        if total + 1024 * 1024 > shutil.disk_usage(destino).free:
            raise ValueError("No hay espacio suficiente para extraer la entrega.")
        for info, partes in entradas:
            ruta = destino.joinpath(*partes)
            if info.is_dir():
                ruta.mkdir(parents=True, exist_ok=True)
            else:
                ruta.parent.mkdir(parents=True, exist_ok=True)
                with paquete.open(info) as origen, ruta.open("wb") as salida:
                    shutil.copyfileobj(origen, salida)
    raiz = destino / next(iter(carpetas))
    manifest = raiz / "agent.json"
    if not manifest.is_file():
        raise ValueError("Falta nombre_grupo/agent.json en el ZIP.")
    datos = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(datos, dict):
        raise ValueError("agent.json debe contener un objeto JSON.")
    if not isinstance(datos.get("name"), str) or not datos["name"].strip():
        raise ValueError("Falta un name válido en agent.json.")
    entrada = ruta_interna(raiz, datos.get("entry"), "entry")
    if not entrada.is_file() or entrada.suffix.lower() != ".py":
        raise ValueError("entry debe identificar un archivo .py existente dentro de la entrega.")
    clase = datos.get("class", "Agent")
    if not isinstance(clase, str) or not clase.isidentifier():
        raise ValueError("class debe ser el nombre de la clase del agente.")
    config = datos.get("config")
    if not isinstance(config, dict):
        raise ValueError("Falta el objeto config en agent.json.")
    pesos = ruta_interna(raiz, config.get("checkpoint"), "config.checkpoint")
    if not pesos.exists() or (pesos.is_file() and pesos.stat().st_size == 0):
        raise ValueError("config.checkpoint no apunta a pesos existentes y no vacíos.")
    if pesos.is_dir() and not any(p.is_file() and p.stat().st_size for p in pesos.rglob("*")):
        raise ValueError("La carpeta indicada por config.checkpoint no contiene pesos.")
    if not (raiz / "requirements.txt").is_file():
        raise ValueError("Falta requirements.txt; puede estar vacío si no hay dependencias adicionales.")
    return raiz, datos, entrada, pesos


def comprobar_dependencias(raiz):
    from importlib.metadata import PackageNotFoundError, version
    try:
        from packaging.requirements import Requirement
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement
    visitados = set()
    errores = []

    def leer(path):
        if path in visitados:
            return
        visitados.add(path)
        contenido = path.read_text(encoding="utf-8-sig").replace("\\\n", " ")
        for linea in contenido.splitlines():
            linea = linea.split(" #", 1)[0].strip()
            if not linea or linea.startswith("#"):
                continue
            if linea.startswith(("-r ", "--requirement ", "-c ", "--constraint ")):
                otro = ruta_interna(raiz, str((path.parent / linea.split(maxsplit=1)[1]).relative_to(raiz)), "requirements")
                leer(otro)
                continue
            if linea.startswith(("--index-url", "--extra-index-url", "--find-links", "--trusted-host", "--only-binary", "--prefer-binary", "--no-index")):
                continue
            req = Requirement(linea)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                instalada = version(req.name)
            except PackageNotFoundError:
                errores.append(f"falta {req.name}")
                continue
            if req.specifier and not req.specifier.contains(instalada, prereleases=True):
                errores.append(f"{req.name}: instalada {instalada}, requerida {req.specifier}")
    leer(raiz / "requirements.txt")
    if errores:
        raise ValueError("Dependencias incompatibles en este entorno: " + "; ".join(errores) + ". Instala requirements.txt y vuelve a ejecutar.")


def validar_accion(valor):
    if not isinstance(valor, Mapping) and callable(getattr(valor, "as_dict", None)):
        valor = valor.as_dict()
    if not isinstance(valor, Mapping) or not CONTROLES.issubset(valor) or set(valor) - CONTROLES - {"look_back"}:
        raise ValueError("act(rgb) debe devolver Action o un diccionario con los siete controles del template.")
    for nombre, minimo, maximo in (("steer", -1, 1), ("acceleration", 0, 1)):
        numero = valor[nombre]
        if isinstance(numero, (bool,)) or not isinstance(numero, numbers.Real):
            raise ValueError(f"La acción {nombre} debe ser un escalar real.")
        if not math.isfinite(float(numero)) or not minimo <= numero <= maximo:
            raise ValueError(f"La acción {nombre} está fuera de [{minimo}, {maximo}].")
    import numpy as np
    for nombre in set(valor) - {"steer", "acceleration"}:
        numero = valor[nombre]
        if not isinstance(numero, (bool, np.bool_, numbers.Integral)) or int(numero) not in (0, 1):
            raise ValueError(f"La acción {nombre} debe ser bool o entero 0/1.")


def contadores_torch(informe):
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        informe["torch_allocated"] = max(informe.get("torch_allocated", 0), torch.cuda.max_memory_allocated())
        informe["torch_reserved"] = max(informe.get("torch_reserved", 0), torch.cuda.max_memory_reserved())


def comprobar_modelos_cuda(agente):
    torch = sys.modules.get("torch")
    if torch is None:
        return
    vistos = set()
    pendientes = [(agente, 0)]
    cpu = cuda = 0
    while pendientes:
        objeto, profundidad = pendientes.pop()
        if id(objeto) in vistos or profundidad > 5:
            continue
        vistos.add(id(objeto))
        if isinstance(objeto, torch.nn.Module):
            for tensor in list(objeto.parameters()) + list(objeto.buffers()):
                if tensor.device.type == "cuda":
                    cuda += tensor.numel()
                elif tensor.device.type == "cpu":
                    cpu += tensor.numel()
        elif isinstance(objeto, dict):
            pendientes.extend((v, profundidad + 1) for v in objeto.values())
        elif isinstance(objeto, (list, tuple)):
            pendientes.extend((v, profundidad + 1) for v in objeto)
        elif profundidad == 0:
            pendientes.extend((v, profundidad + 1) for v in getattr(objeto, "__dict__", {}).values())
    if cpu and not cuda:
        raise ValueError('Los módulos de PyTorch encontrados están en CPU. Utiliza config["device"] para cargar el modelo en CUDA.')


def imagenes_prueba(carpeta):
    import numpy as np
    if carpeta:
        from PIL import Image
        rutas = sorted(p for p in Path(carpeta).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
        if not rutas:
            raise ValueError("La carpeta de imágenes no contiene PNG, JPG o BMP.")
        for path in rutas:
            with Image.open(path) as imagen:
                yield np.asarray(imagen.convert("RGB").resize((ANCHO, ALTO))).copy()
        return
    rng = np.random.default_rng(42)
    yield np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    yield np.full((ALTO, ANCHO, 3), 255, dtype=np.uint8)
    for _ in range(6):
        yield rng.integers(0, 256, size=(ALTO, ANCHO, 3), dtype=np.uint8)


def ejecutar_agente(plan_path):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    informe = {"ok": False, "calls": 0, "torch_allocated": 0, "torch_reserved": 0}
    agente = None
    if sys.stdin.readline().strip() != "INICIAR":
        return 2
    try:
        raiz = Path(plan["root"])
        os.chdir(raiz)
        comprobar_dependencias(raiz)
        entrada = Path(plan["entry"])
        sys.path.insert(0, str(entrada.parent))
        spec = importlib.util.spec_from_file_location("agent_impl", entrada)
        modulo = importlib.util.module_from_spec(spec)
        sys.modules["agent_impl"] = modulo
        spec.loader.exec_module(modulo)
        config = dict(plan["manifest"]["config"])
        config["checkpoint"] = plan["checkpoint"]
        config["device"] = "cuda"
        agente = getattr(modulo, plan["manifest"].get("class", "Agent"))(config)
        if not callable(getattr(agente, "reset", None)) or not callable(getattr(agente, "act", None)):
            raise ValueError("El agente debe implementar reset() y act(rgb).")
        contadores_torch(informe)
        imagenes = list(imagenes_prueba(plan["images"]))
        for _ in range(2):
            agente.reset()
            contadores_torch(informe)
            for paso in range(plan["steps"]):
                validar_accion(agente.act(imagenes[paso % len(imagenes)].copy()))
                informe["calls"] += 1
                contadores_torch(informe)
                if informe["torch_reserved"] > LIMITE_MIB * 1024**2:
                    raise ValueError("El pico de memoria reservado por PyTorch supera el límite de VRAM.")
        comprobar_modelos_cuda(agente)
        informe["ok"] = True
    except BaseException as error:
        informe["error"] = f"{type(error).__name__}: {error}"
    finally:
        if agente is not None and callable(getattr(agente, "close", None)):
            try:
                agente.close()
            except BaseException as error:
                informe["ok"] = False
                informe["error"] = f"close(): {type(error).__name__}: {error}"
        try:
            contadores_torch(informe)
        except BaseException:
            pass
        guardar_json(Path(plan["result"]), informe)
    sys.stdin.readline()
    return 0 if informe["ok"] else 1


class MonitorGPU:
    def __init__(self, seleccion):
        try:
            import pynvml
            import psutil
        except ImportError as error:
            raise RuntimeError("Instala las dependencias del comprobador: python -m pip install numpy packaging psutil nvidia-ml-py") from error
        self.nvml, self.psutil = pynvml, psutil
        pynvml.nvmlInit()
        if seleccion is None:
            seleccion = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        if str(seleccion).startswith(("GPU-", "MIG-")):
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(str(seleccion))
        else:
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(int(seleccion))
        uuid = pynvml.nvmlDeviceGetUUID(self.handle)
        self.uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
        self.pids = set()
        self.peak = 0
        self.observado = False

    def medir(self, pid):
        self.pids.add(pid)
        try:
            self.pids.update(p.pid for p in self.psutil.Process(pid).children(recursive=True))
        except self.psutil.NoSuchProcess:
            pass
        procesos = {}
        for consulta in (self.nvml.nvmlDeviceGetComputeRunningProcesses, self.nvml.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                filas = consulta(self.handle)
            except self.nvml.NVMLError_NotSupported:
                continue
            for fila in filas:
                if fila.pid not in self.pids:
                    continue
                memoria = fila.usedGpuMemory
                if memoria is None or memoria == getattr(self.nvml, "NVML_VALUE_NOT_AVAILABLE", 2**64 - 1):
                    raise RuntimeError("El controlador no permite medir la VRAM por proceso. En Windows con WDDM puede ocurrir; realiza la comprobación en Linux con NVIDIA.")
                procesos[fila.pid] = max(procesos.get(fila.pid, 0), memoria)
                self.observado = True
        actual = sum(procesos.values())
        self.peak = max(self.peak, actual)
        return actual

    def cerrar(self):
        self.nvml.nvmlShutdown()


def detener(proceso, monitor):
    if proceso is None:
        return
    descendientes = []
    try:
        descendientes = monitor.psutil.Process(proceso.pid).children(recursive=True)
    except monitor.psutil.NoSuchProcess:
        pass
    for child in descendientes:
        try:
            child.kill()
        except monitor.psutil.NoSuchProcess:
            pass
    if proceso.poll() is None:
        proceso.kill()
    proceso.wait(timeout=10)
    if proceso.stdin:
        proceso.stdin.close()


def localizar_zip(argumento):
    carpeta = Path(__file__).resolve().parent
    if argumento:
        path = Path(argumento).expanduser()
        if not path.is_absolute():
            path = carpeta / path
        if not path.is_file() or path.suffix.lower() != ".zip":
            raise ValueError("Indica un archivo ZIP existente junto al comprobador, o una ruta absoluta.")
        return path.resolve()
    archivos = sorted(p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() == ".zip")
    if len(archivos) != 1:
        raise ValueError("Coloca un único ZIP junto a este .py, o selecciona uno: python verificar_entrega.py nombre_grupo.zip")
    return archivos[0]


def main():
    parser = argparse.ArgumentParser(description="Comprueba una entrega de STK Agent y un máximo de 5 GiB de VRAM por agente.")
    parser.add_argument("zip", nargs="?", help="ZIP junto al .py; se detecta automáticamente si solo hay uno.")
    parser.add_argument("--gpu", help="Índice NVIDIA o UUID de la GPU; por defecto, primera GPU visible.")
    parser.add_argument("--pasos", type=int, default=120, help="Llamadas a act() por episodio; se realizan dos episodios (120 por defecto).")
    parser.add_argument("--timeout", type=float, default=180, help="Tiempo máximo total en segundos (180 por defecto).")
    parser.add_argument("--imagenes", help="Opcional: carpeta con imágenes reales del juego; por defecto usa imágenes sintéticas de 640x360.")
    args = parser.parse_args()
    if args.pasos <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--pasos y --timeout deben ser positivos.")
    monitor = proceso = None
    try:
        archivo = localizar_zip(args.zip)
        with tempfile.TemporaryDirectory(prefix="stk_check_") as temporal:
            temporal = Path(temporal)
            raiz, manifest, entrada, pesos = extraer_entrega(archivo, temporal)
            monitor = MonitorGPU(args.gpu)
            resultado = temporal / "resultado.json"
            plan = {"root": str(raiz), "manifest": manifest, "entry": str(entrada), "checkpoint": str(pesos),
                    "result": str(resultado), "steps": args.pasos,
                    "images": str(Path(args.imagenes).expanduser().resolve()) if args.imagenes else None}
            plan_path = temporal / "plan.json"
            guardar_json(plan_path, plan)
            entorno = os.environ.copy()
            entorno["CUDA_VISIBLE_DEVICES"] = monitor.uuid
            entorno["PYTHONUNBUFFERED"] = "1"
            with (temporal / "agente.log").open("wb") as log:
                proceso = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--_agente", str(plan_path)],
                                           stdin=subprocess.PIPE, stdout=log, stderr=log, env=entorno)
                try:
                    monitor.medir(proceso.pid)
                    proceso.stdin.write(b"INICIAR\n")
                    proceso.stdin.flush()
                    inicio = time.monotonic()
                    while not resultado.exists():
                        monitor.medir(proceso.pid)
                        if monitor.peak > LIMITE_MIB * 1024**2:
                            print(f"NO CUMPLE: VRAM observada {monitor.peak / 1024**2:.1f} MiB; límite {LIMITE_MIB} MiB.")
                            return 1
                        if proceso.poll() is not None:
                            raise RuntimeError(f"El proceso del agente terminó sin completar la prueba (código {proceso.returncode}).")
                        if time.monotonic() - inicio > args.timeout:
                            raise TimeoutError(f"El agente no completó la prueba en {args.timeout:g} segundos. Pico observado: {monitor.peak / 1024**2:.1f} MiB.")
                        time.sleep(0.01)
                    monitor.medir(proceso.pid)
                    informe = json.loads(resultado.read_text(encoding="utf-8"))
                    torch_peak = max(informe.get("torch_allocated", 0), informe.get("torch_reserved", 0))
                    pico = max(monitor.peak, torch_peak) / 1024**2
                    if pico > LIMITE_MIB:
                        print(f"NO CUMPLE: pico observado {pico:.1f} MiB; límite {LIMITE_MIB} MiB.")
                        return 1
                    if not informe.get("ok"):
                        print(f"ERROR: {informe.get('error', 'El agente no completó la prueba.')}")
                        print(f"Pico observado: {pico:.1f} MiB; límite {LIMITE_MIB} MiB.")
                        return 1
                    if not monitor.observado or monitor.peak == 0:
                        raise RuntimeError("No se detectó uso de GPU atribuible al agente. No se puede validar el requisito de CUDA.")
                    print(f"OK: entrega ejecutable; pico observado {pico:.1f} MiB / {LIMITE_MIB} MiB; {informe['calls']} acciones válidas.")
                    print("Prueba con imágenes reales." if args.imagenes else "Prueba con imágenes sintéticas de 640x360; el consumo en una carrera puede variar.")
                    return 0
                finally:
                    detener(proceso, monitor)
                    proceso = None
    except (ValueError, FileNotFoundError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        print(f"ERROR: {error}")
        return 1
    except Exception as error:
        print(f"NO VERIFICABLE: {error}")
        return 2
    finally:
        if proceso is not None and monitor is not None:
            detener(proceso, monitor)
        if monitor is not None:
            monitor.cerrar()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_agente":
        raise SystemExit(ejecutar_agente(sys.argv[2]))
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("CANCELADO")
        raise SystemExit(130)
