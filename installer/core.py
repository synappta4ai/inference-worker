"""Núcleo del instalador del Synapta Worker — headless y testeable.

Diseño (Fase D del plan distribuido, versión sin Inno Setup):

  1. extrae el código del worker (payload zip embebido en el .exe) a
     %LOCALAPPDATA%\\SynaptaWorker\\worker
  2. bajа Python embeddable 3.12 (~11 MB) si la máquina no trae uno ya
     gestionado por nosotros — el cliente NO necesita Python preinstalado
  3. bootstrap de pip (get-pip.py) + torch (índice CUDA si hay NVIDIA,
     CPU si no) + requirements.txt
  4. corre scripts/doctor.py (0 = operable; 1 = bloqueos → falla)
  5. empareja: `pair.py --back … --code NNNNNN --yes` (el código de 6
     dígitos lo pega el usuario desde la app; nada de tokens a mano)
  6. arranca run.py desacoplado (log en worker.log) y ofrece atajo de
     inicio con Windows

Todo con clicks o copiar-pegar: la GUI (app.py) y este CLI comparten la
misma lógica; la GUI solo encola logs y llama estas funciones.

Certificados: los .exe embebidos (PyInstaller y el Python embeddable) no
traen CA store, así que TODA invocación lleva SSL_CERT_FILE/PIP_CERT al
cacert.pem que empaqueta el instalador — pip, get-pip, el bridge (HTTPS
contra el back) y las descargas de python.org comparten la misma raíz.
La ruta sale de `cacert_path()`, que sólo devuelve un ARCHIVO `.pem` (una
carpeta no sirve como CA: httpx/ssl la rechazan con "Permission denied").
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import quote

logger = logging.getLogger("synapta.installer")

# ── constantes de red/versión ─────────────────────────────────────
EMBED_VERSION = "3.12.10"
EMBED_URL = (
    f"https://www.python.org/ftp/python/{EMBED_VERSION}/"
    f"python-{EMBED_VERSION}-embed-amd64.zip"
)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# Intel Arc: torch trae XPU nativo (Windows incluido) desde 2.5; Intel IPEX
# está en EOL, así que el wheel oficial es este índice.
TORCH_XPU_INDEX = "https://download.pytorch.org/whl/xpu"

# Índices de wheels CUDA, del más nuevo al más viejo. Blackwell (RTX 50xx,
# sm_120) necesita cu128 o superior: con cu124 torch no ve la GPU. El driver
# instalado decide hasta dónde se puede llegar (compatibilidad minor de CUDA).
CUDA_INDEXES = ((580, "cu130"), (570, "cu128"), (560, "cu126"), (550, "cu124"))

# URL raíz del back (el cliente la pega solo la primera vez; la app la
# muestra en el diálogo de emparejamiento). SIN /api/v1: el bridge agrega
# los paths completos del contrato.
DEFAULT_BACK = os.environ.get("SYNAPTA_BACK", "https://back-dev.synappta.cloud")

# Zip del worker ya publicado (el mismo que ofrece el panel Tu GPU): si el
# antivirus bloquea el payload embebido en el .exe, el instalador lo descarga
# de acá sin pedirle nada al usuario. Se puede overridear con la variable
# SYNAPTA_PAYLOAD_URL o el flag --payload-url (builds de prod apuntan a su
# propio front).
PAYLOAD_URL = os.environ.get(
    "SYNAPTA_PAYLOAD_URL",
    "https://front-dev.synappta.cloud/assets/worker/synapta-worker.zip")

# Nombre del archivo donde se recuerda desde qué front se descargó/instaló el
# worker (para que las actualizaciones sigan yendo al mismo front).
ORIGIN_FILE = "install-origin.json"

# Instalación de desarrollo: ruta del repo desde el que se instaló. El worker
# la lee al arrancar y refresca sus archivos (`sync_code_from_source`), así una
# instalación en LOCALAPPDATA no se queda con el código viejo.
SOURCE_FILE = "install-source.json"


def _read_zone_host_url(path: str) -> str:
    """URL de origen que Windows guarda al bajar un archivo (HostUrl=...).

    El navegador deja un flujo alterno `Zone.Identifier` en el .exe descargado;
    ahí está la URL desde la que se bajó. Sin marca (copia por USB, etc.)
    devuelve "".
    """
    try:
        with open(f"{path}:Zone.Identifier", encoding="utf-8",
                  errors="replace") as fh:
            raw = fh.read()
    except OSError:
        return ""
    for line in raw.splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "hosturl":
            return value.strip()
    return ""


def _origin_of(url: str) -> str:
    """Esquema + host (+ puerto) de una URL, o "" si no es http(s)."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ""
    netloc = parsed.hostname
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return f"{parsed.scheme}://{netloc}"


def detect_download_origin(exe_path: Optional[str] = None) -> str:
    """Origen del front desde el que se descargó este instalador.

    Sólo aplica al .exe congelado de Windows (el que baja el cliente): lee el
    `HostUrl` que deja el navegador. Si el archivo no tiene marca, o no es el
    .exe congelado, devuelve "" y se usa el back por defecto (editable).
    """
    if os.name != "nt":
        return ""
    path = exe_path or (sys.executable if getattr(sys, "frozen", False) else "")
    if not path:
        return ""
    return _origin_of(_read_zone_host_url(path))


def front_config(origin: str, timeout: float = 5.0) -> dict:
    """Config que publica el front en `assets/worker/back.json`.

    Trae `back_url` (este despliegue) y, si se buildió con HF_TOKEN, el
    `hf_token` para descargar repos con licencia. Sin red o sin archivo
    devuelve {}. Nunca lanza.
    """
    origin = (origin or "").rstrip("/")
    if not origin:
        return {}
    url = f"{origin}/assets/worker/back.json"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout,
                                    context=_tls_context()) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001 — front sin back.json o sin red
        logger.debug("no pude leer la config de %s: %s", url, exc)
        return {}
    return data if isinstance(data, dict) else {}


def detect_back_from_origin(origin: Optional[str] = None,
                            timeout: float = 5.0) -> str:
    """Back que publica ese front en `assets/worker/back.json`.

    El build del front escribe su API_URL convertida a URL del back; así el
    worker descargado desde cualquier ambiente (dev, ivan, prod) queda
    apuntando a su back sin recompilar un instalador por ambiente. El valor
    detectado sólo PRE-CARGA el campo editable de la GUI.
    """
    origin = origin if origin is not None else detect_download_origin()
    data = front_config(origin, timeout)
    back = data.get("back_url") if isinstance(data, dict) else ""
    if not isinstance(back, str):
        return ""
    back = normalize_back_url(back)
    if not back.startswith(("http://", "https://")):
        return ""
    return back


def hf_token_path() -> Path:
    """Archivo donde huggingface_hub lee el token (HF_TOKEN_PATH o perfil)."""
    explicit = os.environ.get("HF_TOKEN_PATH", "").strip()
    if explicit:
        return Path(explicit)
    return Path.home() / ".cache" / "huggingface" / "token"


def write_hf_token(token: str, path: Optional[Path] = None) -> bool:
    """Deja el token de Hugging Face donde huggingface_hub lo lee.

    No pisa un token existente: si la máquina ya tiene uno, se respeta. Ese
    archivo es de usuario, así que sirve a cualquier ambiente (dev, ivan,
    prod) y el worker lo lee en cada descarga. Nunca se loguea el valor.
    """
    token = (token or "").strip()
    if len(token) < 20 or any(ch.isspace() for ch in token):
        return False
    target = path or hf_token_path()
    try:
        if target.is_file() and target.read_text(encoding="utf-8").strip():
            logger.info("token de Hugging Face ya presente en %s", target)
            return False
    except OSError:
        pass
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(token + "\n", encoding="utf-8")
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    except OSError as exc:
        logger.warning("no pude guardar el token de Hugging Face: %s", exc)
        return False
    logger.info("token de Hugging Face configurado para descargas con licencia ✓")
    return True


def ensure_worker_token(origin: Optional[str] = None,
                        workdir: Optional[Path] = None,
                        timeout: float = 5.0) -> bool:
    """Guarda el token que publica el front de origen (o el del entorno).

    Se llama al instalar y al actualizar. Orden: config del front de donde
    se bajó el worker, después SYNAPTA_HF_TOKEN/HF_TOKEN del proceso. Si ya
    hay un token guardado, no se toca.
    """
    origin = (origin or detect_download_origin()
              or _read_install_origin(workdir))
    data = front_config(origin, timeout) if origin else {}
    token = data.get("hf_token") if isinstance(data, dict) else ""
    if not isinstance(token, str) or not token.strip():
        token = (os.environ.get("SYNAPTA_HF_TOKEN")
                 or os.environ.get("HF_TOKEN") or "")
    return write_hf_token(token)


def remember_install_origin(origin: str,
                            workdir: Optional[Path] = None) -> None:
    """Guarda el origen del front para que el updater use el mismo zip."""
    origin = _origin_of(origin)
    if not origin:
        return
    try:
        wd = (workdir or default_dir())
        wd.mkdir(parents=True, exist_ok=True)
        (wd / ORIGIN_FILE).write_text(
            json.dumps({"origin": origin}), encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 — sólo afecta al auto-update
        logger.debug("no pude guardar el origen de instalación: %s", exc)


def _read_install_origin(workdir: Optional[Path] = None) -> str:
    try:
        path = (workdir or default_dir()) / ORIGIN_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    origin = str(data.get("origin") or "") if isinstance(data, dict) else ""
    return _origin_of(origin)


def repo_root() -> Optional[Path]:
    """Carpeta del repo cuando este código corre desde el árbol (no frozen).

    Un instalador congelado (.exe) no tiene repo: sus archivos llegan en el
    payload zip y se actualizan con el zip publicado.
    """
    if getattr(sys, "frozen", False):
        return None
    root = Path(__file__).resolve().parent.parent
    return root if (root / "run.py").is_file() else None


def remember_install_source(root: Optional[Path] = None,
                            workdir: Optional[Path] = None) -> None:
    """Guarda que esta instalación salió del repo `root`.

    Con ese dato, `run.py` copia los archivos del repo en cada arranque y la
    instalación de desarrollo nunca queda desfasada.
    """
    root = root or repo_root()
    if root is None:
        return
    try:
        wd = workdir or default_dir()
        wd.mkdir(parents=True, exist_ok=True)
        (wd / SOURCE_FILE).write_text(
            json.dumps({"repo": str(Path(root).expanduser().resolve())}),
            encoding="utf-8")
        logger.debug("origen del código guardado: %s", root)
    except OSError as exc:  # noqa: BLE001 — sólo afecta al sync de arranque
        logger.debug("no pude guardar el repo de origen: %s", exc)


def _read_install_source(workdir: Optional[Path] = None) -> Optional[Path]:
    """Repo recordado en esa instalación, o None si no es de desarrollo."""
    try:
        path = (workdir or default_dir()) / SOURCE_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    repo = str(data.get("repo") or "") if isinstance(data, dict) else ""
    if not repo:
        return None
    root = Path(repo).expanduser()
    return root if (root / "run.py").is_file() else None


def _payload_files(root: Path):
    """(archivo, ruta relativa) del código, con los mismos filtros del zip."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fn in filenames:
            if fn in EXCLUDE_FILES or any(fn.endswith(e) for e in EXCLUDE_EXTS):
                continue
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            if rel in EXCLUDE_PATHS:
                continue
            yield full, rel


def sync_code_from_source(workdir: Optional[Path] = None) -> int:
    """Copia sobre la instalación los archivos del repo que cambiaron.

    Devuelve cuántos archivos copió. Sin repo recordado no hace nada: el worker
    del cliente se actualiza con el zip publicado (POST /worker/update). Nunca
    lanza por un archivo ilegible; sólo avisa y sigue con el resto.
    """
    source = _read_install_source(workdir)
    if source is None:
        return 0
    target = worker_dir(workdir or default_dir())
    if not target.is_dir():
        return 0
    copied = 0
    for src, rel in _payload_files(source):
        dst = target / rel
        try:
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except OSError as exc:  # noqa: BLE001 — un archivo no frena el arranque
            logger.warning("no pude copiar %s: %s", rel, exc)
    if copied:
        logger.info("código sincronizado desde %s (%d archivos)", source, copied)
    return copied


def payload_url_default(workdir: Optional[Path] = None) -> str:
    """Zip publicado en el front de origen (si se conoce) o el de PAYLOAD_URL."""
    origin = detect_download_origin() or _read_install_origin(workdir)
    if origin:
        return f"{origin}/assets/worker/synapta-worker.zip"
    return PAYLOAD_URL

# Archivos que todo payload válido trae: si el zip descargado no los tiene,
# no es el worker (proxy cautivo, html de error, …) y se rechaza.
PAYLOAD_REQUIRED = ("run.py", "pair.py", "requirements.txt")

GRPC_PORT = 50051

# ── payload ───────────────────────────────────────────────────────
# `installer/` SÍ va en el payload: `scripts/update_worker.py` (el que usa
# POST /worker/update) hace `from core import ...`, y cuando la carpeta no
# estaba en el zip el auto-update del worker moría con ImportError. Son ~40 KB
# de stdlib; no arrastra dependencias al cliente.
EXCLUDE_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv",
    "dist", "build", "outputs", "models", ".cache", ".angular",
    "node_modules", "huggingface", "checkpoints", "temp",
    "tests",
}
EXCLUDE_EXTS = {".log", ".pyc", ".pyo", ".safetensors", ".ckpt", ".pth",
                ".pt", ".bin", ".onnx", ".gguf"}
EXCLUDE_FILES = {".env", ".env.local", "worker-err.log"}
# Archivos con estado de ESTA máquina: copiarlos desde el repo rompería el
# emparejamiento del worker instalado. La ruta es relativa a la raíz.
EXCLUDE_PATHS = {"bridge/config.json"}


def build_payload(repo_root: Path, dest: Path) -> int:
    """Zip del código del worker (sin basura) → dest. Devuelve #archivos."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            for fn in filenames:
                if fn in EXCLUDE_FILES or any(fn.endswith(e) for e in EXCLUDE_EXTS):
                    continue
                full = Path(dirpath) / fn
                rel = full.relative_to(repo_root).as_posix()
                zf.write(full, rel)
                count += 1
    logger.info("payload: %d archivos → %s", count, dest)
    return count


def payload_zip(path: Optional[Path]) -> Optional[Path]:
    """El `.zip` real detrás de una ruta, o None si no hay ninguno.

    Mismo caso que `pem_file`: PyInstaller guarda `--add-data <zip>;_payload.zip`
    como una CARPETA llamada `_payload.zip` con el zip adentro. Ahí
    `Path.exists()` daba true apuntando a un DIRECTORIO, y `extract_payload`
    moría con `IsADirectoryError`; el fallback lo tapaba bajando el zip de
    `PAYLOAD_URL`, así que el payload embebido no se usaba nunca y sin red el
    Paso 1 fallaba. Por eso sólo se acepta un archivo (o el zip dentro de la
    carpeta, que es el mismo payload).
    """
    if path is None:
        return None
    if path.is_file():
        return path
    if path.is_dir():
        for candidate in sorted(path.glob("*.zip")):
            if candidate.is_file():
                return candidate
    return None


def payload_source(explicit: Optional[Path] = None) -> Path:
    """Zip del payload: --payload, el embebido en el .exe, o el del repo."""
    if explicit is not None:
        return explicit
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = payload_zip(Path(meipass) / "_payload.zip")
        if bundled is None:
            # Congelado y sin payload: armar "desde el repo" acá zippearía el
            # bundle entero (DLLs incluidos) como si fuera código del worker.
            # OSError para que el instalador caiga al zip publicado.
            raise OSError(f"el paquete no trae su payload embebido en {meipass}")
        return bundled
    # desde el repo: lo generamos al vuelo en un tmp
    import tempfile
    tmp = Path(tempfile.gettempdir()) / "synapta-worker-payload.zip"
    build_payload(Path(__file__).resolve().parent.parent, tmp)
    return tmp


def extract_payload(zip_path: Path, target: Path, retries: int = 6) -> None:
    """Extrae el payload con reintentos ante bloqueos de antivirus.

    El .exe onefile de PyInstaller extrae `_payload.zip` a un temporal
    (`_MEI…`) y Defender suele bloquearlo unos segundos para escanearlo:
    sin reintentos el Paso 1 moría con `[Errno 13] Permission denied`.
    """
    target.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(target)
            logger.info("código extraído en %s", target)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise RuntimeError(
                    f"permiso denegado leyendo {zip_path}: el antivirus está "
                    "bloqueando el instalador. Pausá la protección en tiempo "
                    "real un momento y reintentá") from None
            logger.warning("instalador bloqueado (antivirus?), reintento %d/%d…",
                           attempt + 1, retries)
            time.sleep(3)


# ── paths locales ─────────────────────────────────────────────────
def default_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "SynaptaWorker"


def python_path(workdir: Path) -> Path:
    exe = "python.exe" if os.name == "nt" else "python"
    return workdir / "python" / exe


def worker_dir(workdir: Path) -> Path:
    return workdir / "worker"


def pem_file(path: Optional[Path]) -> Optional[Path]:
    """El `.pem` real detrás de una ruta, o None si no hay ninguno.

    PyInstaller puede extraer `--add-data <cacert.pem>;_cacert.pem` como una
    CARPETA llamada `_cacert.pem` con el `.pem` adentro. Aceptar eso como CA
    (basta `Path.exists()`) rompe en dos lugares: `ssl.create_default_context
    (cafile=<carpeta>)` falla con "PermissionError: [Errno 13] Permission
    denied", y el worker hereda ese SSL_CERT_FILE y mata TODAS las descargas
    de modelos (httpx abre el CA a mano). Por eso sólo se acepta un archivo.
    """
    if path is None:
        return None
    if path.is_file():
        return path
    if path.is_dir():
        for candidate in sorted(path.glob("*.pem")):
            if candidate.is_file():
                return candidate
    return None


def cacert_path() -> Optional[Path]:
    """cacert.pem: el archivo embebido en el .exe, o el de certifi."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = pem_file(Path(meipass) / "_cacert.pem")
        if bundled is not None:
            return bundled
    try:
        import certifi
    except Exception:  # noqa: BLE001 — sin certifi seguimos sin TLS verificado
        return None
    return pem_file(Path(certifi.where()))


def net_env(extra: Optional[dict] = None) -> dict:
    """Env para todo subprocess con red: CA + utf8 + pip sin ruido."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cert = cacert_path()
    if cert is not None:
        env["SSL_CERT_FILE"] = str(cert)
        env["PIP_CERT"] = str(cert)
    if extra:
        env.update(extra)
    return env


# ── utilidades ────────────────────────────────────────────────────
def download(url: str, dest: Path, timeout: float = 60.0,
             retries: int = 3) -> Path:
    """Baja un archivo con reintentos (el antivirus también traba acá)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = _tls_context()
    logger.info("bajando %s …", url)
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "SynaptaWorker-Setup"})
            with urllib.request.urlopen(req, timeout=timeout,
                                        context=ctx) as resp, \
                    open(dest, "wb") as out:
                shutil.copyfileobj(resp, out)
            logger.info("  → %s (%d KB)", dest.name,
                        dest.stat().st_size // 1024)
            return dest
        except Exception as exc:  # noqa: BLE001 — todo fallo baja al reintento
            last = exc
            logger.warning("descarga interrumpida (%s), reintento %d/%d…",
                           exc, attempt + 1, retries)
            time.sleep(2)
    raise RuntimeError(f"no pude descargar {url} ({last}): revisá tu conexión "
                       "y pausá el antivirus un momento") from None


def _unzip_retry(zip_path: Path, target: Path, what: str,
                 retries: int = 6) -> None:
    """Extrae con reintentos: el AV traba los zips recién escritos."""
    for attempt in range(retries):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(target)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise RuntimeError(
                    f"permiso denegado con {what} ({zip_path}): el antivirus "
                    "o un worker viejo en ejecución lo está bloqueando. "
                    "Pausá la protección en tiempo real y reintentá") from None
            logger.warning("%s bloqueado (antivirus?), reintento %d/%d…",
                           what, attempt + 1, retries)
            time.sleep(3)


def run_capture(cmd: list, cwd: Optional[Path] = None, env: Optional[dict] = None,
                timeout: Optional[float] = None) -> tuple:
    """Corre un comando y devuelve (rc, líneas de salida).

    La salida se loguea igual que en `run()`, pero además vuelve al caller
    para clasificar el error (el pairing necesita el motivo real, no solo
    el código de salida).
    """
    logger.info("$ %s", " ".join(str(c) for c in cmd))
    try:
        proc = subprocess.run(
            [str(c) for c in cmd], cwd=str(cwd) if cwd else None,
            env=env or net_env(), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.warning("  (timeout de %.0f s)", timeout or 0)
        return 124, [f"se agotó el tiempo de espera ({timeout:.0f} s)"]
    lines: list = []
    for stream in (proc.stdout, proc.stderr):
        if stream:
            for line in stream.splitlines():
                if line.strip():
                    logger.info("  %s", line)
                    lines.append(line.strip())
    return proc.returncode, lines


def run(cmd: list, cwd: Optional[Path] = None, env: Optional[dict] = None,
        timeout: Optional[float] = None) -> int:
    """Corre un comando logueando su salida línea a línea."""
    rc, _ = run_capture(cmd, cwd=cwd, env=env, timeout=timeout)
    return rc


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def video_controllers() -> list:
    """Nombres de las GPUs visibles (WMI en Windows; [] si no se puede)."""
    if os.name != "nt":
        return []
    rc, lines = run_capture(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_VideoController).Name"],
        timeout=60,
    )
    if rc != 0:
        return []
    return [line.strip() for line in lines if line.strip()]


def has_intel_xpu() -> bool:
    """true si hay una Intel Arc / Iris Xe, que torch maneja como XPU.

    Las Intel UHD viejas no soportan XPU: se quedan en CPU, que es lo que el
    worker elige solo cuando `torch.xpu.is_available()` da false.
    """
    for nombre in video_controllers():
        low = nombre.lower()
        if "intel" not in low:
            continue
        if "arc" in low or "iris xe" in low or "iris(r) xe" in low:
            return True
    return False


def index_torch_version(py: Path, workdir: Path, index: str) -> str:
    """Versión de torch que ofrece el índice (cu130, xpu, …), o ""."""
    rc, lines = run_capture(
        [py, "-m", "pip", "index", "versions", "torch",
         "--index-url", f"https://download.pytorch.org/whl/{index}"],
        cwd=workdir, timeout=180)
    if rc != 0:
        return ""
    for line in lines:
        text = line.strip()
        if text.lower().startswith("torch ("):
            return text[text.find("(") + 1:text.find(")")].strip()
    return ""


def install_torch_xpu(py: Path, workdir: Path) -> str:
    """Instala el build XPU de torch (Intel Arc) y verifica que vea la GPU.

    Se instala la versión exacta del índice con --force-reinstall: `--upgrade`
    no cambia un 2.15.0+cpu ya presente (pip lo ve como "satisfecho").
    """
    version = index_torch_version(py, workdir, "xpu")
    if not version:
        raise RuntimeError(
            "el índice XPU de PyTorch no ofrece torch para este Python: "
            "actualizá el Python del instalador o usá una GPU NVIDIA")
    logger.info("instalando torch %s (Intel XPU) …", version)
    rc = run([py, "-m", "pip", "install", "--no-warn-script-location",
              "--force-reinstall", f"torch=={version}",
              "--index-url", TORCH_XPU_INDEX,
              "--extra-index-url", "https://pypi.org/simple"],
             cwd=workdir, timeout=None)
    if rc != 0:
        raise RuntimeError(
            "falló la instalación del torch XPU (Intel Arc): revisá la "
            "conexión y reintentá")
    installed = torch_version(py, workdir) or version
    rc, lines = run_capture(
        [py, "-c", "import torch; print(torch.xpu.is_available())"],
        cwd=workdir, timeout=120)
    salida = (lines[-1].strip() if lines else "")
    if rc != 0 or salida not in ("True", "False") or salida == "False":
        raise RuntimeError(
            f"torch {installed} quedó instalado pero no ve la GPU Intel "
            "(torch.xpu.is_available() = False): instalá el driver de Intel "
            "Arc más nuevo desde intel.com y reintentá")
    logger.info("torch %s (XPU) instalado ✓", installed)
    return installed


def driver_version() -> Optional[float]:
    """Versión del driver NVIDIA como número (616.87), o None si no se sabe."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (out.stdout or "").splitlines():
        parts = line.strip().split(".")
        if not parts or not parts[0].isdigit():
            continue
        try:
            return float(f"{parts[0]}.{parts[1] if len(parts) > 1 else 0}")
        except ValueError:
            continue
    return None


def cuda_indexes() -> list:
    """Índices CUDA usables con el driver actual (el más nuevo primero)."""
    driver = driver_version()
    if driver is None:
        # Sin dato del driver, se prueban los tres más nuevos: pip falla rápido
        # con el que el driver no soporte y se pasa al siguiente.
        return [name for _min, name in CUDA_INDEXES[:3]]
    return [name for minimo, name in CUDA_INDEXES if driver >= minimo]


def torch_version(py: Path, workdir: Path) -> Optional[str]:
    """Versión de torch instalada en ese intérprete, o None si no importa."""
    rc, lines = run_capture(
        [py, "-c", "import torch; print(torch.__version__)"], cwd=workdir)
    if rc != 0 or not lines:
        return None
    return lines[-1].strip()


def port_open(port: int = GRPC_PORT, host: str = "127.0.0.1",
              timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ── python embeddable ─────────────────────────────────────────────
def _patch_pth(pth: Path, extra: Optional[Iterable[Path]] = None) -> None:
    """Habilita `import site` y agrega rutas fijas al python embeddable.

    El embeddable NO arma sys.path con el directorio del script ni con
    PYTHONPATH (solo lo que lista el ._pth): sin la línea del directorio
    del worker, `pair.py`/`run.py` revientan con `No module named
    'bridge'`. Idempotente.
    """
    lines = [ln.strip() for ln in pth.read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    # 1) import site (venía comentado)
    if "#import site" in lines:
        lines = ["import site" if ln == "#import site" else ln
                 for ln in lines]
    elif "import site" not in lines:
        lines.append("import site")
    # 2) rutas extra, antes de `import site` (convención del formato)
    site_at = lines.index("import site")
    for path in extra or ():
        resolved = str(Path(path).resolve())
        if resolved not in lines:
            lines.insert(site_at, resolved)
            site_at += 1
    pth.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("._pth actualizado: import site + worker en sys.path")


def ensure_python(workdir: Path) -> Path:
    """Python embeddable propio bajo workdir/python. Idempotente."""
    py = python_path(workdir)
    pydir = workdir / "python"
    if not py.exists():
        logger.info("preparando Python %s (embeddable) …", EMBED_VERSION)
        zip_path = download(EMBED_URL, workdir / "_python.zip")
        pydir.mkdir(parents=True, exist_ok=True)
        _unzip_retry(zip_path, pydir, "Python embeddable")
        zip_path.unlink(missing_ok=True)

    # El parche corre SIEMPRE: mantiene el ._pth sincronizado aunque el
    # .exe se ejecute de nuevo sobre una instalación existente.
    pth_files = list(pydir.glob("python*._pth"))
    if not pth_files:
        raise RuntimeError(f"python ._pth no encontrado en {pydir}")
    _patch_pth(pth_files[0], extra=[worker_dir(workdir)])

    if not py.exists():
        raise RuntimeError(f"python.exe no quedó en {py}")
    return py


def ensure_pip(py: Path, workdir: Path) -> None:
    """Bootstrap de pip dentro del embeddable (get-pip.py). Idempotente."""
    check = run([py, "-m", "pip", "--version"], cwd=workdir)
    if check == 0:
        return
    get_pip = download(GET_PIP_URL, workdir / "_get-pip.py")
    rc = run([py, get_pip, "--no-warn-script-location"], cwd=workdir,
             timeout=300)
    get_pip.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError("no pude instalar pip (mirá el log arriba)")


# ── dependencias ──────────────────────────────────────────────────
def cuda_torch_version(py: Path, workdir: Path, index: str) -> str:
    """Versión de torch que ofrece ese índice CUDA (ej. 2.14.1+cu130), o ""."""
    rc, lines = run_capture(
        [py, "-m", "pip", "index", "versions", "torch",
         "--index-url", f"https://download.pytorch.org/whl/{index}"],
        cwd=workdir, timeout=180)
    if rc != 0:
        return ""
    for line in lines:
        text = line.strip()
        if text.lower().startswith("torch ("):
            inside = text[text.find("(") + 1:text.find(")")].strip()
            return inside if "+cu" in inside else ""
    return ""


def install_torch(py: Path, workdir: Path) -> tuple:
    """Instala torch desde el índice CUDA que el driver soporte.

    Devuelve (versión, índice). Dos trampas de pip que este código evita:
      * `--upgrade torch` NO cambia un 2.15.0+cpu por un 2.14.1+cu130: pip ve
        2.15.0 como "ya satisfecho" y sale en 0 sin instalar nada. Por eso se
        fija la versión exacta del índice y se usa --force-reinstall.
      * los índices de torch no traen las dependencias (sympy, networkx…): van
        por PyPI con --extra-index-url, mientras el pin exacto impide que pip
        elija el wheel CPU de PyPI.
    """
    current = torch_version(py, workdir) or ""
    indexes = cuda_indexes() or ["cu124"]
    if "+cu" in current:
        logger.info("torch %s ya usa CUDA ✓", current)
        return current, indexes[0]

    errors: list = []
    for name in indexes:
        version = cuda_torch_version(py, workdir, name)
        if not version:
            errors.append(f"{name}: el índice no ofrece torch para este Python")
            continue
        logger.info("instalando torch %s desde %s …", version, name)
        rc = run([py, "-m", "pip", "install", "--no-warn-script-location",
                  "--force-reinstall", f"torch=={version}",
                  "--index-url", f"https://download.pytorch.org/whl/{name}",
                  "--extra-index-url", "https://pypi.org/simple"],
                 cwd=workdir, timeout=None)
        if rc != 0:
            errors.append(f"{name}: pip falló")
            continue
        got = torch_version(py, workdir) or ""
        if "+cu" in got:
            logger.info("torch %s (CUDA) instalado ✓", got)
            return got, name
        errors.append(f"{name}: quedó {got or 'sin torch'}")
    raise RuntimeError(
        "no pude instalar torch con CUDA (" + "; ".join(errors) + "): "
        "actualizá el driver NVIDIA desde nvidia.com y volvé a ejecutar el "
        "instalador")


def install_deps(py: Path, workdir: Path) -> None:
    """torch CUDA + requirements.txt. Idempotente.

    El orden importa: torch primero y, en el paso de requirements, un archivo
    de constraints con la versión CUDA ya instalada. Sin eso una dependencia
    (open_clip_torch → torchvision) hacía que pip reemplazara el torch CUDA por
    el wheel CPU de PyPI, y la GPU quedaba sin usar en silencio.
    """
    req = worker_dir(workdir) / "requirements.txt"
    if not req.exists():
        raise RuntimeError(f"no encuentro {req} (payload incompleto)")

    extra: list = []
    gpu = has_nvidia()
    xpu = (not gpu) and has_intel_xpu()
    logger.info(
        "GPU NVIDIA: %s · Intel XPU: %s",
        "sí" if gpu else "no", "sí" if xpu else "no",
    )
    if not gpu and not xpu:
        logger.info("sin acelerador → torch cpu (SD-1.5/SD-Turbo corren en CPU)")
    if gpu:
        version, index = install_torch(py, workdir)
        constraints = workdir / "torch-constraints.txt"
        constraints.write_text(f"torch=={version}\n", encoding="utf-8")
        extra = ["-c", str(constraints),
                 "--extra-index-url", f"https://download.pytorch.org/whl/{index}"]
    elif xpu:
        version = install_torch_xpu(py, workdir)
        constraints = workdir / "torch-constraints.txt"
        constraints.write_text(f"torch=={version}\n", encoding="utf-8")
        extra = ["-c", str(constraints), "--extra-index-url", TORCH_XPU_INDEX]
    else:
        rc = run([py, "-m", "pip", "install", "--no-warn-script-location",
                  "--upgrade", "torch", "--index-url", TORCH_CPU_INDEX],
                 cwd=workdir, timeout=None)
        if rc != 0:
            raise RuntimeError("falló la instalación de torch")

    rc = run([py, "-m", "pip", "install", "--no-warn-script-location",
              "-r", req, *extra], cwd=workdir, timeout=None)
    if rc != 0:
        raise RuntimeError("falló pip install -r requirements.txt")

    if gpu:
        # Verificación final, no confianza: si requirements cambió torch por
        # un wheel CPU el worker arranca sin GPU y todo se vuelve lentísimo.
        final = torch_version(py, workdir) or ""
        if "+cu" not in final:
            raise RuntimeError(
                f"quedó torch {final or 'sin instalar'} (sin CUDA) después de "
                "instalar las dependencias: reinstalá el worker")
        logger.info("verificación final: torch %s usa GPU ✓", final)


def run_doctor(py: Path, workdir: Path) -> None:
    """doctor.py: 0 = operable (avisos ok), 1 = bloqueos reales → fatal."""
    script = worker_dir(workdir) / "scripts" / "doctor.py"
    rc = run([py, script], cwd=worker_dir(workdir), timeout=120)
    if rc != 0:
        raise RuntimeError(
            "el doctor encontró bloqueos (mirá el reporte arriba)")


def download_payload(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Baja el zip del worker y valida que sea el worker (no un html)."""
    logger.info("descargando worker desde %s …", url)
    req = urllib.request.Request(url, headers={"User-Agent": "SynaptaWorker-Setup"})
    try:
        with urllib.request.urlopen(req, timeout=timeout,
                                    context=_tls_context()) as resp:
            blob = resp.read()
    except Exception as exc:  # noqa: BLE001 — el mensaje ES user-facing
        raise RuntimeError(f"no pude descargar el worker ({exc}): revisá tu "
                           "conexión a internet") from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    try:
        with zipfile.ZipFile(dest) as zf:
            names = set(zf.namelist())
    except Exception:
        raise RuntimeError("la descarga no es un zip válido; reintentá") from None
    missing = [n for n in PAYLOAD_REQUIRED if n not in names]
    if missing:
        raise RuntimeError(
            f"la descarga no trae el worker (falta {', '.join(missing)}); "
            "reintentá")
    logger.info("worker descargado (%d KB) ✓", len(blob) // 1024)
    return dest


def _extract_with_fallback(zip_path: Path, target: Path,
                           payload_url: Optional[str] = None,
                           workdir: Optional[Path] = None) -> None:
    """Extrae el embebido; si el antivirus lo bloquea, descarga el zip.

    El usuario no elige nada: el instalador prueba solo y sigue. El zip
    descargado es el mismo que publica el panel Tu GPU.
    """
    try:
        extract_payload(zip_path, target)
        return
    except (RuntimeError, OSError) as exc:
        if (isinstance(exc, RuntimeError)
                and "antivirus" not in str(exc).lower()
                and "permiso" not in str(exc).lower()):
            raise
        url = (payload_url or payload_url_default(workdir)).strip()
        logger.warning("embebido bloqueado: pruebo descargar desde %s", url)
    dest = (workdir or target.parent) / "_payload-download.zip"
    download_payload(url, dest)
    extract_payload(dest, target)
    try:
        dest.unlink()
    except OSError:
        pass


# ── orquestación ──────────────────────────────────────────────────
def install(workdir: Optional[Path] = None,
            payload: Optional[Path] = None,
            skip_doctor: bool = False,
            payload_url: Optional[str] = None) -> Path:
    """Instalación completa. Lanza RuntimeError con mensaje user-facing."""
    workdir = (workdir or default_dir()).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    logger.info("instalando en %s", workdir)
    # Recordar el front desde el que se bajó este instalador: el updater baja
    # el zip de ahí y no siempre de front-dev. De ese front sale también el
    # token de Hugging Face (si el despliegue se buildió con HF_TOKEN).
    origin = detect_download_origin()
    remember_install_origin(origin, workdir)
    ensure_worker_token(origin=origin, workdir=workdir)

    # Un worker viejo corriendo desde esta carpeta bloquea sus DLLs y la
    # reinstalación muere con Permission denied: detenerlo primero libera
    # los archivos. Nunca debe frenar la instalación si falla.
    try:
        stop(workdir)
    except Exception:  # noqa: BLE001 — informativo, no fatal
        pass

    _extract_with_fallback(payload_source(payload), worker_dir(workdir),
                           payload_url=payload_url, workdir=workdir)
    # Instalación de desarrollo: recordar el repo para que cada arranque del
    # worker refresque sus archivos (ver `sync_code_from_source`).
    remember_install_source(workdir=workdir)
    py = ensure_python(workdir)
    ensure_pip(py, workdir)
    install_deps(py, workdir)
    _mark_requirements(workdir)
    if not skip_doctor:
        run_doctor(py, workdir)

    status = worker_status(workdir)
    logger.info("estado: %s", json.dumps(status, ensure_ascii=False))
    return workdir


def normalize_back_url(back: str) -> str:
    """Normaliza la URL que pega el usuario (sin terminal ni edición manual).

    - quita espacios y `/` final
    - quita sufijo `/api/v1` si lo pegó desde el front (el bridge ya lo agrega;
      dejarlo duplicaría el path y daría 404)
    """
    b = (back or "").strip().rstrip("/")
    low = b.lower()
    for suffix in ("/api/v1", "/api", "/api/v1/", "/api/"):
        if low.endswith(suffix):
            b = b[: -len(suffix)].rstrip("/")
            low = b.lower()
            break
    return b


def suggest_back_fix(back: str) -> str:
    """Si la URL tiene el typo más común, devuelve la corregida o "".

    Caso real visto en soporte: `synapta.cloud` (una p) en vez de
    `synappta.cloud` (doble p). Con una p el DNS apunta a otro lado y el
    emparejamiento falla con "sin conexión" aunque el código sea válido.
    """
    b = (back or "").strip()
    if "synapta.cloud" in b.lower() and "synappta" not in b.lower():
        return b.lower().replace("synapta.cloud", "synappta.cloud")
    return ""


def back_mismatch_hint(new_back: str) -> str:
    """Aviso si ya está emparejado a otro back (ej. localhost vs nube).

    El código que muestra la app solo vale en el back que lo emitió: un
    código de `back-dev.synappta.cloud` nunca canjea contra
    `http://localhost:8099` y viceversa. Sin este aviso el usuario reintenta
    el mismo código en el back equivocado hasta que vence.
    """
    try:
        paired, current, _ = _pairing()
    except NameError:
        return ""
    if not paired or not current:
        return ""
    if normalize_back_url(current).lower() != normalize_back_url(new_back).lower():
        return (f"esta máquina ya está conectada a {current}; el código nuevo "
                f"solo vale en {new_back.strip()}. Al conectar se reemplaza.")
    return ""


def _name_flag(name: str = "") -> str:
    if not name:
        host = platform.node() or socket.gethostname() or "GPU"
        name = f"{host} ({platform.system()})"
    return name


def _last_meaningful(lines: list) -> str:
    """Última línea útil de un subprocess (saltea prompts y vacías)."""
    for line in reversed(lines):
        text = line.lstrip("❌⚠️✅· ").strip()
        if text and not text.startswith("Conectando"):
            return text
    return ""


def classify_pair_failure(rc: int, lines: list) -> str:
    """Motivo user-facing de un pairing fallido (rc + salida de pair.py).

    Nunca devuelve el genérico "revisá el código y la conexión" a secas:
    cada causa conocida trae su pista de arreglo.
    """
    blob = "\n".join(lines)
    low = blob.lower()
    last = _last_meaningful(lines)

    if rc == 2 or "debe tener 6 dígitos" in blob or "debe empezar con http" in blob:
        return last or "parámetros inválidos (URL o código)"
    if "401" in blob or "venc" in low or "ya fue usad" in low or "usado" in low:
        return ("el código venció o ya se usó (vive 10 minutos): generá uno "
                "nuevo en la app (Tu GPU → Conectar GPU)")
    if "404" in blob:
        return ("el back no reconoce esa ruta (404): revisá que la URL sea la "
                "del back de Synapta, sin /api/v1 al final")
    if any(k in low for k in ("sin conexión", "connection refused", "rechaz",
                              "timeout", "timed out", "tiempo de espera",
                              "nodename nor servname", "getaddrinfo",
                              "name resolution", "no such host",
                              "network is unreachable", "unreachable")):
        return ("no llegué al back: revisá la URL y tu conexión a internet "
                f"({last})" if last else
                "no llegué al back: revisá la URL y tu conexión a internet")
    if any(k in low for k in ("ssl", "certificate", "certificado",
                              "tls", "handshake")):
        return ("falló la conexión segura (TLS): revisá la fecha/hora de esta "
                f"PC y si hay un proxy/antivirus interceptando HTTPS ({last})"
                if last else
                "falló la conexión segura (TLS): revisá la fecha/hora de "
                "esta PC y si hay un proxy/antivirus interceptando HTTPS")
    if last:
        return f"no pude emparejar: {last}"
    return (f"no pude emparejar (código {rc} sin detalle): probá de nuevo "
            "y si se repite usá «Diagnosticar conexión»")


def pair(workdir: Optional[Path] = None, back: str = DEFAULT_BACK,
         code: str = "", name: str = "") -> None:
    """Canjea el código de 6 dígitos por el token (pair.py --yes).

    Si falla, el error trae el motivo real que imprimió pair.py (código
    vencido, sin red, TLS, …), no el genérico de antes.
    """
    workdir = (workdir or default_dir()).expanduser().resolve()
    code = code.strip()
    back = normalize_back_url(back)
    if len(code) != 6 or not code.isdigit():
        raise RuntimeError(f"el código debe tener 6 dígitos (recibido: {code!r})")
    if not back.startswith(("http://", "https://")):
        raise RuntimeError(f"URL inválida: {back!r}")
    fixed = suggest_back_fix(back)
    if fixed and fixed.lower() != back.lower():
        logger.info("corrijo URL: %s → %s", back, fixed)
        back = fixed
    py = python_path(workdir)
    if not py.exists():
        raise RuntimeError("worker no instalado todavía")
    script = worker_dir(workdir) / "pair.py"
    rc, lines = run_capture(
        [py, script, "--back", back, "--code", code,
         "--name", _name_flag(name), "--yes"],
        cwd=worker_dir(workdir), timeout=60)
    if rc != 0:
        raise RuntimeError(classify_pair_failure(rc, lines))
    logger.info("¡GPU conectada con %s!", back)


def diagnose_back(back: str, timeout: float = 5.0) -> list:
    """Diagnóstico por pasos contra el back (para "Diagnosticar conexión").

    Devuelve [{step, ok, detail}]: URL → DNS → TCP → HTTP. Nunca lanza:
    cada paso fallido explica qué revisar. Lo usa la GUI y el CLI.
    """
    from urllib.parse import urlparse

    back = normalize_back_url(back)
    steps: list = []
    typo_note = ""
    fixed = suggest_back_fix(back)
    if fixed:
        typo_note = f" (typo? quisiste decir {fixed})"
        back = fixed
    localhost_note = ""
    low = back.lower()
    if "localhost" in low and "127.0.0.1" not in low:
        localhost_note = (" · AVISO: localhost es esta PC, un código de la nube "
                          "NO vale acá")

    def add(step: str, ok: bool, detail: str = "") -> None:
        steps.append({"step": step, "ok": bool(ok), "detail": detail})

    parsed = urlparse(back.strip())
    if parsed.scheme not in ("http", "https"):
        add("URL", False, f"debe empezar con http:// o https:// ({back!r})")
        return steps
    add("URL", True, f"{parsed.scheme}://{parsed.hostname or '?'}{typo_note}{localhost_note}")
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        ip = socket.gethostbyname(host)
    except OSError as exc:
        add("DNS", False, f"no resolví {host}: {exc}")
        return steps
    add("DNS", True, f"{host} → {ip}")

    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as exc:
        add("TCP", False,
            f"no llegué a {host}:{port} ({exc}): firewall, VPN o URL mal copiada")
        return steps
    add("TCP", True, f"{host}:{port} responde")

    url = back.rstrip("/") + "/healthz"
    try:
        ctx = _diagnostic_ssl_context()
        req = urllib.request.Request(url, headers={"User-Agent": "SynaptaWorker-Setup"})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            code = getattr(resp, "status", 200)
    except urllib.error.HTTPError as exc:
        code = exc.code
    except Exception as exc:  # noqa: BLE001 — el detalle ES el diagnóstico
        add("HTTP", False, f"{url} falló: {exc}")
        return steps
    if code is not None and code < 400:
        add("HTTP", True, f"{url} → {code}: el back está vivo")
    else:
        add("HTTP", False,
            f"{url} → {code}: responde pero no es el back de Synapta")
    return steps


def _tls_context() -> "ssl.SSLContext":
    """TLS para el instalador (diagnóstico y descarga del payload).

    Prefiere el CA embebido, pero si el .exe no puede leerlo (antivirus o
    ACLs del dir temporal → Permission denied), cae al contexto del sistema.
    """
    ca = cacert_path()
    if ca is not None:
        try:
            return ssl.create_default_context(cafile=str(ca))
        except OSError:
            pass
    return ssl.create_default_context()


# Compat: el diagnóstico lo llamaba con este nombre.
def _diagnostic_ssl_context() -> "ssl.SSLContext":
    return _tls_context()


# ── proceso del worker ────────────────────────────────────────────
def _pid_file(workdir: Path) -> Path:
    return workdir / "worker.pid"


def _alive(pid: int) -> bool:
    if os.name == "nt":
        cmd = ["tasklist", "/FI", f"PID eq {pid}"]
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        return str(pid) in (out.stdout or "")
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(workdir: Optional[Path] = None, wait: float = 20.0,
          require_clean: bool = False) -> None:
    """Arranca run.py desacoplado (sobrevive al cierre de la GUI).

    `require_clean=True` (lo que usa la actualización) no acepta un puerto ya
    ocupado: si alguien sigue escuchando en :GRPC_PORT es el proceso viejo, y
    dar eso por bueno deja al usuario con archivos nuevos y código anterior en
    memoria. En ese modo también falla si el que escucha no es el proceso
    recién lanzado o si no levanta en `wait` segundos.
    """
    workdir = (workdir or default_dir()).expanduser().resolve()
    if port_open():
        if require_clean:
            pid = port_pid() or 0
            dueno = f" (pid {pid}, {process_name(pid) or 'proceso'})" if pid else ""
            raise RuntimeError(
                f"el puerto :{GRPC_PORT} sigue ocupado{dueno}: el worker que "
                "responde es el proceso viejo, no el que se acaba de instalar. "
                "Cerralo y volvé a buscar la actualización.")
        logger.info("worker ya escuchando en :%d", GRPC_PORT)
        return
    py = python_path(workdir)
    run_py = worker_dir(workdir) / "run.py"
    if not py.exists() or not run_py.exists():
        raise RuntimeError("worker no instalado todavía")

    log_fh = open(workdir / "worker.log", "a", encoding="utf-8",
                  errors="replace")
    env = net_env({"PYTHONUNBUFFERED": "1"})
    kwargs: dict = dict(cwd=str(worker_dir(workdir)), env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log_fh, stderr=subprocess.STDOUT)
    if os.name == "nt":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                   | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([str(py), str(run_py)], **kwargs)
    log_fh.close()
    _pid_file(workdir).write_text(str(proc.pid), encoding="utf-8")
    logger.info("worker arrancado (pid %d), log en worker.log", proc.pid)

    deadline = time.time() + wait
    while time.time() < deadline:
        if port_open():
            if require_clean and not listener_is(proc.pid):
                dueno = port_pid() or 0
                raise RuntimeError(
                    f"el puerto :{GRPC_PORT} lo tomó otro proceso (pid {dueno}), "
                    f"no el worker nuevo (pid {proc.pid}): el código "
                    "actualizado no está corriendo.")
            logger.info("gRPC local activo en :%d ✓", GRPC_PORT)
            return
        if proc.poll() is not None:
            tail = _tail(workdir / "worker.log")
            raise RuntimeError(f"el worker murió al arrancar:\n{tail}")
        time.sleep(0.5)
    if require_clean:
        tail = _tail(workdir / "worker.log")
        raise RuntimeError(
            f"el worker nuevo (pid {proc.pid}) no abrió el puerto :{GRPC_PORT} "
            f"en {wait:.0f} s:\n{tail}")
    logger.warning("el puerto :%d no respondió en %.0f s (mirá worker.log)",
                   GRPC_PORT, wait)


def port_pid(port: int = GRPC_PORT) -> Optional[int]:
    """PID que escucha en `port` (Windows), o None.

    El worker puede estar corriendo sin `worker.pid`: lo arrancó un script, una
    tarea programada o el atajo de inicio viejo. Sin esto, una actualización
    extrae los archivos sobre un proceso vivo y después cree que arrancó el
    nuevo (el puerto seguía ocupado), dejando el worker caído al rato.
    """
    if os.name != "nt":
        return None
    rc, lines = run_capture(["netstat", "-ano", "-p", "TCP"], timeout=30)
    if rc != 0:
        return None
    sufijo = f":{port}"
    for line in lines:
        partes = line.split()
        if len(partes) < 4:
            continue
        local, estado, pid = partes[1], partes[-2], partes[-1]
        if estado.upper() != "LISTENING" or not local.endswith(sufijo):
            continue
        if pid.isdigit() and int(pid) > 0:
            return int(pid)
    return None


def process_name(pid: int) -> str:
    """Nombre del ejecutable de `pid` (`python.exe`), o "" si no se sabe."""
    if os.name != "nt":
        return ""
    rc, lines = run_capture(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        timeout=30)
    if rc != 0:
        return ""
    for line in lines:
        texto = line.strip()
        if texto.startswith('"') and '"' in texto[1:]:
            return texto[1:texto.index('"', 1)]
    return ""


def _kill_pid(pid: int, tree: bool = True) -> None:
    """Mata `pid` (y su árbol de procesos si `tree`)."""
    if os.name == "nt":
        cmd = ["taskkill", "/PID", str(pid), "/F"]
        if tree:
            cmd.insert(3, "/T")
        subprocess.run(cmd, capture_output=True)
    else:
        os.kill(pid, 15)


def _wait_port_closed(timeout: float = 10.0, port: int = GRPC_PORT) -> bool:
    """Espera a que nadie escuche en `port`; True si quedó libre.

    El socket no se suelta en el instante en que muere el proceso (hijos,
    DLLs, conexiones en TIME_WAIT): preguntar una sola vez miente en los dos
    sentidos.
    """
    deadline = time.time() + max(0.0, timeout)
    while True:
        if not port_open(port):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(0.25)


def listener_is(pid: int, port: int = GRPC_PORT) -> bool:
    """¿El que escucha en `port` es `pid`? Sin dato, no se acusa a nadie.

    netstat/tasklist son de Windows; en el resto de los sistemas no hay forma
    barata de saberlo, así que se confía en que el puerto estaba libre antes
    de arrancar.
    """
    if os.name != "nt":
        return True
    actual = port_pid(port)
    return actual is None or actual == pid


# Quién ocupa el puerto cuando `stop()` ya hizo lo suyo, para el mensaje.
def _port_owner() -> str:
    pid = port_pid() or 0
    if not pid:
        return "otro proceso"
    return f"pid {pid} ({process_name(pid) or 'proceso desconocido'})"


def stop_for_update(workdir: Optional[Path] = None, timeout: float = 10.0,
                    tree: bool = True) -> None:
    """Detiene el worker y garantiza que :GRPC_PORT quede libre, o aborta.

    `stop()` alcanza cuando el worker escribió `worker.pid`, pero si lo arrancó
    el autostart o a mano ese archivo puede faltar, estar viejo o apuntar a un
    proceso muerto. Antes se reemplazaban los archivos igual: el proceso vivo
    seguía sirviendo el código anterior, `start()` veía el puerto ocupado y se
    volvía sin arrancar nada, y la GUI avisaba "actualizado" con el worker
    viejo respondiendo.

    Acá se verifica el puerto de verdad y, si sigue tomado, se reintenta una
    vez contra el dueño real. Si no se libera, se lanza RuntimeError **antes**
    de tocar los archivos: mejor un worker viejo y sano que uno con archivos
    nuevos y código viejo en memoria.

    `tree=False` para el updater, que corre como hijo del worker.
    """
    workdir = (workdir or default_dir()).expanduser().resolve()
    stop(workdir, tree=tree)
    if _wait_port_closed(timeout):
        return
    pid = port_pid() or 0
    if pid and "python" in process_name(pid).lower():
        logger.info(
            "el puerto :%d sigue ocupado por python (pid %d): lo detengo",
            GRPC_PORT, pid,
        )
        _kill_pid(pid, tree=tree)
        if _wait_port_closed(timeout):
            return
    raise RuntimeError(
        f"el puerto :{GRPC_PORT} lo sigue usando {_port_owner()}: cerralo y "
        "volvé a buscar la actualización. No se tocaron los archivos del worker.")


def stop(workdir: Optional[Path] = None, tree: bool = True) -> None:
    """Detiene el worker registrado en `worker.pid`.

    Si no hay archivo de pid (lo arrancó un script o una tarea programada) se
    busca quién escucha en el puerto gRPC y se mata **sólo** si es un python.

    `tree=False` lo mata solo a él, sin bajar por el árbol de procesos: el
    updater (`scripts/update_worker.py`) corre como hijo del worker y con
    `/T` se mataba a sí mismo a mitad de la actualización, dejando el worker
    caído y sin estado.
    """
    workdir = (workdir or default_dir()).expanduser().resolve()
    pidf = _pid_file(workdir)
    pid = 0
    if pidf.exists():
        try:
            pid = int(pidf.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = 0
    else:
        # Sin archivo de pid: se busca el dueño del puerto, pero sólo se mata
        # si es un python (nunca un proceso ajeno que escuche ahí).
        encontrado = port_pid() or 0
        if not encontrado or "python" not in process_name(encontrado).lower():
            logger.info("sin worker registrado")
            return
        logger.info(
            "worker sin pid registrado: lo encontré escuchando en :%d (pid %d)",
            GRPC_PORT, encontrado,
        )
        pid = encontrado
    if pid and _alive(pid):
        _kill_pid(pid, tree=tree)
        logger.info("worker (pid %d) detenido", pid)
    else:
        logger.info("worker no estaba corriendo")
    pidf.unlink(missing_ok=True)


def log_dir(workdir: Optional[Path] = None) -> Path:
    """Carpeta con worker.log / autostart.log (para el botón «Abrir logs»)."""
    return (workdir or default_dir()).expanduser().resolve()


def worker_log_tail(workdir: Optional[Path] = None, lines: int = 25) -> str:
    """Últimas líneas del worker.log + a qué back apunta (sin token).

    Para que el usuario final nunca abra PowerShell: la GUI lo muestra en la
    pantalla «Listo» y el botón «Copiar diagnóstico» lo pone en el portapapeles.
    """
    wd = log_dir(workdir)
    _, back_url, worker_id = _pairing()
    head = f"back: {back_url or '(sin emparejar)'}"
    if worker_id:
        head += f" · worker {worker_id[:8]}…"
    tail = _tail(wd / "worker.log", lines)
    # WinError 10061 = el back no escucha ahí (típico: localhost en vez de nube).
    hint = ""
    if "WinError 10061" in tail or "connection refused" in tail.lower():
        hint = ("\n\nPISTA: «conexión denegada» = el back no escucha en esa URL. "
                "Si dice localhost:8099, re-emparejá contra "
                "https://back-dev.synappta.cloud con un código nuevo.")
    return f"{head}\n{tail}{hint}"


# Líneas de sondeo rutinario que tapan la actividad real en la vista de
# eventos: catálogo/telemetría que el agente y el back consultan cada ~20 s.
# (Desde que ListModels/GetModelState loguean a DEBUG ya no deberían
# aparecer, pero los worker.log viejos siguen llenos de ellas.)
_NOISE_PREFIXES = ("[ListModels]", "[GetModelState]")


def _is_noise(line: str) -> bool:
    """True si la línea no dice nada sobre lo que está haciendo el worker."""
    s = line.strip()
    if not s:
        return True
    # Fragmento huérfano del nombre del dispositivo (versiones viejas lo
    # dejaban suelto entre líneas): el estado ya muestra back y worker.
    if s.startswith("device="):
        return True
    return any(tag in s for tag in _NOISE_PREFIXES)


def _collapse_repeats(lines: list) -> list:
    """Colapsa rachas idénticas: ['a', 'a', 'a', 'b'] → ['a (×3)', 'b']."""
    out: list = []
    prev: Optional[str] = None
    count = 0
    for line in lines:
        if line == prev:
            count += 1
            continue
        if prev is not None:
            out.append(f"{prev} (×{count})" if count > 1 else prev)
        prev, count = line, 1
    if prev is not None:
        out.append(f"{prev} (×{count})" if count > 1 else prev)
    return out


def worker_log_activity(workdir: Optional[Path] = None, scan: int = 300,
                        keep: int = 25) -> str:
    """Actividad reciente legible para la pantalla «Listo» (sin terminal).

    Lee las últimas `scan` líneas del worker.log, quita el ruido de sondeo
    y colapsa repeticiones: lo que queda son jobs reclamados/avances/
    entregas, descargas de pesos, errores y actividad del agente. El
    diagnóstico completo y crudo sigue en worker_log_tail (botón Copiar).
    """
    wd = log_dir(workdir)
    _, back_url, worker_id = _pairing()
    head = f"back: {back_url or '(sin emparejar)'}"
    if worker_id:
        head += f" · worker {worker_id[:8]}…"
    try:
        content = (wd / "worker.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return f"{head}\n(sin log)"
    meaningful = [ln for ln in content.splitlines()[-scan:] if not _is_noise(ln)]
    shown = _collapse_repeats(meaningful)[-keep:]
    if not shown:
        shown = ["(sin actividad reciente: el worker está en espera)"]
    body = "\n".join(shown)
    # Misma pista que el tail crudo: la causa más común sigue siendo la URL.
    if "WinError 10061" in body or "connection refused" in body.lower():
        body += ("\n\nPISTA: «conexión denegada» = el back no escucha en esa URL. "
                 "Si dice localhost:8099, re-emparejá contra "
                 "https://back-dev.synappta.cloud con un código nuevo.")
    return f"{head}\n{body}"


def _tail(path: Path, lines: int = 12) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(content.splitlines()[-lines:])
    except OSError:
        return "(sin log)"


def _config_path() -> Path:
    """Dónde bridge/config.py guarda el emparejamiento (mismas reglas).

    Se lee el JSON a mano en vez de importar `bridge`: el .exe del
    instalador no empaqueta el código del worker (va dentro del payload).
    """
    if os.name == "nt":
        base = os.environ.get("APPDATA") or \
            str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "SynaptaWorker" / "config.json"
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" /
                "SynaptaWorker" / "config.json")
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "synapta-worker" / "config.json"


def _pairing() -> tuple:
    """(paired, back_url, worker_id) — sin token por pantalla ni por log."""
    try:
        raw = json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "", ""
    if not isinstance(raw, dict):
        return False, "", ""
    back_url = str(raw.get("back_url", ""))
    worker_id = str(raw.get("worker_id", ""))
    token = str(raw.get("token", ""))
    return bool(back_url and worker_id and token), back_url, worker_id


def worker_status(workdir: Optional[Path] = None) -> dict:
    """Estado local: instalado / emparejado / corriendo."""
    workdir = (workdir or default_dir()).expanduser().resolve()
    installed = python_path(workdir).exists() and \
        (worker_dir(workdir) / "run.py").exists()
    paired, back_url, worker_id = _pairing()
    return {
        "installed": bool(installed),
        "paired": bool(paired),
        "back_url": back_url,
        "worker_id": worker_id,
        "running": port_open(GRPC_PORT),
    }


# ── worker local: modelos y actualización ─────────────────────────
#
# El artifact server del worker (:50052) ya expone el catálogo con el estado
# real de pesos, las operaciones de descarga/cancelación/borrado y
# `POST /worker/update`. La GUI habla con eso por HTTP en loopback: son las
# mismas operaciones que el panel del front, sin consola y sin duplicar acá la
# lógica de modelos. En loopback el server no pide token (el instalador no
# define BM_ARTIFACT_TOKEN).
ARTIFACT_PORT = int(os.environ.get("BM_ARTIFACT_PORT", "50052") or 0)
ARTIFACT_HOST = "127.0.0.1"
# Marca con el hash de las dependencias instaladas (ver `_mark_requirements`).
REQ_MARKER = "requirements.sha256"
_VERSION_RE = re.compile(r'^\s*BRIDGE_VERSION\s*=\s*"([^"]+)"', re.M)


def art_url() -> str:
    """Base de la API local del worker (artifact server en loopback)."""
    return f"http://{ARTIFACT_HOST}:{ARTIFACT_PORT}"


def _api_json(method: str, path: str, timeout: float = 15.0,
              body: Optional[dict] = None) -> dict:
    """GET/POST/DELETE contra el artifact server local del worker."""
    data = json.dumps(body or {}).encode() if method in ("POST", "DELETE") else None
    req = urllib.request.Request(art_url() + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    return json.loads(raw) if raw.strip() else {}


def list_models() -> list:
    """Catálogo del worker con estado de pesos (lo que muestra «Modelos»)."""
    return list(_api_json("GET", "/models").get("models") or [])


def download_model(key: str) -> dict:
    """Inicia la descarga de pesos de un modelo en el worker local."""
    return _api_json("POST", f"/models/{quote(key, safe='')}/download")


def cancel_model_download(key: str) -> dict:
    return _api_json("POST", f"/models/{quote(key, safe='')}/cancel")


def delete_model(key: str) -> dict:
    """Borra los pesos del disco (los del catálogo quedan listados)."""
    return _api_json("DELETE", f"/models/{quote(key, safe='')}")


def version_from_init(text: str) -> str:
    """BRIDGE_VERSION de un bridge/__init__.py, sin importar el paquete."""
    match = _VERSION_RE.search(text or "")
    return match.group(1) if match else ""


def local_version(workdir: Optional[Path] = None) -> str:
    """Versión del worker instalado en esta máquina ("" si no hay)."""
    workdir = (workdir or default_dir()).expanduser().resolve()
    init = worker_dir(workdir) / "bridge" / "__init__.py"
    try:
        return version_from_init(init.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return ""


def version_from_payload(data: bytes) -> str:
    """Versión declarada por un payload zip (bytes), sin escribirlo a disco."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            text = zf.read("bridge/__init__.py").decode("utf-8", "replace")
    except (KeyError, zipfile.BadZipFile, OSError):
        return ""
    return version_from_init(text)


def published_version(url: Optional[str] = None,
                      timeout: float = 60.0) -> str:
    """Versión del zip publicado (el mismo que baja el instalador)."""
    req = urllib.request.Request(url or PAYLOAD_URL)
    with urllib.request.urlopen(req, timeout=timeout,
                                context=_tls_context()) as resp:
        return version_from_payload(resp.read())


def check_update(workdir: Optional[Path] = None, url: Optional[str] = None) -> dict:
    """{current, latest, available, error} para el botón «Actualizar»."""
    current = local_version(workdir)
    try:
        latest = published_version(url)
    except Exception as exc:  # noqa: BLE001 — sin red el botón informa, no rompe
        return {"current": current, "latest": "", "available": False,
                "error": f"no pude consultar la última versión: {exc}"}
    return {
        "current": current,
        "latest": latest,
        "available": bool(latest) and latest != current,
        "error": "",
    }


def _requirements_hash(workdir: Path) -> str:
    """sha256 del requirements.txt instalado ("" si no hay archivo)."""
    try:
        data = (worker_dir(workdir) / "requirements.txt").read_bytes()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()


def _mark_requirements(workdir: Path) -> None:
    """Anota el hash de las dependencias ya instaladas.

    Sin esto, cada actualización reinstala todo con pip aunque nada haya
    cambiado: minutos de espera para bajar el mismo código.
    """
    try:
        (workdir / REQ_MARKER).write_text(_requirements_hash(workdir),
                                          encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 — sólo optimiza, no es requisito
        logger.warning("no pude anotar las dependencias instaladas: %s", exc)


def _requirements_changed(workdir: Path) -> bool:
    try:
        previous = (workdir / REQ_MARKER).read_text(encoding="utf-8").strip()
    except OSError:
        return True  # instalación vieja sin marca: se reinstala por las dudas
    return previous != _requirements_hash(workdir)


def update(workdir: Optional[Path] = None, url: Optional[str] = None) -> dict:
    """Actualiza el worker instalado al payload publicado.

    Baja el zip, reemplaza SOLO el código (python/ y la caché de pesos de
    Hugging Face quedan intactos), reinstala dependencias únicamente si cambió
    `requirements.txt` y vuelve a arrancar el worker. Es la ruta que usa el
    botón «Buscar actualización» de la GUI: no depende del endpoint
    /worker/update, que necesita el worker ya actualizado para funcionar.
    """
    workdir = (workdir or default_dir()).expanduser().resolve()
    if not (worker_dir(workdir) / "run.py").exists():
        raise RuntimeError("el worker no está instalado todavía: usá «Instalar» primero")

    ensure_worker_token(workdir=workdir)
    tmp = workdir / "update-payload.zip"
    logger.info("bajando la última versión del worker…")
    download_payload(url or payload_url_default(workdir), tmp)
    new_version = version_from_payload(tmp.read_bytes())
    logger.info("payload nuevo: v%s", new_version or "(sin versión)")

    # Windows bloquea las DLL del proceso vivo: primero se detiene. Si el
    # puerto no queda libre, esto aborta antes de reemplazar nada.
    try:
        stop_for_update(workdir)
    except RuntimeError:
        tmp.unlink(missing_ok=True)  # no dejar el zip tirado si no se aplicó
        raise
    logger.info("reemplazando el código del worker…")
    extract_payload(tmp, worker_dir(workdir))
    tmp.unlink(missing_ok=True)

    py = python_path(workdir)
    if py.exists() and _requirements_changed(workdir):
        try:
            install_deps(py, workdir)
            _mark_requirements(workdir)
        except Exception as exc:  # noqa: BLE001 — el código nuevo ya está puesto
            logger.warning("no pude actualizar las dependencias: %s", exc)
    elif py.exists():
        logger.info("dependencias sin cambios: no se reinstalan")

    # require_clean: si el puerto lo toma otro proceso (o no levanta), falla en
    # vez de reportar una actualización que en realidad no está corriendo.
    start(workdir, require_clean=True)
    logger.info("worker actualizado a v%s y en línea", new_version or "?")
    return {"version": new_version or local_version(workdir),
            "workdir": str(workdir)}


def apply_update(url: Optional[str] = None, timeout: float = 20.0) -> dict:
    """Pide al worker que se actualice solo y se reinicie.

    El worker baja el zip, verifica, se detiene, reemplaza archivos y se
    relanza (`scripts/update_worker.py`), así que esta llamada vuelve enseguida.
    """
    return _api_json("POST", "/worker/update", timeout=timeout,
                     body={"url": url or payload_url_default()})


# ── autostart (carpeta de inicio: sin admin) ──────────────────────
def startup_link() -> Path:
    """Ruta del atajo en la carpeta de inicio del usuario (Windows)."""
    base = os.environ.get("APPDATA") or \
        str(Path.home() / "AppData" / "Roaming")
    return (Path(base) / "Microsoft" / "Windows" / "Start Menu" /
            "Programs" / "Startup" / "SynaptaWorker.lnk")


def launcher_script(workdir: Path) -> Path:
    return workdir / "start-worker.cmd"


def _write_launcher(workdir: Path) -> Path:
    """start-worker.cmd: el atajo apunta a este archivo y no a una línea de
    comandos Python, así no hay comillas anidadas que se rompan en PowerShell
    y la salida queda en autostart.log para soporte.
    """
    script = launcher_script(workdir)
    body = ("@echo off\r\n"
            f'cd /d "{worker_dir(workdir)}"\r\n'
            f'"{python_path(workdir)}" run.py >> '
            f'"{workdir / "autostart.log"}" 2>&1\r\n')
    script.write_text(body, encoding="utf-8")
    return script


def autostart_enabled() -> bool:
    """¿El atajo de inicio existe ya? (lo que debe mostrar la GUI)."""
    return os.name == "nt" and startup_link().exists()


def autostart_cmd(workdir: Path, enable: bool) -> list:
    """Comando PowerShell que crea/borra el atajo en Startup.

    Sin /RL HIGHEST ni schtasks: un .lnk en la carpeta de inicio del
    usuario no requiere privilegios de administrador.

    Todo se arma con comillas simples de PowerShell y sin comillas
    dobles anidadas (un `-c "import …"` hace fallar el parseo de
    powershell -Command); `exit 0` explícito evita falsos negativos al
    borrar un atajo que no existe.
    """
    workdir = workdir.resolve()
    link = str(startup_link())
    if not enable:
        return ["powershell", "-NoProfile", "-Command",
                f"if (Test-Path -LiteralPath '{link}') "
                f"{{ Remove-Item -LiteralPath '{link}' -Force }}; exit 0"]
    cmd = ("$s=New-Object -ComObject WScript.Shell;"
           f"$l=$s.CreateShortcut('{link}');"
           f"$l.TargetPath='{launcher_script(workdir)}';"
           f"$l.WorkingDirectory='{workdir}';"
           "$l.WindowStyle=7;$l.Save();exit 0")
    return ["powershell", "-NoProfile", "-Command", cmd]


def set_autostart(workdir: Optional[Path] = None,
                  enable: bool = True) -> None:
    workdir = (workdir or default_dir()).expanduser().resolve()
    if os.name != "nt":
        logger.info("autostart solo aplica en Windows (omitido)")
        return
    if enable:
        workdir.mkdir(parents=True, exist_ok=True)
        _write_launcher(workdir)
    rc = run(autostart_cmd(workdir, enable), timeout=60)
    if rc != 0:
        raise RuntimeError("no pude configurar el inicio automático")
    # Self-check: PowerShell puede salir en 0 igual, así que el
    # estado real manda.
    if autostart_enabled() != enable:
        raise RuntimeError("no pude configurar el inicio automático")
    logger.info("inicio con Windows: %s", "activado" if enable else "quitado")


# ── CLI ───────────────────────────────────────────────────────────
def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="synapta-worker",
        description="Instala, empareja y controla el Synapta Worker "
                    "(GUI: doble click en SynaptaWorker-Setup.exe).")
    parser.add_argument("--dir", type=Path, default=None,
                        help="directorio de instalación")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("install", help="instala Python + dependencias")
    p_ins.add_argument("--payload", type=Path, default=None)
    p_ins.add_argument("--payload-url", default=None,
                       help="URL del zip si el embebido está bloqueado "
                            "(default: SYNAPTA_PAYLOAD_URL o el del front)")
    p_ins.add_argument("--skip-doctor", action="store_true")

    p_pair = sub.add_parser("pair", help="empareja con el código de la app")
    p_pair.add_argument("--back", default=DEFAULT_BACK)
    p_pair.add_argument("--code", required=True)
    p_pair.add_argument("--name", default="")

    p_diag = sub.add_parser("diagnose", help="diagnóstico por pasos contra el back")
    p_diag.add_argument("--back", default=DEFAULT_BACK)

    sub.add_parser("start", help="arranca el worker")
    sub.add_parser("stop", help="detiene el worker")
    sub.add_parser("status", help="estado en JSON")

    p_auto = sub.add_parser("autostart", help="inicio con Windows")
    p_auto.add_argument("--off", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    # Windows + stdout redirigido a archivo = cp1252: los "→" de los logs
    # reventarían. Forzamos UTF-8 como hace server.py.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout, force=True)
    workdir: Optional[Path] = args.dir
    try:
        if args.cmd == "install":
            install(workdir, payload=args.payload,
                    skip_doctor=args.skip_doctor,
                    payload_url=args.payload_url)
        elif args.cmd == "pair":
            pair(workdir, back=args.back, code=args.code, name=args.name)
        elif args.cmd == "diagnose":
            failed = False
            for step in diagnose_back(args.back):
                mark = "✓" if step["ok"] else "✘"
                print(f"{mark} {step['step']}: {step['detail']}")
                failed = failed or not step["ok"]
            return 0 if not failed else 1
        elif args.cmd == "start":
            start(workdir)
        elif args.cmd == "stop":
            stop(workdir)
        elif args.cmd == "status":
            print(json.dumps(worker_status(workdir), ensure_ascii=False))
        elif args.cmd == "autostart":
            set_autostart(workdir, enable=not args.off)
        return 0
    except RuntimeError as exc:
        logger.error("✘ %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 — CLI: reporta y sale
        logger.error("✘ error inesperado: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
