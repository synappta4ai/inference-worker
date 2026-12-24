"""Genera el instalador gráfico con la versión en el nombre (PyInstaller).

    py -3 scripts/build_installer.py [--into-front]

Qué empaqueta:
  * installer/app.py + installer/core.py (GUI tkinter, stdlib solamente)
  * _payload.zip   → código del worker (lo que se extrae en el cliente)
  * _cacert.pem    → raíces CA (PyInstaller y el Python embeddable no
                     traen store propio; sin esto pip/HTTPS fallarían)

El nombre lleva la versión antes de `.exe` (SynaptaWorker-Setup-0.2.32.exe):
un archivo bajado se reconoce sin abrirlo.

Salida:
  dist/SynaptaWorker-Setup-<versión>.exe                    (onefile, sin consola)
  ../front-synappta/src/assets/worker/SynaptaWorker-Setup-<versión>.exe
  ../front-synappta/src/assets/worker/synapta-worker-installer.txt (--into-front)
  ../front-synapta/src/assets/worker/synapta-worker.zip          (--into-front)
  ../front-synappta/src/assets/worker/synapta-worker.sha256       (--into-front)

Antivirus (falsos positivos de Windows Defender): el .exe sale con --noupx
porque empaquetar/comprimir el bootloader es una señal heurística típica.
Al final se imprime el SHA-256 para verificar el artefacto y reportarlo en
https://www.microsoft.com/en-us/wdsi/filesubmission si lo marcan.

El zip que se regenera acá es la descarga para máquinas sin Windows
(mismo contenido que instala el .exe), así ambos siempre coinciden.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows + stdout en pipe = cp1252: los "→" de estos prints reventarían.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

WORKER_ROOT = Path(__file__).resolve().parent.parent
FRONT_ASSETS = WORKER_ROOT.parent / "front-synappta" / "src" / "assets" / "worker"

sys.path.insert(0, str(WORKER_ROOT))
from installer import core  # noqa: E402
from bridge import BRIDGE_VERSION  # noqa: E402

# Nombre del instalador: la versión va antes de `.exe`.
SETUP_NAME = f"SynaptaWorker-Setup-{BRIDGE_VERSION}"
EXE_NAME = f"{SETUP_NAME}.exe" if sys.platform == "win32" else SETUP_NAME
# El panel de GPU lee este archivo para armar el enlace de descarga.
INSTALLER_MANIFEST = "synapta-worker-installer.txt"


def build(into_front: bool = False) -> Path:
    import certifi

    tmp = Path(tempfile.mkdtemp(prefix="synapta-build-"))
    payload = tmp / "_payload.zip"
    files = core.build_payload(WORKER_ROOT, payload)
    cacert = Path(certifi.where())
    print(f"payload: {files} archivos · CA: {cacert.name}")

    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--onefile", "--windowed",
        # Sin UPX: comprimir el bootloader dispara heurísticas de antivirus
        # (falsos positivos) sin aportar casi nada al tamaño final.
        "--noupx",
        "--name", SETUP_NAME,
        "--paths", str(WORKER_ROOT),
        "--add-data", f"{payload}{sep}_payload.zip",
        "--add-data", f"{cacert}{sep}_cacert.pem",
        "--distpath", str(WORKER_ROOT / "dist"),
        "--workpath", str(tmp / "build"),
        "--specpath", str(tmp),
        str(WORKER_ROOT / "installer" / "app.py"),
    ]
    print("$", " ".join(cmd[1:]))
    rc = subprocess.run(cmd, cwd=str(WORKER_ROOT)).returncode
    if rc != 0:
        raise SystemExit(f"PyInstaller falló ({rc})")

    exe = WORKER_ROOT / "dist" / EXE_NAME
    if not exe.exists():
        raise SystemExit(f"no apareció {exe}")

    if into_front:
        FRONT_ASSETS.mkdir(parents=True, exist_ok=True)
        # Instaladores viejos de otras versiones: no se sirven, se borran.
        for old in FRONT_ASSETS.glob("SynaptaWorker-Setup*.exe"):
            if old.name != EXE_NAME:
                old.unlink()
        shutil.copy2(exe, FRONT_ASSETS / EXE_NAME)
        (FRONT_ASSETS / INSTALLER_MANIFEST).write_text(
            EXE_NAME + "\n", encoding="utf-8")
        zip_dest = FRONT_ASSETS / "synapta-worker.zip"
        core.build_payload(WORKER_ROOT, zip_dest)  # siempre fresco
        # El panel manda este hash con el pedido de actualización y el agente
        # verifica lo bajado contra él antes de detener el worker: tiene que
        # salir del mismo .zip que se sirve, nunca de un valor escrito a mano.
        zip_sha = hashlib.sha256(zip_dest.read_bytes()).hexdigest()
        (FRONT_ASSETS / "synapta-worker.sha256").write_text(
            zip_sha + "\n", encoding="utf-8")
        print(f"→ hash del zip: {zip_sha}")
        copiado = FRONT_ASSETS / EXE_NAME
        print(f"→ copiado al front: {copiado.name}"
              f" ({copiado.stat().st_size // 1024} KB)")
        print(f"→ zip no-Windows regenerado: {zip_dest.name}"
              f" ({zip_dest.stat().st_size // 1024} KB)")

    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    print(f"SHA-256: {digest}")
    print("Si Defender lo marca: reportar ese hash en "
          "https://www.microsoft.com/en-us/wdsi/filesubmission")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"OK: {exe} ({exe.stat().st_size // 1024 // 1024} MB)")
    return exe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--into-front", action="store_true",
                        help="copia el .exe y regenera el zip en assets/worker")
    args = parser.parse_args()
    build(into_front=args.into_front)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
