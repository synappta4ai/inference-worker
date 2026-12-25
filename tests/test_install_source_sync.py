"""Sync de código en el arranque (instalación de desarrollo).

El worker instalado en LOCALAPPDATA se quedaba con los archivos del día que se
instaló: había que copiarlos a mano. Ahora `run.py` copia los del repo de
origen antes de importar `server`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "installer"))

import core  # noqa: E402


def _install(tmp_path: Path, with_source: bool = True) -> tuple:
    """Armá un repo mínimo + su instalación, y devolvé (repo, workdir)."""
    repo = tmp_path / "repo"
    (repo / "engines").mkdir(parents=True)
    (repo / "run.py").write_text("print('nuevo')\n", encoding="utf-8")
    (repo / "model_catalog.yaml").write_text("models: {}\n", encoding="utf-8")
    (repo / "engines" / "base.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "requirements.txt").write_text("grpcio\n", encoding="utf-8")
    # Basura que NUNCA se copia.
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "outputs").mkdir()
    (repo / "outputs" / "clip.mp4").write_text("x", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "run.cpython-312.pyc").write_bytes(b"\x00")

    workdir = tmp_path / "SynaptaWorker"
    installed = workdir / "worker"
    (installed / "engines").mkdir(parents=True)
    (installed / "run.py").write_text("print('viejo')\n", encoding="utf-8")
    (installed / "model_catalog.yaml").write_text("models: {}\n", encoding="utf-8")
    (installed / "engines" / "base.py").write_text("VALUE = 0\n", encoding="utf-8")

    if with_source:
        (workdir / core.SOURCE_FILE).write_text(
            json.dumps({"repo": str(repo)}), encoding="utf-8")
    return repo, workdir


def test_copia_solo_lo_que_cambio(tmp_path: Path) -> None:
    _repo, workdir = _install(tmp_path)

    copied = core.sync_code_from_source(workdir=workdir)

    # run.py (distinto), base.py (distinto) y requirements.txt (no existía).
    assert copied == 3
    installed = workdir / "worker"
    assert "nuevo" in (installed / "run.py").read_text(encoding="utf-8")
    assert "VALUE = 1" in (installed / "engines" / "base.py").read_text(
        encoding="utf-8")
    assert (installed / "requirements.txt").is_file()


def test_no_copia_basura_ni_pisa_el_env(tmp_path: Path) -> None:
    repo, workdir = _install(tmp_path)
    installed = workdir / "worker"
    (installed / ".env").write_text("SECRET=local\n", encoding="utf-8")

    core.sync_code_from_source(workdir=workdir)

    assert not (installed / "outputs").exists()
    assert not list(installed.rglob("*.pyc"))
    # El .env del repo no reemplaza al de la instalación.
    assert (installed / ".env").read_text(encoding="utf-8") == "SECRET=local\n"
    assert repo.joinpath(".env").is_file()  # el del repo sigue intacto


def test_sin_repo_recordado_no_hace_nada(tmp_path: Path) -> None:
    _repo, workdir = _install(tmp_path, with_source=False)

    assert core.sync_code_from_source(workdir=workdir) == 0
    assert "viejo" in (workdir / "worker" / "run.py").read_text(encoding="utf-8")


def test_segundo_arranque_no_copia_nada(tmp_path: Path) -> None:
    _repo, workdir = _install(tmp_path)
    assert core.sync_code_from_source(workdir=workdir) == 3

    # Ya está al día: el arranque siguiente no toca archivos.
    assert core.sync_code_from_source(workdir=workdir) == 0


def test_repo_inexistente_se_ignora(tmp_path: Path) -> None:
    _repo, workdir = _install(tmp_path)
    (workdir / core.SOURCE_FILE).write_text(
        json.dumps({"repo": str(tmp_path / "no-existe")}), encoding="utf-8")

    assert core.sync_code_from_source(workdir=workdir) == 0


def test_remember_install_source_escribe_la_ruta(tmp_path: Path) -> None:
    repo, workdir = _install(tmp_path, with_source=False)

    core.remember_install_source(root=repo, workdir=workdir)

    data = json.loads((workdir / core.SOURCE_FILE).read_text(encoding="utf-8"))
    assert Path(data["repo"]) == repo.resolve()
