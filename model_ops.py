"""Gestión de pesos de modelos: descarga, borrado y estado.

El panel "Tu GPU" administra desde acá la caché de Hugging Face
(HF_HUB_CACHE), la misma que usan `snapshot_download` y `from_pretrained`:

  • start_download(key) → descarga en un hilo daemon, con progreso y
    cancelación: la barra de progreso de huggingface aborta los caminos HTTP
    y `cancel()` aborta además las transferencias Xet en vuelo (los bytes de
    esas los mueve Rust, así que la barra nunca ve la señal de parada).
  • cancel(key)         → pide abortar y espera hasta 2 s a que el hilo pare;
    descarta los bytes a medio bajar de ese intento.

El tamaño y el porcentaje que ve el panel salen de lo que el modelo tiene
COMPLETO en disco (pesos utilizables) más, sólo mientras hay una descarga
viva, los bytes a medio bajar de ESE intento: los restos de intentos que ya
no corren se excluyen y se borran (`purge_partial_downloads`): un modelo
cancelado no suma a su tamaño ni a su porcentaje los bytes que quedaron a
medio bajar.
  • delete(key)         → borra la caché del repo y libera el disco.
  • snapshot(key)       → estado por clave: idle | downloading | ready |
    failed. `deleted` sólo aparece como respuesta inmediata de un borrado.

El estado "completo" se valida contra el árbol del repo que guarda
huggingface en `trees/*.json`: sólo se exigen los ficheros que el motor
necesita (pesos, configs, código). Un README o una imagen que falte NO deja
un modelo "indisponible"; un peso a medio bajar (`.incomplete`) sí.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import shutil
import sys
import threading
from dataclasses import dataclass, field

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

from engines.base import MODEL_CATALOG, ModelSpec

logger = logging.getLogger("BrainMasterInferenceWorker")

# Estados compartidos con el proto (ModelOperationResponse.state).
IDLE = "idle"
DOWNLOADING = "downloading"
READY = "ready"
FAILED = "failed"
DELETED = "deleted"

# Espera máxima de `cancel()` a que el hilo de descarga confirme la parada.
# Corta a propósito: el back espera esta RPC con timeout de 6 s.
_CANCEL_GRACE_S = 2.0

# Hilos concurrentes de `snapshot_download` (1 hilo = 1 fichero a la vez).
_DOWNLOAD_WORKERS = max(1, int(os.environ.get("BM_DOWNLOAD_WORKERS", "4")))

# Modo de descarga de pesos (BM_PROVIDER_MODE):
#   - "" / "personal" (default): NADA se descarga solo. Los pesos bajan
#     únicamente cuando el admin pulsa Descargar en el panel /gpu (RPC
#     DownloadModel). Generar con un modelo sin pesos falla con un mensaje
#     claro en vez de saturar el PC con una descarga implícita de GB.
#   - "shared": el worker es un proveedor compartido en la nube: al
#     arrancar pre-descarga todo el catálogo y las generaciones pueden
#     descargar implícitamente lo que falte.
PROVIDER_MODE_PERSONAL = "personal"
PROVIDER_MODE_SHARED = "shared"


def provider_mode() -> str:
    """Modo de descarga actual (se lee en cada llamada: testeable)."""
    mode = os.environ.get("BM_PROVIDER_MODE", "").strip().lower()
    return mode if mode == PROVIDER_MODE_SHARED else PROVIDER_MODE_PERSONAL


def provider_shared() -> bool:
    """true si el worker corre como proveedor compartido en la nube."""
    return provider_mode() == PROVIDER_MODE_SHARED


def key_for_repo(repo: str | None) -> str | None:
    """Clave del catálogo para un repo (búsqueda inversa, o None)."""
    if not repo:
        return None
    for key, spec in MODEL_CATALOG.items():
        if spec.repo == repo:
            return key
    return None


def weights_complete(repo: str | None) -> bool:
    """true si los pesos del repo están completos en disco."""
    if not repo:
        return True  # mock / bridge: no hay pesos que esperar
    return inspect_repo(repo).complete


def require_weights(repo: str | None) -> None:
    """Guardián anti-descargas-implícitas para los motores.

    Llamar ANTES de `from_pretrained`: en modo personal, si los pesos no
    están completos, falla rápido con un mensaje accionable en vez de
    bajar GB en silencio durante una generación. En modo compartido no
    hace nada (ahí sí tiene sentido descargar al vuelo).
    """
    if provider_shared() or weights_complete(repo):
        return
    key = key_for_repo(repo)
    where = f"el modelo '{key}'" if key else f"los pesos de '{repo}'"
    raise RuntimeError(
        f"{where} no están descargados. Descargalos primero desde el "
        "panel Tu GPU (/gpu → Modelos del worker → Descargar) y reintentá "
        "la generación."
    )


def predownload_all(ops: "ModelOps") -> list[str]:
    """Lanza la descarga de todo el catálogo con repo (modo compartido).

    Devuelve las claves lanzadas; las que ya están en curso o completas se
    omiten en silencio. Lo llama serve() al arrancar con BM_PROVIDER_MODE.
    """
    launched: list[str] = []
    for key in ops.keys():
        try:
            spec = ops.spec(key)
        except KeyError:
            continue
        if not spec.repo or spec.engine == "v1_bridge":
            continue
        if spec_complete(spec):
            continue
        try:
            ops.start_download(key)
        except ValueError:
            continue  # ya en curso: el hilo existente la termina
        launched.append(key)
    if launched:
        logger.info("[model_ops] pre-descarga (modo compartido): %s",
                    ", ".join(launched))
    return launched

# Extensiones que nunca hacen falta para ejecutar un modelo (documentación y
# media del repo). Los .txt quedan fuera: vocab.txt/tokenizer.txt sí importan.
_DOC_EXTS = {".md", ".markdown", ".rst", ".png", ".jpg", ".jpeg", ".gif",
             ".webp", ".svg", ".bmp"}
_DOC_NAMES = {
    ".gitattributes", ".gitignore", "license", "license.md", "license.txt",
    "license_mit.md", "license_apache2.txt", "notice", "notice.txt",
    "code_of_conduct.md", "contributing.md", "authors.md",
}


class DownloadCancelled(BaseException):
    """Abort de descarga pedido por el usuario.

    Deriva de `BaseException` a propósito: debe atravesar los
    `except Exception` internos de huggingface_hub (que reintentan) y llegar
    entero hasta `snapshot_download`.
    """


@dataclass
class ModelState:
    """Estado de un modelo (paralelo a ModelInfo / ModelOperationResponse)."""

    key: str
    state: str = IDLE
    progress: float = 0.0          # 0..100
    bytes_downloaded: int = 0      # bytes de pesos ya en disco
    total_bytes: int = 0           # bytes totales (0 si se desconocen)
    error: str = ""                # último error de descarga/borrado
    downloaded: bool = False       # pesos completos en disco
    downloading: bool = False       # descarga en curso ahora mismo
    size_bytes: int = 0            # bytes ocupados en disco


@dataclass
class RepoStats:
    """Foto de la caché local de un repo."""

    on_disk: int = 0               # bytes ocupados en disco (directorio entero)
    committed: int = 0             # pesos requeridos COMPLETOS en disco
    partial_bytes: int = 0         # de esos pesos, bytes a medio bajar
    partial_disk_bytes: int = 0    # TODOS los bytes a medio bajar del repo
    downloaded: int = 0            # committed + partial_bytes (intento vivo)
    total: int = 0                 # bytes de pesos requeridos
    complete: bool = False
    has_files: bool = False        # hay algún snapshot en disco
    partial: bool = False          # hay ficheros a medio bajar


@dataclass
class _Op:
    """Registro interno de la última operación sobre una clave."""

    state: str = IDLE
    error: str = ""
    total_bytes: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


def _is_doc(name: str) -> bool:
    """true si el fichero del repo es documentación (no requerido para correr)."""
    base = name.rsplit("/", 1)[-1].lower()
    if base in _DOC_NAMES:
        return True
    return os.path.splitext(base)[1] in _DOC_EXTS


def repo_cache_dir(repo: str | None) -> str | None:
    """Directorio de caché HF del repo (`models--org--name`), si tiene repo."""
    if not repo:
        return None
    return os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))


# Manifiesto propio de ficheros requeridos (nombre → bytes).
#
# huggingface_hub 0.x (el que fija requirements.txt) NO escribe `trees/*.json`
# en la caché, así que sin manifiesto no hay forma local de saber si a un repo
# le falta un shard: la heurística vieja daba "descargado" con que existiera
# algún .safetensors, y una descarga cortada por disco lleno quedaba "Listo".
_MANIFEST_NAME = ".synapta-manifest.json"
# Margen de disco que se deja libre al pre-chequear una descarga.
_DISK_MARGIN_BYTES = 1024 ** 3


def _pattern_tag(ignore: tuple[str, ...] = (),
                 allow: tuple[str, ...] = ()) -> str:
    """Sufijo del manifiesto para variantes del mismo repo.

    Dos modelos pueden compartir un repo con recortes distintos (el Wan GGUF
    usa el repo base sin su transformer; el Wan completo lo usa entero). Un
    único manifiesto por repo haría que uno viera completo al otro. Sin
    patrones se conserva el nombre viejo (cachés ya existentes).
    """
    if not ignore and not allow:
        return ""
    crudo = "|".join(ignore) + "||" + "|".join(allow)
    return hashlib.sha1(crudo.encode("utf-8")).hexdigest()[:8]


def _manifest_path(cache_dir: str, ignore: tuple[str, ...] = (),
                  allow: tuple[str, ...] = ()) -> str:
    tag = _pattern_tag(ignore, allow)
    name = f".synapta-manifest-{tag}.json" if tag else _MANIFEST_NAME
    return os.path.join(cache_dir, name)


def _read_manifest(cache_dir: str, ignore: tuple[str, ...] = (),
                   allow: tuple[str, ...] = ()) -> dict | None:
    """Manifiesto `{nombre: bytes}` del repo, o None si no existe."""
    paths = [_manifest_path(cache_dir, ignore, allow)]
    if _pattern_tag(ignore, allow):
        # Caché descargada antes de separar manifiestos por patrón.
        paths.append(_manifest_path(cache_dir))
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        files = data.get("files") if isinstance(data, dict) else None
        if isinstance(files, dict):
            return files
    return None


def _write_manifest(cache_dir: str | None, files: dict[str, int],
                    ignore: tuple[str, ...] = (),
                    allow: tuple[str, ...] = ()) -> None:
    """Guarda el manifiesto de forma atómica (best-effort)."""
    if not cache_dir or not files:
        return
    target = _manifest_path(cache_dir, ignore, allow)
    tmp = target + ".tmp"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"files": files}, fh)
        os.replace(tmp, target)
    except OSError as exc:  # noqa: BLE001 — sin manifiesto se usa la heurística
        logger.debug("[model_ops] no pude escribir el manifiesto de %s: %s",
                     cache_dir, exc)


def ignore_patterns_for(repo: str | None) -> tuple[str, ...]:
    """Patrones que el motor de ese repo no necesita (ModelSpec)."""
    if not repo:
        return ()
    for spec in MODEL_CATALOG.values():
        if spec.repo == repo:
            return tuple(spec.ignore_patterns or ())
    return ()


def _matches_any(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def remote_required_files(repo: str | None,
                          ignore: tuple[str, ...] | None = None,
                          allow: tuple[str, ...] = ()) -> dict[str, int]:
    """Ficheros que el motor necesita, con su tamaño, según Hugging Face.

    Excluye documentación y los patrones `ignore_patterns` del catálogo (o los
    explícitos, p. ej. el repo base de un GGUF). `allow`, si viene, deja sólo
    los ficheros que cumplen algún patrón. Es la lista que se guarda como
    manifiesto al empezar la descarga: con ella se detecta si falta un shard y
    se calcula el espacio real en disco. Si no hay red (o el repo es privado),
    devuelve {} y el llamador sigue como antes.
    """
    if not repo:
        return {}
    ignore = ignore_patterns_for(repo) if ignore is None else tuple(ignore)
    allow = tuple(allow)
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, files_metadata=True)
    except Exception as exc:  # noqa: BLE001 — sin red/privado: lista desconocida
        logger.debug("[model_ops] ficheros remotos de %s no disponibles: %s",
                     repo, exc)
        return {}
    files: dict[str, int] = {}
    for sib in getattr(info, "siblings", None) or []:
        name = str(getattr(sib, "rfilename", "") or "")
        if not name or _is_doc(name) or _matches_any(name, ignore):
            continue
        if allow and not _matches_any(name, allow):
            continue
        try:
            files[name] = int(getattr(sib, "size", 0) or 0)
        except (TypeError, ValueError):
            files[name] = 0
    return files


def _snapshot_present_files(repo: str | None,
                            ignore: tuple[str, ...] | None = None,
                            allow: tuple[str, ...] = ()) -> dict[str, int]:
    """Ficheros reales del snapshot en disco (sin docs ni ramas ignoradas)."""
    d = repo_cache_dir(repo)
    if d is None:
        return {}
    ignore = ignore_patterns_for(repo) if ignore is None else tuple(ignore)
    allow = tuple(allow)
    files: dict[str, int] = {}
    snap_dir = os.path.join(d, "snapshots")
    if not os.path.isdir(snap_dir):
        return {}
    for rev in os.listdir(snap_dir):
        rev_dir = os.path.join(snap_dir, rev)
        if not os.path.isdir(rev_dir):
            continue
        for root, _dirs, names in os.walk(rev_dir):
            for f in names:
                path = os.path.join(root, f)
                rel = os.path.relpath(path, rev_dir).replace(os.sep, "/")
                if _is_doc(rel) or _matches_any(rel, ignore):
                    continue
                if allow and not _matches_any(rel, allow):
                    continue
                try:
                    files[rel] = os.path.getsize(path)
                except OSError:
                    continue
    return files


def weights_size_bytes(repo: str | None) -> int:
    """Bytes de los pesos del repo EN DISCO (cada archivo real una sola vez).

    Es la medida que usa el guardia de memoria antes de cargar: el catálogo
    sólo declara VRAM estimada (Wan-1.3B dice 6 GB) y en CPU el pipeline vive
    entero en RAM, así que el peso en disco es el único dato honesto. Se
    cuenta `blobs/`: en Windows el snapshot es un hardlink del blob y sumar el
    directorio completo duplicaba el tamaño.
    """
    d = repo_cache_dir(repo)
    if d is None or not os.path.isdir(d):
        return 0
    blobs = os.path.join(d, "blobs")
    return _dir_size(blobs if os.path.isdir(blobs) else d)


def _read_tree(d: str) -> dict | None:
    """Árbol del repo guardado por huggingface (`trees/<commit>.json`)."""
    tree_dir = os.path.join(d, "trees")
    if not os.path.isdir(tree_dir):
        return None
    for name in sorted(os.listdir(tree_dir)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(tree_dir, name), encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        files = data.get("files") if isinstance(data, dict) else None
        if isinstance(files, dict):
            return files
    return None


def _index_shards_present(snap_dir: str, present: dict[str, int]) -> bool:
    """false si un `*.index.json` apunta a shards que no están en disco.

    Sin manifiesto ni árbol (caché vieja o compartida con otra variante del
    repo), este chequeo detecta una descarga incompleta: el index del
    transformer sigue en disco aunque sus shards se hayan ignorado.
    """
    indexes = [name for name in present if name.endswith(".index.json")]
    if not indexes:
        return True
    for rev in os.listdir(snap_dir):
        rev_dir = os.path.join(snap_dir, rev)
        if not os.path.isdir(rev_dir):
            continue
        for name in indexes:
            try:
                with open(os.path.join(rev_dir, name), encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            weight_map = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(weight_map, dict):
                continue
            # El weight_map usa rutas relativas al directorio del index
            # (`diffusion_pytorch_model-00001...`, no `transformer/...`).
            folder = os.path.dirname(name)
            for shard in weight_map.values():
                if not isinstance(shard, str) or _is_doc(shard):
                    continue
                rel = f"{folder}/{shard}" if folder else shard
                if rel not in present:
                    return False
    return True


def inspect_repo(repo: str | None,
                 ignore: tuple[str, ...] | None = None,
                 allow: tuple[str, ...] = ()) -> RepoStats:
    """Lee la caché local del repo: tamaño, progreso y completitud."""
    d = repo_cache_dir(repo)
    stats = RepoStats()
    if d is None or not os.path.isdir(d):
        return stats
    ignore = ignore_patterns_for(repo) if ignore is None else tuple(ignore)
    allow = tuple(allow)

    tree = _read_manifest(d, ignore, allow) or _read_tree(d)
    required: dict[str, tuple[int, str]] = {}
    if tree:
        for name, meta in tree.items():
            if _is_doc(name) or _matches_any(name, ignore):
                continue
            if allow and not _matches_any(name, allow):
                continue
            if isinstance(meta, dict):
                try:
                    size = int(meta.get("size") or 0)
                except (TypeError, ValueError):
                    size = 0
                blob = str(meta.get("blob_id") or "")
            else:
                # Manifiesto propio: el valor es el tamaño en bytes.
                try:
                    size = int(meta or 0)
                except (TypeError, ValueError):
                    size = 0
                blob = ""
            required[name] = (size, blob)

    # Snapshot: rutas relativas presentes (unión de todas las revisiones).
    present: dict[str, int] = {}
    snap_dir = os.path.join(d, "snapshots")
    if os.path.isdir(snap_dir):
        for rev in os.listdir(snap_dir):
            rev_dir = os.path.join(snap_dir, rev)
            if not os.path.isdir(rev_dir):
                continue
            for root, _dirs, files in os.walk(rev_dir):
                for f in files:
                    path = os.path.join(root, f)
                    rel = os.path.relpath(path, rev_dir).replace(os.sep, "/")
                    try:
                        present[rel] = os.path.getsize(path)
                    except OSError:
                        continue
    stats.has_files = bool(present)
    stats.on_disk = _dir_size(d)

    # Descargas a medio terminar: blobs/<blob_id>.<x>.incomplete
    partial: dict[str, int] = {}
    complete_blobs = 0
    blobs_dir = os.path.join(d, "blobs")
    if os.path.isdir(blobs_dir):
        for f in os.listdir(blobs_dir):
            try:
                size = os.path.getsize(os.path.join(blobs_dir, f))
            except OSError:
                continue
            if not f.endswith(".incomplete"):
                complete_blobs += size
                continue
            partial[f.split(".", 1)[0]] = size
            stats.partial_disk_bytes += size
            stats.partial = True

    if required:
        stats.total = sum(size for size, _blob in required.values())
        missing = False
        for name, (_size, blob) in required.items():
            if name in present:
                stats.committed += present[name]
                continue
            # ¿Está bajándose todavía (blob a medio terminar)?
            if blob and blob in partial:
                stats.partial_bytes += partial[blob]
            else:
                missing = True
        if not any(blob for _size, blob in required.values()):
            # Manifiesto sin blob_id: el .incomplete vivo no se puede mapear a
            # un fichero; se cuentan sus bytes sin pasarse de lo que falta.
            pending = max(0, stats.total - stats.committed)
            stats.partial_bytes = min(stats.partial_disk_bytes, pending)
        stats.downloaded = stats.committed + stats.partial_bytes
        stats.complete = stats.has_files and not missing and not stats.partial
    else:
        # Sin árbol (caché de versiones viejas): heurística — hay snapshot,
        # no hay .incomplete y hay algún peso. El total se desconoce. Los bytes
        # a medio bajar quedan fuera del "descargado": son restos.
        # Se cuentan desde `blobs` y una sola vez: en Windows el snapshot
        # apunta al blob, así que sumar el directorio entero duplicaba el peso
        # (57 GB mostrados para un repo de 29 GB).
        stats.committed = (
            complete_blobs
            if complete_blobs
            else max(0, stats.on_disk - stats.partial_disk_bytes)
        )
        stats.partial_bytes = stats.partial_disk_bytes
        stats.downloaded = stats.committed + stats.partial_bytes
        stats.complete = (
            stats.has_files
            and not stats.partial
            and _index_shards_present(snap_dir, present)
            and any(
                os.path.splitext(name)[1].lower() in
                {".safetensors", ".bin", ".pt", ".ckpt", ".gguf", ".onnx", ".npz"}
                for name in present
            )
        )
    return stats


def spec_repos(spec: ModelSpec) -> list[tuple[str, tuple[str, ...],
                                                 tuple[str, ...]]]:
    """Repos que un modelo necesita: (repo, ignore, allow), base primero."""
    repos: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    if spec.base_repo:
        repos.append((spec.base_repo, tuple(spec.base_ignore_patterns or ()),
                      ()))
    if spec.repo:
        repos.append((spec.repo, tuple(spec.ignore_patterns or ()),
                      tuple(spec.allow_patterns or ())))
    return repos


def inspect_spec(spec: ModelSpec) -> RepoStats:
    """Suma el estado de todos los repos del modelo (GGUF + base)."""
    total = RepoStats()
    repos = spec_repos(spec)
    if not repos:
        return total
    total.complete = True
    for repo, ignore, allow in repos:
        stats = inspect_repo(repo, ignore, allow)
        total.on_disk += stats.on_disk
        total.committed += stats.committed
        total.partial_bytes += stats.partial_bytes
        total.partial_disk_bytes += stats.partial_disk_bytes
        total.downloaded += stats.downloaded
        total.total += stats.total
        total.has_files = total.has_files or stats.has_files
        total.partial = total.partial or stats.partial
        total.complete = total.complete and stats.complete
    return total


def spec_complete(spec: ModelSpec) -> bool:
    """true si TODOS los repos del modelo están completos."""
    return inspect_spec(spec).complete


def weights_spec_bytes(spec: ModelSpec) -> int:
    """Bytes de pesos en disco de todos los repos del modelo."""
    return sum(weights_size_bytes(repo) for repo, _i, _a in spec_repos(spec))


def require_spec_weights(spec: ModelSpec) -> None:
    """Como `require_weights`, pero exige también los repos base del GGUF."""
    if provider_shared() or spec_complete(spec):
        return
    raise RuntimeError(
        f"el modelo '{spec.key}' no está descargado. Descargalo primero "
        "desde el panel Tu GPU (/gpu → Modelos del worker → Descargar) y "
        "reintentá la generación."
    )


def local_repo_file(repo: str | None, filename: str) -> str:
    """Ruta local de un fichero del repo (caché HF), o "" si no está."""
    d = repo_cache_dir(repo)
    if d is None:
        return ""
    snap_dir = os.path.join(d, "snapshots")
    if not os.path.isdir(snap_dir):
        return ""
    for rev in os.listdir(snap_dir):
        path = os.path.join(snap_dir, rev, filename)
        if os.path.isfile(path):
            return path
    return ""


def gguf_transformer_path(spec: ModelSpec) -> str:
    """Fichero .gguf del modelo (primer `allow_patterns`), o error claro."""
    name = next((p for p in (spec.allow_patterns or ())
                 if str(p).lower().endswith(".gguf")), "")
    if not name:
        raise RuntimeError(
            f"el modelo '{spec.key}' no declara un fichero .gguf en "
            "allow_patterns"
        )
    path = local_repo_file(spec.repo, name)
    if not path:
        raise RuntimeError(
            f"no encontré {name} en la caché de '{spec.repo}'. Descargalo "
            "desde el panel Tu GPU (/gpu → Modelos del worker → Descargar)."
        )
    return path


def _dir_size(path: str) -> int:
    """Bytes ocupados en disco, contando hardlinks/symlinks una sola vez.

    huggingface_hub crea el archivo del snapshot como enlace al blob: sumar
    las dos rutas (lo que hacía `getsize` por archivo) duplicaba el peso real
    del modelo en el panel.
    """
    total = 0
    seen: set[tuple[int, int]] = set()
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            # `st_ino == 0` (sin identidad de archivo): no se puede deduplicar.
            if st.st_ino:
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += st.st_size
    return total


def remote_total_bytes(repo: str | None,
                       ignore: tuple[str, ...] | None = None,
                       allow: tuple[str, ...] = ()) -> int:
    """Bytes totales que pesa el repo según Hugging Face (0 si no se sabe).

    Cuenta sólo lo que el motor necesita (sin docs ni ramas ignoradas: para
    MiniMax-H3 son ~125 GiB, no los 464 GB del repo entero).
    """
    if ignore is None and not allow:
        return sum(remote_required_files(repo).values())
    return sum(remote_required_files(repo, ignore, allow).values())


# Contador de abortos de transferencias: `cancel()` corta las transferencias
# Xet de TODO el proceso (es el mismo mecanismo que usa Ctrl-C; hf_xet no
# ofrece aborto por descarga), así que un intento que muere justo después de
# un aborto ajeno sabe —comparando este contador— que no falló él.
_abort_lock = threading.Lock()
_abort_epoch = 0


def _abort_inflight_transfers() -> bool:
    """Corta las transferencias Xet en vuelo (lo que hace un Ctrl-C).

    La cancelación por la barra de tqdm sólo llega donde hay updates de bytes;
    en el camino Xet los mueve Rust y el hilo se queda bloqueado en
    `wait_to_finish`, así que sin esto la descarga seguía bajando después de
    apretar Cancelar. Devuelve true si pudo pedir el aborto.
    """
    global _abort_epoch
    try:
        # huggingface_hub lo expone para su propio `except KeyboardInterrupt`:
        # vive en un módulo privado porque es del motor Xet, no de la API.
        from huggingface_hub.utils._xet import abort_xet_session  # type: ignore
    except Exception:  # noqa: BLE001 — sin hf_xet (o módulo movido) no hay nada
        return False
    with _abort_lock:
        _abort_epoch += 1
    try:
        abort_xet_session()
    except Exception as exc:  # noqa: BLE001 — sin sesión viva no hay nada que abortar
        logger.debug("[model_ops] no pude abortar la sesión Xet: %s", exc)
        return False
    return True


def purge_partial_downloads(repo: str | None) -> int:
    """Borra los `.incomplete` que dejó un intento que ya no corre (bytes).

    huggingface_hub 1.33 baja cada archivo a un temporal único
    (`<etag>.<uuid>.incomplete`) que borra él mismo al fallar, así que lo que
    queda acá es de intentos que murieron sin poder limpiar (corte de luz, kill
    del proceso). Como el nombre es único por intento NO se reanudan: sólo
    ocupan disco y hacían que el panel contara tamaño y porcentaje de restos
    viejos. Los archivos completos (blobs + snapshots) no se tocan.
    """
    d = repo_cache_dir(repo)
    if d is None:
        return 0
    blobs = os.path.join(d, "blobs")
    if not os.path.isdir(blobs):
        return 0
    freed = 0
    for name in os.listdir(blobs):
        if not name.endswith(".incomplete"):
            continue
        path = os.path.join(blobs, name)
        try:
            freed += os.path.getsize(path)
            os.remove(path)
        except OSError:
            # En uso por otro proceso (Windows no deja borrar un archivo
            # abierto) o ya se fue: es best-effort, no frenamos la descarga.
            continue
    if freed:
        logger.info("[model_ops] %s: %d bytes de descargas sin terminar "
                    "descartados", repo, freed)
    return freed


def _download_error_text(repo: str | None, exc: BaseException) -> str:
    """Mensaje accionable para los fallos habituales de descarga.

    La UI muestra `download_error` tal cual: un GatedRepoError en inglés con
    la Request ID no le dice al usuario qué hacer. Los repos restringidos
    (p.ej. Lightricks/LTX-2.5-Diffusers) se explican con la licencia y el
    token; el disco lleno y el 401/403 también.
    """
    tipo = type(exc).__name__
    low = f"{tipo}: {exc}".lower()
    if (tipo == "GatedRepoError" or "gated repo" in low
            or "must have access" in low or "is restricted" in low):
        token_path = ""
        try:
            from huggingface_hub.constants import HF_TOKEN_PATH

            token_path = HF_TOKEN_PATH
        except Exception:  # noqa: BLE001 — sólo es un detalle del mensaje
            pass
        where = f" o el archivo {token_path}" if token_path else ""
        return (
            f"acceso restringido: el repo {repo} es de Hugging Face gated. "
            f"Aceptá la licencia en https://huggingface.co/{repo} e iniciá "
            f"sesión con un token (variable HF_TOKEN{where}). Después "
            "reintentá la descarga."
        )
    if tipo == "RepositoryNotFoundError" or "repository not found" in low:
        return (
            f"el repo {repo} no existe o no es público en Hugging Face: "
            "revisá el nombre del repo o iniciá sesión con un token (HF_TOKEN) "
            "si es privado."
        )
    if "os error 112" in low or "no space left" in low or "not enough space" in low:
        return (
            f"espacio insuficiente en disco al descargar {repo}: liberá "
            "espacio y reintentá."
        )
    if tipo == "HfHubHTTPError" and "401" in low:
        return (
            "Hugging Face rechazó las credenciales (token inválido o "
            "vencido): renová el token en HF_TOKEN y reintentá."
        )
    if tipo == "HfHubHTTPError" and "403" in low:
        return (
            f"Hugging Face denegó el acceso a {repo} (403): revisá que tu "
            "cuenta tenga permiso y reintentá."
        )
    return f"{tipo}: {exc}"


def _bars_disabled() -> bool:
    """respeta HF_HUB_DISABLE_PROGRESS_BARS y la ausencia de TTY."""
    if os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "").lower() in (
        "1", "true", "yes",
    ):
        return True
    try:
        return not sys.stderr.isatty()
    except Exception:  # stderr sin isatty: mejor no imprimir barras
        return True


def progress_tqdm(cancel: threading.Event):
    """Clase tqdm que aborta la descarga en cuanto se pide cancelar.

    huggingface la recibe como `tqdm_class` de snapshot_download: cada update
    de bytes (y cada refresco/apertura de barra) revisa el evento. Al no
    venir del paquete huggingface_hub, `_create_progress_bar` no le inyecta
    `disable`/`name`: la clase decide sus propios defaults.
    """
    from tqdm import tqdm  # import tardío: sólo hace falta al descargar

    class _CancelTqdm(tqdm):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("disable", _bars_disabled())
            kwargs.pop("name", None)  # por si huggingface cambia el contrato
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if cancel.is_set():
                raise DownloadCancelled()
            return super().update(n)

        def refresh(self, *args, **kwargs):
            if cancel.is_set():
                raise DownloadCancelled()
            return super().refresh(*args, **kwargs)

        def set_postfix_str(self, *args, **kwargs):
            if cancel.is_set():
                raise DownloadCancelled()
            return super().set_postfix_str(*args, **kwargs)

    return _CancelTqdm


class ModelOps:
    """Descarga/borrado de pesos por clave, en hilos aparte del gRPC."""

    def __init__(self) -> None:
        # RLock: los métodos internos se anidan (p.ej. snapshot llama a _op).
        self._lock = threading.RLock()
        self._ops: dict[str, _Op] = {}

    # ── catálogo ───────────────────────────────────────────────────────
    @staticmethod
    def spec(key: str) -> ModelSpec:
        """Spec del modelo; KeyError si la clave no existe en el catálogo."""
        spec = MODEL_CATALOG.get(key)
        if spec is None:
            raise KeyError(key)
        return spec

    @staticmethod
    def keys() -> list[str]:
        return list(MODEL_CATALOG)

    # ── lectura ────────────────────────────────────────────────────────
    def snapshot(self, key: str) -> ModelState:
        """Estado actual de una clave (lectura barata de disco + memoria)."""
        spec = self.spec(key)
        stats = inspect_spec(spec)

        with self._lock:
            op = self._op(key)
            state, error, total = op.state, op.error, op.total_bytes
            running = self._running(op)

        model = ModelState(key=key)
        model.downloaded = stats.complete
        model.downloading = running
        # Tamaño y porcentaje cuentan lo que este modelo tiene de verdad: los
        # pesos completos y, sólo mientras la descarga está viva, los bytes a
        # medio bajar de ESE intento. Los restos de intentos que ya no corren
        # (o que murieron) se excluyen y se borran al parar.
        live = stats.downloaded if running else stats.committed
        model.bytes_downloaded = live
        model.total_bytes = total or stats.total
        model.size_bytes = live

        if running:
            model.state = DOWNLOADING
        elif state == FAILED and error:
            model.state = FAILED
            model.error = error
        elif stats.complete:
            model.state = READY
        else:
            model.state = IDLE

        if model.state == READY:
            model.progress = 100.0
        elif model.total_bytes > 0:
            model.progress = min(
                99.9, 100.0 * model.bytes_downloaded / model.total_bytes
            )
        return model

    def states(self, key: str = "") -> list[ModelState]:
        """Estado de una clave o de todo el catálogo (clave vacía)."""
        keys = [key] if key else self.keys()
        return [self.snapshot(k) for k in keys]

    def disk_total(self) -> int:
        """Bytes de pesos en disco de todo el catálogo (GetModelState)."""
        total = 0
        seen: set[str] = set()
        for key in self.keys():
            for repo, _ignore, _allow in spec_repos(self.spec(key)):
                d = repo_cache_dir(repo)
                if not d or d in seen:
                    continue  # repos compartidos (GGUF + base): contar una vez
                seen.add(d)
                total += inspect_repo(repo).on_disk
        return total

    def refresh_missing_manifests(self) -> None:
        """Completa el manifiesto de cachés viejas sin descargar nada.

        huggingface_hub 0.x no escribe `trees/*.json`; sin manifiesto una caché
        a medias (p.ej. una descarga cortada por disco lleno) se veía como
        "Listo". Se consulta en segundo plano la lista remota de cada repo con
        caché local y se guarda el manifiesto; sin red no cambia nada.
        """
        for key in self.keys():
            try:
                spec = self.spec(key)
            except KeyError:
                continue
            if not spec.repo or spec.engine == "v1_bridge":
                continue
            for repo, ignore, allow in spec_repos(spec):
                d = repo_cache_dir(repo)
                if (not d or not os.path.isdir(d)
                        or os.path.exists(_manifest_path(d, ignore, allow))):
                    continue
                threading.Thread(
                    target=self._write_remote_manifest,
                    args=(repo, d, ignore, allow),
                    name=f"manifest-{key}",
                    daemon=True,
                ).start()

    @staticmethod
    def _write_remote_manifest(repo: str, cache_dir: str,
                               ignore: tuple[str, ...] = (),
                               allow: tuple[str, ...] = ()) -> None:
        try:
            if ignore or allow:
                required = remote_required_files(repo, ignore, allow)
            else:
                required = remote_required_files(repo)
            if required and os.path.isdir(cache_dir):
                _write_manifest(cache_dir, required, ignore, allow)
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.debug("[model_ops] manifiesto de %s no disponible: %s",
                         repo, exc)

    # ── descarga ───────────────────────────────────────────────────────
    def start_download(self, key: str) -> ModelState:
        """Lanza la descarga de los pesos en un hilo daemon."""
        spec = self.spec(key)
        if not spec.repo:
            raise ValueError("este modelo no tiene pesos descargables (motor mock)")
        if spec.engine == "v1_bridge":
            raise ValueError(
                "este modelo corre por el bridge V1: sus pesos se sirven de un "
                "volumen montado, no se descargan de Hugging Face"
            )

        with self._lock:
            op = self._op(key, create=True)
            if self._running(op):
                raise ValueError(
                    "ya hay una descarga en curso para este modelo"
                )
            # Arrancar limpio: los restos de un intento muerto no se reanudan y
            # sólo inflarían el tamaño/porcentaje que reporta el panel.
            for repo, _ignore, _allow in spec_repos(spec):
                purge_partial_downloads(repo)
            op.state = DOWNLOADING
            op.error = ""
            op.cancel = threading.Event()
            thread = threading.Thread(
                target=self._download,
                args=(key, spec, op),
                name=f"model-download-{key}",
                daemon=True,
            )
            op.thread = thread

        thread.start()
        logger.info("[model_ops] descarga iniciada: %s (%s)", key, spec.repo)
        return self.snapshot(key)

    def cancel(self, key: str) -> ModelState:
        """Aborta la descarga en curso y espera (máx. 2 s) a que pare."""
        self.spec(key)
        with self._lock:
            op = self._op(key, create=True)
            running = self._running(op)
            if running:
                op.cancel.set()
            thread = op.thread

        if not running:
            state = self.snapshot(key)
            state.error = "no hay ninguna descarga en curso para este modelo"
            return state

        # Doble vía: la barra de progreso aborta los caminos que pasan por ella
        # (HTTP) y el aborto de la sesión Xet corta lo que mueve Rust.
        aborted = _abort_inflight_transfers()
        if thread is not None:
            thread.join(_CANCEL_GRACE_S)
        with self._lock:
            still_running = self._running(op)
        if still_running:
            logger.warning("[model_ops] %s sigue transfiriendo "
                           "%s después de cancelar; el panel lo muestra "
                           "hasta que pare", key,
                           "tras el aborto de Xet" if aborted else "(sin Xet)")
        return self.snapshot(key)

    def _download(self, key: str, spec: ModelSpec, op: _Op) -> None:
        def finish(state: str, error: str = "") -> None:
            with self._lock:
                op.state, op.error = state, error

        # El total sale del árbol local (o del manifiesto); si todavía no
        # existe, total=0 y el progreso sólo se conoce al terminar.
        with self._lock:
            op.total_bytes = inspect_spec(spec).total
            epoch = _abort_epoch

        # Un modelo puede necesitar varios repos (GGUF + componentes base):
        # cada uno con sus patrones y su manifiesto.
        plans: list[tuple[str, str | None, tuple[str, ...],
                          tuple[str, ...], dict[str, int]]] = []
        remote_total = 0
        for repo, ignore, allow in spec_repos(spec):
            cache_dir = repo_cache_dir(repo)
            if ignore or allow:
                required = remote_required_files(repo, ignore, allow)
            else:
                required = remote_required_files(repo)
            plans.append((repo, cache_dir, ignore, allow, required))
            remote_total += sum(required.values())
        any_required = any(plan[4] for plan in plans)
        if not any_required:
            remote_total = remote_total_bytes(spec.repo)
        if remote_total:
            with self._lock:
                op.total_bytes = max(op.total_bytes, remote_total)

        # Pre-chequeo de disco: se falla claro antes de seguir bajando y no se
        # llena el disco a mitad de una descarga de cientos de GB.
        if any_required:
            committed = inspect_spec(spec).committed
            missing = max(0, remote_total - committed)
            try:
                free = shutil.disk_usage(HF_HUB_CACHE).free
            except OSError:
                free = None
            if free is not None and missing and free < missing + _DISK_MARGIN_BYTES:
                msg = (
                    f"espacio insuficiente en disco para '{spec.label}': faltan "
                    f"~{missing / 1024**3:.1f} GB y hay {free / 1024**3:.1f} GB "
                    "libres. Liberá espacio o elegí un modelo más chico."
                )
                logger.warning("[model_ops] %s", msg)
                finish(FAILED, msg)
                return

        for repo, cache_dir, ignore, allow, required in plans:
            if op.cancel.is_set():
                self._stopped(key, spec, op, epoch, cancelled=True)
                return
            if required:
                _write_manifest(cache_dir, required, ignore, allow)
            kwargs: dict[str, object] = {}
            if ignore:
                kwargs["ignore_patterns"] = list(ignore)
            if allow:
                kwargs["allow_patterns"] = list(allow)
            try:
                snapshot_download(
                    repo,
                    tqdm_class=progress_tqdm(op.cancel),
                    max_workers=_DOWNLOAD_WORKERS,
                    **kwargs,
                )
            except DownloadCancelled:
                self._stopped(key, spec, op, epoch, cancelled=True)
                return
            except BaseException as exc:  # noqa: BLE001 — ver _stopped()
                self._stopped(key, spec, op, epoch, exc=exc)
                return

        finish(IDLE)
        # Un intento muerto pudo dejar `.incomplete` atrás: si el modelo quedó
        # descargado, esos restos no tienen por qué ocupar disco ni contarse.
        for repo, cache_dir, ignore, allow, required in plans:
            purge_partial_downloads(repo)
            if not required:
                # Sin lista remota (p.ej. caché nueva sin red): el manifiesto
                # sale de lo que quedó en disco, para validarlo al arrancar.
                _write_manifest(cache_dir, _snapshot_present_files(repo, ignore, allow),
                                ignore, allow)
        stats = inspect_spec(spec)
        logger.info("[model_ops] %s descargado (%d bytes)", key, stats.on_disk)

    def _stopped(self, key: str, spec: ModelSpec, op: _Op, epoch: int,
                 exc: BaseException | None = None,
                 cancelled: bool = False) -> None:
        """Cierra un intento que terminó antes de tiempo y limpia sus restos.

        Atrapa `BaseException` (y no `Exception`) porque el aborto de las
        transferencias Xet —lo que dispara `cancel()`— no viaja como error
        normal: puede llegar como `KeyboardInterrupt`, el mismo camino que usa
        Ctrl-C en huggingface_hub.
        """
        with self._lock:
            cancelled = cancelled or op.cancel.is_set()
            # `cancel()` aborta las transferencias Xet de TODO el proceso: un
            # intento ajeno que muere por ese aborto no falló, así que vuelve a
            # "sin descargar" (reintentable) en vez de quedar en error.
            interrupted = not cancelled and _abort_epoch != epoch
            op.state = IDLE if (cancelled or interrupted) else FAILED
            op.error = "" if (cancelled or interrupted) else (
                _download_error_text(spec.repo, exc) if exc is not None
                else "descarga interrumpida"
            )

        freed = 0
        for repo, _ignore, _allow in spec_repos(spec):
            freed += purge_partial_downloads(repo)
        if cancelled:
            logger.info("[model_ops] descarga cancelada: %s (%d bytes a medio "
                        "bajar descartados)", key, freed)
        elif interrupted:
            logger.warning("[model_ops] %s interrumpido por la cancelación de "
                           "otro modelo (%s); queda listo para reintentar",
                           key, exc)
        else:
            # Con traza: el estado sólo guarda type+message, y un mensaje
            # suelto ("[Errno 13] Permission denied") no dice si el fallo
            # fue al escribir la caché, al mover el archivo o al bajarlo.
            logger.warning("[model_ops] %s no se pudo descargar: %s", key, exc,
                           exc_info=True)

    # ── borrado ────────────────────────────────────────────────────────
    def delete_all(self) -> tuple[list[str], dict[str, str], int]:
        """Borra los pesos de TODO el catálogo (opción "desinstalar todo").

        Devuelve (borradas, fallidas, bytes_liberados). Las claves sin repo
        (mock) o con descarga en curso no se tocan: van a `fallidas` con el
        motivo, sin abortar el resto.
        """
        deleted: list[str] = []
        failed: dict[str, str] = {}
        freed = 0
        seen: set[str] = set()

        def spec_disk(spec: ModelSpec) -> int:
            """Bytes del modelo, sin contar dos veces un repo compartido."""
            total = 0
            for repo, _ignore, _allow in spec_repos(spec):
                d = repo_cache_dir(repo)
                if not d or d in seen:
                    continue
                seen.add(d)
                total += inspect_repo(repo).on_disk
            return total

        for key in self.keys():
            try:
                spec = self.spec(key)
            except KeyError:
                continue
            if not spec.repo:
                continue  # mock: no ocupa disco, nada que borrar
            on_disk = spec_disk(spec)
            try:
                self.delete(key)
            except ValueError as exc:
                failed[key] = str(exc)
                continue
            freed += on_disk
            deleted.append(key)
        if deleted:
            logger.info("[model_ops] desinstalado todo: %d modelos (%d bytes)",
                        len(deleted), freed)
        return deleted, failed, freed

    def delete(self, key: str) -> ModelState:
        """Borra la caché del repo y libera el disco."""
        spec = self.spec(key)
        if not spec.repo:
            raise ValueError("este modelo no tiene pesos en disco que borrar")

        with self._lock:
            op = self._op(key, create=True)
            if self._running(op):
                raise ValueError(
                    "cancelá la descarga antes de borrar el modelo"
                )

        # Un modelo GGUF también usa su repo base (componentes diffusers):
        # borrar el modelo libera TODO lo que ocupa. Si otro modelo del
        # catálogo comparte el repo base, quedará como "sin descargar".
        freed = 0
        for repo, _ignore, _allow in spec_repos(spec):
            path = repo_cache_dir(repo)
            if not path:
                continue
            freed += inspect_repo(repo).on_disk
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
        with self._lock:
            op.state, op.error = IDLE, ""
            op.total_bytes = 0

        state = self.snapshot(key)
        state.state = DELETED
        state.bytes_downloaded = 0
        logger.info("[model_ops] %s borrado (%d bytes liberados)", key, freed)
        return state

    # ── interno ───────────────────────────────────────────────────────
    def _op(self, key: str, create: bool = False) -> _Op:
        """Registro interno de la clave (siempre bajo self._lock)."""
        op = self._ops.get(key)
        if op is None:
            op = _Op()
            if create:
                self._ops[key] = op
        return op

    @staticmethod
    def _running(op: _Op) -> bool:
        """true si hay una descarga viva para este registro."""
        return bool(
            op.state == DOWNLOADING
            and op.thread is not None
            and op.thread.is_alive()
        )
