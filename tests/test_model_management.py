"""Gestión de pesos del worker: inspección local y RPC nuevas.

Todas las pruebas son herméticas: usan una caché HF temporal y sustituyen
`snapshot_download`, de modo que nunca tocan la red ni descargan pesos.
"""

import dataclasses
import json
import threading
import time

import grpc
import inference_pb2
import pytest

import model_ops
from engines.base import ModelSpec


DEMO_SPEC = ModelSpec(
    key="demo",
    label="Modelo demo",
    engine="diffusers",
    repo="org/demo",
    mode="image",
    pipeline="sd15",
    vram_gb=4,
    family="demo",
)


def use_demo_cache(tmp_path, monkeypatch):
    """Aísla la caché HF y el catálogo en el directorio temporal del test."""
    cache = tmp_path / "hf-cache"
    cache.mkdir()
    monkeypatch.setattr(model_ops, "HF_HUB_CACHE", str(cache))
    monkeypatch.setitem(model_ops.MODEL_CATALOG, "demo", DEMO_SPEC)
    return cache


def use_demo_catalog_only(monkeypatch):
    """Reduce el catálogo visible a la demo: los tests bulk (predownload,
    delete_all) NUNCA deben recorrer ni tocar la caché HF real del equipo
    (50 GB: lento y destructivo)."""
    monkeypatch.setattr(model_ops, "MODEL_CATALOG", {"demo": DEMO_SPEC})


def write_cache_file(cache, *parts, content=b"x" * 16):
    path = cache.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def write_repo_tree(cache, files):
    tree = {
        name: {"size": size, "blob_id": f"{index:064x}"}
        for index, (name, size) in enumerate(files.items())
    }
    write_cache_file(
        cache,
        "models--org--demo",
        "trees",
        "commit.json",
        content=__import__("json").dumps({"files": tree}).encode(),
    )


def wait_for(op_key_done, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if op_key_done():
            return True
        time.sleep(0.02)
    return False


class TestInspectRepo:
    def test_complete_repo_reports_ready(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32, "config.json": 4})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "model.safetensors")
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "config.json")

        ops = model_ops.ModelOps()
        state = ops.snapshot("demo")

        assert state.state == model_ops.READY
        assert state.downloaded is True
        assert state.progress == 100.0
        assert state.total_bytes == 36
        assert state.size_bytes > 0

    def test_partial_blob_is_not_ready(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32, "config.json": 4})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "config.json",
                         content=b"x" * 4)
        write_cache_file(
            cache,
            "models--org--demo",
            "blobs",
            f"{0:064x}.x.incomplete",
            content=b"x" * 8,
        )

        state = model_ops.ModelOps().snapshot("demo")

        assert state.state == model_ops.IDLE
        assert state.downloaded is False
        # El blob a medio bajar es un REST0 de un intento que ya no corre: no
        # cuenta para el porcentaje ni para el tamaño del panel. Sólo los 4
        # bytes del config.json completo están de verdad en disco.
        assert state.bytes_downloaded == 4
        assert state.size_bytes == 4
        assert state.progress == pytest.approx(100.0 * 4 / 36)

    def test_no_tree_counts_blobs_once(self, tmp_path, monkeypatch):
        """Caché sin `trees/*.json`: el peso sale de blobs, no duplicado."""
        cache = use_demo_cache(tmp_path, monkeypatch)
        # El snapshot es un enlace/copia del blob: mismo contenido, dos rutas.
        write_cache_file(cache, "models--org--demo", "blobs", "abc",
                         content=b"x" * 40)
        write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                         "model.safetensors", content=b"x" * 40)

        state = model_ops.ModelOps().snapshot("demo")

        assert state.downloaded is True
        assert state.size_bytes == 40

    def test_progress_uses_remote_total_without_local_tree(self, tmp_path, monkeypatch):
        """Sin árbol local el porcentaje igual avanza: total de Hugging Face."""
        cache = use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(model_ops, "remote_total_bytes", lambda repo: 100)
        stop = threading.Event()

        def alive(repo, tqdm_class=None, max_workers=None):
            write_cache_file(cache, "models--org--demo", "blobs", "abc",
                             content=b"x" * 25)
            write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                             "model.safetensors", content=b"x" * 25)
            stop.wait(5)

        monkeypatch.setattr(model_ops, "snapshot_download", alive)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        blobs = cache / "models--org--demo" / "blobs"
        assert wait_for(lambda: list(blobs.glob("abc")))

        try:
            state = ops.snapshot("demo")

            assert state.downloading is True
            # Peso y porcentaje hablan del mismo total: 25 de 100 bytes.
            assert state.size_bytes == 25
            assert state.progress == pytest.approx(25.0)
        finally:
            stop.set()
            assert wait_for(lambda: not ops._running(ops._ops["demo"]))

    def test_manifest_missing_shard_is_not_ready(self, tmp_path, monkeypatch):
        """Manifiesto con un shard ausente: la caché cortada no está lista."""
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_cache_file(
            cache, "models--org--demo", ".synapta-manifest.json",
            content=json.dumps({"files": {
                "model.safetensors": 32, "config.json": 4,
            }}).encode(),
        )
        write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                         "config.json", content=b"x" * 4)

        state = model_ops.ModelOps().snapshot("demo")

        assert state.state == model_ops.IDLE
        assert state.downloaded is False
        assert state.bytes_downloaded == 4
        assert state.total_bytes == 36

    def test_manifest_complete_repo_reports_ready(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_cache_file(
            cache, "models--org--demo", ".synapta-manifest.json",
            content=json.dumps({"files": {
                "model.safetensors": 32, "config.json": 4,
            }}).encode(),
        )
        write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                         "model.safetensors", content=b"x" * 32)
        write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                         "config.json", content=b"x" * 4)

        state = model_ops.ModelOps().snapshot("demo")

        assert state.state == model_ops.READY
        assert state.downloaded is True
        assert state.progress == 100.0

    def test_index_con_shards_ausentes_no_esta_listo(self, tmp_path, monkeypatch):
        """Repo compartido sin manifiesto: el index delata los shards que faltan."""
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_cache_file(
            cache, "models--org--demo", "snapshots", "rev",
            "transformer/diffusion_pytorch_model.safetensors.index.json",
            content=json.dumps({"weight_map": {
                "a": "diffusion_pytorch_model-00001.safetensors",
                "b": "diffusion_pytorch_model-00002.safetensors",
            }}).encode(),
        )
        write_cache_file(
            cache, "models--org--demo", "snapshots", "rev",
            "transformer/diffusion_pytorch_model-00001.safetensors",
            content=b"x" * 32,
        )

        assert model_ops.inspect_repo("org/demo").complete is False

    def test_unknown_key_raises(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        with pytest.raises(KeyError):
            model_ops.ModelOps().snapshot("missing")


GGUF_SPEC = ModelSpec(
    key="demo-gguf",
    label="Modelo GGUF demo",
    engine="diffusers",
    repo="org/demo-gguf",
    mode="video",
    pipeline="t2v",
    dtype="bfloat16",
    vram_gb=6,
    family="wan2",
    allow_patterns=("model-Q4_K_M.gguf",),
    base_repo="org/demo-base",
    base_ignore_patterns=("transformer/diffusion_pytorch_model*.safetensors",),
)


class TestMultiRepoModel:
    """Modelo GGUF: transformer en un repo y componentes base en otro."""

    def _setup(self, tmp_path, monkeypatch):
        cache = tmp_path / "hf-cache"
        cache.mkdir()
        monkeypatch.setattr(model_ops, "HF_HUB_CACHE", str(cache))
        monkeypatch.setitem(model_ops.MODEL_CATALOG, "demo-gguf", GGUF_SPEC)
        sizes = {
            "org/demo-base": {"text_encoder/model.safetensors": 32},
            "org/demo-gguf": {"model-Q4_K_M.gguf": 16},
        }
        monkeypatch.setattr(
            model_ops, "remote_required_files",
            lambda repo, *args: dict(sizes.get(repo, {})),
        )
        return cache

    @staticmethod
    def _fake_download(cache):
        def fake(repo, tqdm_class=None, max_workers=None, **kwargs):
            if repo == "org/demo-base":
                assert kwargs.get("ignore_patterns") == [
                    "transformer/diffusion_pytorch_model*.safetensors"]
                assert "allow_patterns" not in kwargs
                write_cache_file(
                    cache, "models--org--demo-base", "snapshots", "rev",
                    "text_encoder/model.safetensors", content=b"x" * 32)
            else:
                assert kwargs.get("allow_patterns") == ["model-Q4_K_M.gguf"]
                assert "ignore_patterns" not in kwargs
                write_cache_file(
                    cache, "models--org--demo-gguf", "snapshots", "rev",
                    "model-Q4_K_M.gguf", content=b"x" * 16)
        return fake

    def test_download_baja_ambos_repos_y_suma_el_total(
            self, tmp_path, monkeypatch):
        cache = self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(model_ops, "snapshot_download",
                            self._fake_download(cache))

        ops = model_ops.ModelOps()
        ops.start_download("demo-gguf")
        assert wait_for(lambda: not ops._running(ops._ops["demo-gguf"]))
        state = ops.snapshot("demo-gguf")

        assert state.state == model_ops.READY
        assert state.downloaded is True
        assert state.total_bytes == 48
        assert model_ops.gguf_transformer_path(GGUF_SPEC).endswith(
            "model-Q4_K_M.gguf")

        # Si falta el .gguf, el modelo deja de estar listo: el manifiesto
        # propio de cada repo lo detecta (no lo tapa el repo base).
        (cache / "models--org--demo-gguf" / "snapshots" / "rev"
         / "model-Q4_K_M.gguf").unlink()
        assert ops.snapshot("demo-gguf").downloaded is False

    def test_delete_libera_los_dos_repos(self, tmp_path, monkeypatch):
        cache = self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(model_ops, "snapshot_download",
                            self._fake_download(cache))
        ops = model_ops.ModelOps()
        ops.start_download("demo-gguf")
        assert wait_for(lambda: not ops._running(ops._ops["demo-gguf"]))

        ops.delete("demo-gguf")

        assert not (cache / "models--org--demo-base").exists()
        assert not (cache / "models--org--demo-gguf").exists()


class TestDownloadLifecycle:
    def test_start_download_completes_without_network(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(
            model_ops,
            "snapshot_download",
            lambda repo, tqdm_class=None, max_workers=None: repo,
        )

        ops = model_ops.ModelOps()
        ops.start_download("demo")

        assert ops._ops["demo"].thread is not None
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        finished = ops.snapshot("demo")

        # Sin árbol ni snapshot, el hilo termina sin marcar listo ni fallar.
        assert finished.state == model_ops.IDLE
        assert finished.error == ""

    def test_download_refuses_when_disk_is_full(self, tmp_path, monkeypatch):
        """Sin espacio libre se falla antes de llenar el disco a mitad de bajada."""
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(
            model_ops, "remote_required_files",
            lambda repo: {"model.safetensors": 10 ** 15},
        )
        called = []
        monkeypatch.setattr(
            model_ops, "snapshot_download",
            lambda *a, **kw: called.append(1),
        )

        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        state = ops.snapshot("demo")

        assert not called, "bajó pesos aunque no entraban en disco"
        assert state.state == model_ops.FAILED
        assert "espacio insuficiente" in state.error
        assert state.downloaded is False
        assert state.bytes_downloaded == 0

    def test_download_filters_ignored_paths_and_saves_manifest(
            self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        spec = dataclasses.replace(DEMO_SPEC, ignore_patterns=("extra/*",))
        monkeypatch.setitem(model_ops.MODEL_CATALOG, "demo", spec)
        monkeypatch.setattr(
            model_ops, "remote_required_files",
            lambda repo, *args: {"model.safetensors": 32, "config.json": 4},
        )
        seen = {}

        def fake(repo, tqdm_class=None, max_workers=None, ignore_patterns=None):
            seen["ignore"] = ignore_patterns
            write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                             "model.safetensors", content=b"x" * 32)
            write_cache_file(cache, "models--org--demo", "snapshots", "rev",
                             "config.json", content=b"x" * 4)

        monkeypatch.setattr(model_ops, "snapshot_download", fake)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        state = ops.snapshot("demo")

        assert seen["ignore"] == ["extra/*"]
        assert state.state == model_ops.READY
        assert state.downloaded is True
        assert state.bytes_downloaded == 36

    def test_failed_download_reports_error(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)

        def boom(repo, tqdm_class=None, max_workers=None):
            raise RuntimeError("red caída")

        monkeypatch.setattr(model_ops, "snapshot_download", boom)

        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        state = ops.snapshot("demo")

        assert state.state == model_ops.FAILED
        assert "red caída" in state.error

    def test_gated_repo_error_is_actionable(self, tmp_path, monkeypatch):
        """Un repo con acceso restringido explica licencia y token, no 401 crudo."""
        use_demo_cache(tmp_path, monkeypatch)

        class GatedRepoError(RuntimeError):
            pass

        def gated(repo, tqdm_class=None, max_workers=None):
            raise GatedRepoError(
                "401 Client Error. Cannot access gated repo for url "
                "https://huggingface.co/org/demo/resolve/x/.gitattributes. "
                "Access to model org/demo is restricted."
            )

        monkeypatch.setattr(model_ops, "snapshot_download", gated)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        state = ops.snapshot("demo")

        assert state.state == model_ops.FAILED
        assert "acceso restringido" in state.error
        assert "https://huggingface.co/org/demo" in state.error
        assert "HF_TOKEN" in state.error

    def test_missing_repo_error_is_actionable(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)

        class RepositoryNotFoundError(RuntimeError):
            pass

        def missing(repo, tqdm_class=None, max_workers=None):
            raise RepositoryNotFoundError(
                "401 Client Error. Repository Not Found for url: "
                "https://huggingface.co/api/models/org/demo/revision/main."
            )

        monkeypatch.setattr(model_ops, "snapshot_download", missing)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        state = ops.snapshot("demo")

        assert state.state == model_ops.FAILED
        assert "no existe o no es público" in state.error

    def test_cancel_aborts_progress_bar(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        entered = threading.Event()

        def slow_download(repo, tqdm_class=None, max_workers=None):
            bar = tqdm_class(total=1, desc="cancel-test")
            entered.set()
            deadline = time.time() + 5
            while time.time() < deadline:
                bar.update(1)
                time.sleep(0.01)
            raise AssertionError("la cancelación no abortó la descarga")

        monkeypatch.setattr(model_ops, "snapshot_download", slow_download)

        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert entered.wait(timeout=5)

        cancelled = ops.cancel("demo")

        assert cancelled.error == ""
        assert cancelled.state in {model_ops.IDLE, model_ops.DOWNLOADING}
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        assert ops.snapshot("demo").state == model_ops.IDLE

    def test_live_attempt_counts_its_own_partial_bytes(self, tmp_path, monkeypatch):
        """Mientras la descarga corre, sus bytes a medio bajar SÍ son progreso."""
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32, "config.json": 4})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "config.json",
                         content=b"x" * 4)
        stop = threading.Event()

        def alive(repo, tqdm_class=None, max_workers=None):
            # Los bytes a medio bajar de ESTE intento los escribe la descarga.
            write_cache_file(
                cache, "models--org--demo", "blobs", f"{0:064x}.live.incomplete",
                content=b"x" * 8,
            )
            stop.wait(5)

        monkeypatch.setattr(model_ops, "snapshot_download", alive)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        blobs = cache / "models--org--demo" / "blobs"
        assert wait_for(lambda: list(blobs.glob("*.incomplete")))

        try:
            state = ops.snapshot("demo")

            assert state.downloading is True
            assert state.bytes_downloaded == 4 + 8
            assert state.size_bytes == 4 + 8
            assert state.progress == pytest.approx(100.0 * 12 / 36)
        finally:
            stop.set()
            assert wait_for(lambda: not ops._running(ops._ops["demo"]))

    def test_cancel_stops_a_transfer_that_never_touches_the_bar(self, tmp_path, monkeypatch):
        """Camino Xet: los bytes los mueve Rust y el hilo está bloqueado ahí.

        La barra de tqdm nunca recibe la señal, así que cancelar tiene que
        pedir el aborto de las transferencias en vuelo o la descarga sigue.
        """
        use_demo_cache(tmp_path, monkeypatch)
        aborts: list[int] = []

        def fake_abort() -> bool:
            aborts.append(1)
            return True

        monkeypatch.setattr(model_ops, "_abort_inflight_transfers", fake_abort)

        def xet_download(repo, tqdm_class=None, max_workers=None):
            deadline = time.time() + 5
            while time.time() < deadline:
                if aborts:
                    # El aborto de Xet sale por el camino de Ctrl-C.
                    raise KeyboardInterrupt("transferencia abortada")
                time.sleep(0.01)
            raise AssertionError("la cancelación no cortó la transferencia Xet")

        monkeypatch.setattr(model_ops, "snapshot_download", xet_download)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: ops._running(ops._ops["demo"]))

        cancelled = ops.cancel("demo")

        assert aborts, "cancel() no abortó las transferencias Xet en vuelo"
        assert cancelled.error == ""
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))
        final = ops.snapshot("demo")
        assert final.state == model_ops.IDLE
        assert final.bytes_downloaded == 0
        assert final.size_bytes == 0

    def test_cancel_discards_partial_bytes_and_keeps_complete_files(
            self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32, "config.json": 4})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "config.json",
                         content=b"x" * 4)
        blobs = cache / "models--org--demo" / "blobs"

        def slow_download(repo, tqdm_class=None, max_workers=None):
            write_cache_file(
                cache, "models--org--demo", "blobs",
                f"{0:064x}.abc123.incomplete", content=b"x" * 8,
            )
            bar = tqdm_class(total=1, desc="cancel-leftovers")
            deadline = time.time() + 5
            while time.time() < deadline:
                bar.update(1)
                time.sleep(0.01)
            raise AssertionError("la cancelación no abortó la descarga")

        monkeypatch.setattr(model_ops, "snapshot_download", slow_download)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: list(blobs.glob("*.incomplete")))

        ops.cancel("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))

        assert not list(blobs.glob("*.incomplete"))  # sin restos
        assert (cache / "models--org--demo" / "snapshots" / "rev"
                / "config.json").is_file()  # los pesos completos no se tocan
        state = ops.snapshot("demo")
        assert state.bytes_downloaded == 4
        assert state.size_bytes == 4

    def test_failed_download_discards_partial_bytes(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32, "config.json": 4})
        blobs = cache / "models--org--demo" / "blobs"

        def boom(repo, tqdm_class=None, max_workers=None):
            write_cache_file(
                cache, "models--org--demo", "blobs",
                f"{0:064x}.deadbeef.incomplete", content=b"x" * 8,
            )
            raise RuntimeError("red caída")

        monkeypatch.setattr(model_ops, "snapshot_download", boom)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))

        state = ops.snapshot("demo")

        assert state.state == model_ops.FAILED
        assert "red caída" in state.error
        assert not list(blobs.glob("*.incomplete"))
        assert state.bytes_downloaded == 0
        assert state.size_bytes == 0

    def test_start_download_discards_leftovers_of_a_dead_attempt(
            self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        blobs = cache / "models--org--demo" / "blobs"
        write_cache_file(
            cache, "models--org--demo", "blobs",
            f"{1:064x}.oldattempt.incomplete", content=b"x" * 4096,
        )
        started = threading.Event()

        def wait_download(repo, tqdm_class=None, max_workers=None):
            started.set()
            time.sleep(0.3)

        monkeypatch.setattr(model_ops, "snapshot_download", wait_download)
        ops = model_ops.ModelOps()

        ops.start_download("demo")

        assert started.wait(timeout=5)
        assert not list(blobs.glob("*.incomplete"))
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))

    def test_attempt_killed_by_a_foreign_abort_is_retryable(self, tmp_path, monkeypatch):
        """Cancelar un modelo aborta las transferencias Xet del proceso entero.

        Un intento ajeno que muere por ese aborto no falló: queda "sin
        descargar" para poder reintentarse sin un error que no es suyo.
        """
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(model_ops, "_abort_epoch", model_ops._abort_epoch)

        def fake_abort() -> bool:
            model_ops._abort_epoch += 1  # lo que hace el aborto real de Xet
            return True

        def foreign_abort_download(repo, tqdm_class=None, max_workers=None):
            # Otro modelo se cancela justo mientras este intento corre.
            time.sleep(0.05)
            fake_abort()
            raise RuntimeError("descarga abortada por la sesión Xet")

        monkeypatch.setattr(model_ops, "snapshot_download", foreign_abort_download)
        ops = model_ops.ModelOps()
        ops.start_download("demo")
        assert wait_for(lambda: not ops._running(ops._ops["demo"]))

        state = ops.snapshot("demo")

        assert state.state == model_ops.IDLE
        assert state.error == ""

    def test_rejects_mock_bridge_and_busy_models(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setitem(
            model_ops.MODEL_CATALOG,
            "mock-demo",
            ModelSpec(key="mock-demo", label="Mock", engine="mock", repo=None),
        )
        monkeypatch.setitem(
            model_ops.MODEL_CATALOG,
            "bridge-demo",
            ModelSpec(
                key="bridge-demo",
                label="Bridge",
                engine="v1_bridge",
                repo="org/bridge",
            ),
        )

        ops = model_ops.ModelOps()
        with pytest.raises(ValueError):
            ops.start_download("mock-demo")
        with pytest.raises(ValueError):
            ops.start_download("bridge-demo")

    def test_delete_removes_repo_cache(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 8})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "model.safetensors")

        ops = model_ops.ModelOps()
        deleted = ops.delete("demo")

        assert deleted.state == model_ops.DELETED
        assert deleted.bytes_downloaded == 0
        assert not (cache / "models--org--demo").exists()


class FakeOps:
    def __init__(self, state):
        self._state = state
        self.calls = []

    def snapshot(self, key):
        self.calls.append(("snapshot", key))
        return self._state

    def states(self, key=""):
        self.calls.append(("states", key))
        return [self._state]

    def disk_total(self):
        return 123

    def start_download(self, key):
        self.calls.append(("start", key))
        return self._state

    def cancel(self, key):
        self.calls.append(("cancel", key))
        return self._state

    def delete(self, key):
        self.calls.append(("delete", key))
        return self._state


class AbortError(Exception):
    def __init__(self, code, details):
        super().__init__(details)
        self.code = code
        self.details = details


class FakeContext:
    async def abort(self, code, details):
        raise AbortError(code, details)


def ready_state(**overrides):
    state = model_ops.ModelState(key="demo", state=model_ops.READY)
    state.downloaded = True
    state.progress = 100.0
    state.total_bytes = 100
    state.bytes_downloaded = 100
    state.size_bytes = 120
    for name, value in overrides.items():
        setattr(state, name, value)
    return state


class TestServerModelRPCs:
    async def test_list_models_reports_weight_state(self, servicer, monkeypatch):
        state = ready_state()
        monkeypatch.setattr(servicer, "ops", FakeOps(state))
        monkeypatch.setattr(
            "server.registry.list_models",
            lambda: [
                {
                    "id": "demo",
                    "name": "Demo",
                    "mode": "image",
                    "engine": "diffusers",
                    "pipeline": "sd15",
                    "repo": "org/demo",
                    "steps": 4,
                    "vram_gb": 4,
                    "family": "demo",
                    "notes": "",
                },
                {
                    "id": "bridge",
                    "name": "Bridge",
                    "mode": "video",
                    "engine": "v1_bridge",
                    "pipeline": "ltx25",
                    "repo": "org/bridge",
                    "steps": 30,
                    "vram_gb": 48,
                    "family": "bridge",
                    "notes": "",
                },
            ],
        )
        monkeypatch.setattr("engines.v1_bridge.is_available", lambda: False)

        resp = await servicer.ListModels(inference_pb2.ListModelsRequest(), None)

        assert [m.key for m in resp.models] == ["demo", "bridge"]
        assert resp.models[0].available is True
        assert resp.models[0].downloaded is True
        assert resp.models[0].download_percent == 100.0
        assert resp.models[0].size_bytes == 120
        # La ruta de caché permite ubicar los pesos sin adivinar el slug.
        assert resp.models[0].download_path.endswith("models--org--demo")
        assert resp.models[1].download_path.endswith("models--org--bridge")
        assert resp.models[1].available is False

    async def test_download_cancel_and_delete_map_state(self, servicer, monkeypatch):
        state = ready_state(state=model_ops.DOWNLOADING, downloading=True, progress=12.5)
        monkeypatch.setattr(servicer, "ops", FakeOps(state))

        downloaded = await servicer.DownloadModel(
            inference_pb2.DownloadModelRequest(key="demo"), None
        )
        cancelled = await servicer.DownloadModel(
            inference_pb2.DownloadModelRequest(key="demo", cancel=True), None
        )
        deleted = await servicer.DeleteModel(
            inference_pb2.DeleteModelRequest(key="demo"), None
        )
        states = await servicer.GetModelState(
            inference_pb2.GetModelStateRequest(key="demo"), None
        )

        assert (downloaded.state, downloaded.progress) == ("downloading", 12.5)
        assert cancelled.bytes_downloaded == 100
        assert deleted.total_bytes == 100
        assert [s.key for s in states.states] == ["demo"]
        assert states.bytes_on_disk == 123

    async def test_unknown_key_aborts_not_found(self, servicer):
        with pytest.raises(AbortError) as exc:
            await servicer.DownloadModel(
                inference_pb2.DownloadModelRequest(key="missing"), FakeContext()
            )

        assert exc.value.code == grpc.StatusCode.NOT_FOUND

    async def test_empty_key_aborts_invalid_argument(self, servicer):
        with pytest.raises(AbortError) as exc:
            await servicer.DeleteModel(
                inference_pb2.DeleteModelRequest(key="  "), FakeContext()
            )

        assert exc.value.code == grpc.StatusCode.INVALID_ARGUMENT


class TestLazyDownloads:
    """Modo personal: nada se descarga solo; el modo compartido sí."""

    def test_personal_is_default(self, monkeypatch):
        monkeypatch.delenv("BM_PROVIDER_MODE", raising=False)
        assert model_ops.provider_mode() == model_ops.PROVIDER_MODE_PERSONAL
        assert model_ops.provider_shared() is False

    def test_shared_mode_flag(self, monkeypatch):
        monkeypatch.setenv("BM_PROVIDER_MODE", "shared")
        assert model_ops.provider_shared() is True

    def test_require_weights_fails_fast_when_missing(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.delenv("BM_PROVIDER_MODE", raising=False)
        with pytest.raises(RuntimeError, match="Tu GPU"):
            model_ops.require_weights("org/demo")

    def test_require_weights_passes_when_complete(self, tmp_path, monkeypatch):
        cache = use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.delenv("BM_PROVIDER_MODE", raising=False)
        write_repo_tree(cache, {"model.safetensors": 32})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "model.safetensors")
        model_ops.require_weights("org/demo")  # no debe lanzar

    def test_require_weights_is_noop_in_shared_mode(self, tmp_path, monkeypatch):
        use_demo_cache(tmp_path, monkeypatch)
        monkeypatch.setenv("BM_PROVIDER_MODE", "shared")
        model_ops.require_weights("org/demo")  # sin pesos, pero permitido

    def test_require_weights_ignores_repoless_models(self, monkeypatch):
        monkeypatch.delenv("BM_PROVIDER_MODE", raising=False)
        model_ops.require_weights(None)  # mock/bridge: nada que esperar

    def test_predownload_all_skips_complete(self, tmp_path, monkeypatch):
        use_demo_catalog_only(monkeypatch)
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "model.safetensors")
        launched = model_ops.predownload_all(model_ops.ModelOps())
        assert "demo" not in launched  # ya completo: no se relanza

    def test_predownload_all_launches_missing(self, tmp_path, monkeypatch):
        use_demo_catalog_only(monkeypatch)
        use_demo_cache(tmp_path, monkeypatch)
        started = []
        monkeypatch.setattr(
            model_ops.ModelOps,
            "start_download",
            lambda self, key: started.append(key) or model_ops.ModelState(key=key),
        )
        launched = model_ops.predownload_all(model_ops.ModelOps())
        assert "demo" in launched
        assert "demo" in started


class TestDeleteAll:
    def test_delete_all_removes_every_repo(self, tmp_path, monkeypatch):
        use_demo_catalog_only(monkeypatch)
        cache = use_demo_cache(tmp_path, monkeypatch)
        write_repo_tree(cache, {"model.safetensors": 32})
        write_cache_file(cache, "models--org--demo", "snapshots", "rev", "model.safetensors")
        ops = model_ops.ModelOps()

        deleted, failed, freed = ops.delete_all()

        assert "demo" in deleted
        assert failed == {}
        assert freed > 0
        assert not (cache / "models--org--demo").exists()
        assert ops.snapshot("demo").downloaded is False

    def test_delete_all_reports_in_progress(self, tmp_path, monkeypatch):
        use_demo_catalog_only(monkeypatch)
        use_demo_cache(tmp_path, monkeypatch)
        ops = model_ops.ModelOps()

        def slow_download(repo, tqdm_class=None, max_workers=None):
            time.sleep(3.0)
            return repo

        monkeypatch.setattr(model_ops, "snapshot_download", slow_download)
        ops.start_download("demo")
        try:
            deleted, failed, freed = ops.delete_all()
        finally:
            ops.cancel("demo")

        assert "demo" not in deleted
        assert "demo" in failed  # con descarga en curso: se pide cancelar primero
        assert freed == 0
