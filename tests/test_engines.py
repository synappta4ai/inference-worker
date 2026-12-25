"""Tests del registry de motores y del catálogo de modelos."""

import sys
import types

import numpy as np
import pytest
import torch

from engines import diffusion_factory, registry
from engines.base import MODEL_CATALOG, ModelSpec, resolve


class TestCatalog:

    def test_catalog_has_real_image_models(self):
        real = [
            s
            for s in MODEL_CATALOG.values()
            if s.engine == "diffusers" and s.mode == "image"
        ]
        assert len(real) >= 5
        assert all(s.repo for s in real)

    def test_catalog_has_real_video_models(self):
        video = [
            s for s in MODEL_CATALOG.values()
            if s.mode == "video" and s.engine == "diffusers"
        ]
        assert len(video) >= 3
        # Wan-1.3B queda en 6 tras cuantizar su text encoder a 4-bit (era 10);
        # los demás videos reales siguen pesando >= 12.
        assert all(s.vram_gb >= 6 for s in video)

    def test_every_spec_declares_pipeline_and_family(self):
        for key, spec in MODEL_CATALOG.items():
            assert spec.pipeline, f"{key} sin pipeline"
            assert spec.family, f"{key} sin familia"
            assert spec.tasks, f"{key} sin tareas"
            if spec.engine != "mock":
                assert spec.repo, f"{key} sin repo"

    def test_no_placeholder_bridge_models(self):
        # Los placeholders `v1_bridge` pedían repos que no existen (Krea 2,
        # Ideogram 4, Z-Image, YuE2, Kandinsky) y no corren sin montar app/models.
        assert not [s for s in MODEL_CATALOG.values() if s.engine == "v1_bridge"]
        for key, spec in MODEL_CATALOG.items():
            assert spec.repo, f"{key} sin repo"

    def test_resolve_known_model(self):
        spec = resolve("SD-1.5", "image")
        assert spec.engine == "diffusers"
        assert "stable-diffusion" in spec.repo

    def test_resolve_unknown_falls_back_by_mode(self):
        spec = resolve("modelo-inexistente", "image")
        assert spec.engine == "diffusers"  # fallback a un motor real de imagen

        spec_v = resolve("modelo-inexistente", "video")
        assert spec_v.engine == "diffusers"  # el video ya tiene motores reales

    def test_resolve_empty_name(self):
        spec = resolve("", "video")
        assert spec.mode == "video"


class TestRegistry:

    async def test_mock_engine_produces_completed_event(self, tmp_path):
        import asyncio

        import inference_pb2

        req = inference_pb2.MediaGenerationRequest(
            job_id="reg1", mode="video", model_name="Wan2.1-T2V-14B",
            prompt="x", steps=3,
        )
        from engines.base import EngineContext

        ctx = EngineContext(out_dir=str(tmp_path), cancel=asyncio.Event())
        events = []
        async for evt in registry.run_generation(req, ctx):
            events.append(evt)

        statuses = [e[1] for e in events]
        assert statuses[-1] == "COMPLETED"
        assert events[-1][2] == "reg1.mp4"
        assert (tmp_path / "reg1.mp4").exists()

    async def test_force_mock_env_overrides_diffusers(self, tmp_path, monkeypatch):
        import asyncio

        import inference_pb2
        from engines.base import EngineContext

        monkeypatch.setattr(registry, "FORCE_MOCK", True)
        req = inference_pb2.MediaGenerationRequest(
            job_id="reg2", mode="image", model_name="SD-1.5",
            prompt="x", steps=2,
        )
        ctx = EngineContext(out_dir=str(tmp_path), cancel=asyncio.Event())
        events = []
        async for evt in registry.run_generation(req, ctx):
            events.append(evt)

        # Con mock forzado, el output es un PNG placeholder (no pasa por diffusers).
        assert events[-1][1] == "COMPLETED"
        assert events[-1][2] == "reg2.png"

    async def test_mock_image_writes_valid_png(self, tmp_path):
        import asyncio

        import inference_pb2
        from engines.base import EngineContext

        req = inference_pb2.MediaGenerationRequest(
            job_id="reg3", mode="image", model_name="desconocido",
            prompt="x", steps=2,
        )
        ctx = EngineContext(out_dir=str(tmp_path), cancel=asyncio.Event())
        async for _ in registry.run_generation(req, ctx):
            pass

        png = tmp_path / "reg3.png"
        assert png.exists()
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class TestEngineDispatch:
    """El dispatch por `spec.engine` tiene que cubrir todo el catálogo."""

    def test_every_catalog_entry_has_a_handler(self):
        for key, spec in MODEL_CATALOG.items():
            handler = registry.engine_for(spec)
            assert callable(getattr(handler, "generate", None)), (
                f"{key} ({spec.engine}) sin generate"
            )

    @pytest.mark.parametrize(
        ("engine", "handler_name"),
        [
            ("diffusers", "diffusion_factory"),
            ("v1_bridge", "v1_bridge"),
            ("mock", "mock_engine"),
        ],
    )
    def test_handler_per_engine(self, engine, handler_name):
        spec = ModelSpec(key=engine, label=engine, engine=engine, repo=None)
        assert registry.engine_for(spec) is getattr(registry, handler_name)

    def test_unknown_engine_fails_loudly(self):
        with pytest.raises(ValueError, match="engine sin handler"):
            registry.engine_for(
                ModelSpec(key="x", label="x", engine="onnx", repo="r")
            )

    @pytest.mark.parametrize(
        "model_name",
        [key for key, spec in MODEL_CATALOG.items() if spec.engine == "mock"],
    )
    async def test_mock_catalog_model_dispatches_to_mock_engine(
        self, model_name, tmp_path, monkeypatch
    ):
        """Regresión: sin rama explícita, `engine: mock` caía en diffusion_factory
        y moría con KeyError: 'tts' sobre su tabla LOADERS."""

        import asyncio

        import inference_pb2
        from engines.base import EngineContext

        monkeypatch.setattr(registry, "FORCE_MOCK", False)
        spec = MODEL_CATALOG[model_name]
        req = inference_pb2.MediaGenerationRequest(
            job_id=f"mock_{spec.mode}",
            mode=spec.mode,
            model_name=model_name,
            prompt="hola",
            steps=2,
        )
        ctx = EngineContext(out_dir=str(tmp_path), cancel=asyncio.Event())

        events = []
        async for evt in registry.run_generation(req, ctx):
            events.append(evt)

        assert events[-1][1] == "COMPLETED", events[-1]
        assert (tmp_path / events[-1][2]).exists()


class TestDiffusionFactoryMode:
    """Un `mode` sin loader diffusers falla nombrando modelo y modo."""

    def test_mode_without_loader_fails_with_context(self):
        spec = ModelSpec(
            key="Fake-TTS", label="Fake", engine="diffusers", repo="r",
            mode="tts", pipeline="tts",
        )
        with pytest.raises(ValueError) as excinfo:
            diffusion_factory._get_pipeline(spec, use_gpu=False)

        # Falla antes de cargar nada y el mensaje identifica la spec culpable.
        assert "modo sin loader diffusers: 'tts' (modelo 'Fake-TTS')" in str(
            excinfo.value
        )


class TestVideoMemoryTweaks:
    """Las optimizaciones de VRAM no pueden romper la carga del pipeline.

    WanPipeline no expone `enable_vae_slicing`: el método vive en el VAE, y
    llamarlo en el pipeline hacía fallar la generación entera.
    """

    class _Vae:
        def __init__(self):
            self.slicing = self.tiling = False

        def enable_slicing(self):
            self.slicing = True

        def enable_tiling(self):
            self.tiling = True

    class _WanLike:
        """Pipeline que sólo tiene las mejoras en su VAE."""

        def __init__(self):
            self.vae = TestVideoMemoryTweaks._Vae()

    class _Legacy:
        """Pipeline con los métodos a nivel de pipeline (sin VAE expuesto)."""

        def __init__(self):
            self.sliced = self.tiled = False

        def enable_vae_slicing(self):
            self.sliced = True

        def enable_vae_tiling(self):
            self.tiled = True

    def test_uses_vae_methods_when_pipeline_has_none(self):
        pipe = self._WanLike()

        diffusion_factory._enable_vae_opt(
            pipe, "enable_slicing", "enable_vae_slicing"
        )
        diffusion_factory._enable_vae_opt(
            pipe, "enable_tiling", "enable_vae_tiling"
        )

        assert pipe.vae.slicing is True
        assert pipe.vae.tiling is True

    def test_falls_back_to_pipeline_methods(self):
        pipe = self._Legacy()

        diffusion_factory._enable_vae_opt(
            pipe, "enable_slicing", "enable_vae_slicing"
        )
        diffusion_factory._enable_vae_opt(
            pipe, "enable_tiling", "enable_vae_tiling"
        )

        assert pipe.sliced is True
        assert pipe.tiled is True

    def test_pipeline_without_vae_does_not_raise(self):
        diffusion_factory._enable_vae_opt(object(), "enable_tiling")


def _entorno_diffusers(monkeypatch):
    """Falsos de diffusers/accelerate y la CUDA falsa del entorno de carga."""
    estado = {"offload": []}
    # La máquina de tests no tiene por qué tener GPU: se fija una CUDA
    # falsa de 8 GB para ejercitar la rama de acelerador de forma estable.
    import device as device_mod

    monkeypatch.setattr(
        device_mod, "_OVERRIDE",
        device_mod.DeviceInfo(
            backend="cuda", torch_device="cuda:0", name="GPU de prueba",
            vendor="NVIDIA", total_mb=8192, free_mb=7000,
            precision="float16", reason="test", fixed=True,
        ),
    )

    class _Base:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            estado["repo"] = repo
            estado["kwargs"] = kwargs
            return estado["pipe"]

    modulo = types.ModuleType("diffusers")
    for nombre in (
        "CogVideoXPipeline",
        "HunyuanVideoPipeline",
        "LTXPipeline",
        "WanPipeline",
        "FluxPipeline",
        "StableDiffusionPipeline",
        "StableDiffusionXLPipeline",
    ):
        setattr(modulo, nombre, type(nombre, (_Base,), {}))

    quant = types.ModuleType("diffusers.quantizers")

    class PipelineQuantizationConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            estado["quant"] = kwargs

    quant.PipelineQuantizationConfig = PipelineQuantizationConfig

    monkeypatch.setitem(sys.modules, "diffusers", modulo)
    monkeypatch.setitem(sys.modules, "diffusers.quantizers", quant)
    monkeypatch.setattr("model_ops.require_weights", lambda repo: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        "accelerate.cpu_offload_with_hook",
        lambda module, device=None: estado["offload"].append(module),
    )
    return estado


class TestGpuLoadPaths:
    """Cada ruta de carga (`image`/`video` x `use_gpu`) toma su decisión.

    Los loaders reales descargan decenas de GB, así que se reemplaza
    `diffusers` por clases falsas y se mira qué elige la factoría: offload de
    modelos, cuantización 4-bit del text encoder o slicing para CPU.
    """

    @pytest.fixture
    def entorno(self, monkeypatch):
        return _entorno_diffusers(monkeypatch)

    @staticmethod
    def _pipe_imagen(entorno):
        class _Pipe:
            def __init__(self):
                self.offloaded = self.sliced = False

            def enable_model_cpu_offload(self):
                self.offloaded = True

            def enable_attention_slicing(self):
                self.sliced = True

        entorno["pipe"] = _Pipe()
        return entorno["pipe"]

    @staticmethod
    def _pipe_video(entorno):
        class _Te:
            device = "cuda"

            def parameters(self):
                return iter(())

            def to(self, device):
                self.device = device

        class _Pipe:
            def __init__(self):
                # Módulos de verdad: el warmup y los hooks los mueven con `.to`.
                self.transformer = torch.nn.Module()
                self.vae = torch.nn.Module()
                self.text_encoder = _Te()
                self.offloaded = self.sliced = False
                self.encode_prompt = lambda *a, **k: "embeds"

            def enable_model_cpu_offload(self):
                self.offloaded = True

            def enable_attention_slicing(self):
                self.sliced = True

        entorno["pipe"] = _Pipe()
        return entorno["pipe"]

    def test_imagen_gpu_usa_offload_de_modelos(self, entorno):
        pipe = self._pipe_imagen(entorno)

        diffusion_factory._load_image_pipeline(
            "stabilityai/sdxl-turbo", True, "float16"
        )

        assert pipe.offloaded is True
        assert "quantization_config" not in entorno["kwargs"]

    def test_imagen_cpu_usa_attention_slicing(self, entorno):
        pipe = self._pipe_imagen(entorno)

        diffusion_factory._load_image_pipeline(
            "stabilityai/sdxl-turbo", False, "float16"
        )

        assert pipe.sliced is True
        assert pipe.offloaded is False

    def test_video_gpu_sin_cuantizar_usa_offload_de_modelos(self, entorno):
        # LTX no necesita 4-bit: entra con el offload genérico de diffusers.
        pipe = self._pipe_video(entorno)

        diffusion_factory._load_video_pipeline(
            "Lightricks/LTX-Video", True, "float16"
        )

        assert pipe.offloaded is True
        assert entorno["offload"] == []

    def test_video_cpu_activa_slicing_y_tiling_del_vae(self, entorno):
        pipe = self._pipe_video(entorno)
        pipe.vae = TestVideoMemoryTweaks._Vae()

        diffusion_factory._load_video_pipeline(
            "Lightricks/LTX-Video", False, "float16"
        )

        assert pipe.sliced is True
        assert pipe.vae.slicing is True
        assert pipe.vae.tiling is True

    def test_wan_gpu_sin_bitsandbytes_falla_antes_de_cargar(
        self, entorno, monkeypatch
    ):
        monkeypatch.setitem(sys.modules, "bitsandbytes", None)
        self._pipe_video(entorno)

        with pytest.raises(RuntimeError, match="requiere 'bitsandbytes'"):
            diffusion_factory._load_video_pipeline(
                "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", True, "float16"
            )

        # Falla antes de descargar/cargar nada.
        assert "kwargs" not in entorno

    def test_wan_gpu_cuantiza_el_text_encoder_y_offloadea_por_etapas(
        self, entorno, monkeypatch
    ):
        monkeypatch.setitem(
            sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes")
        )
        pipe = self._pipe_video(entorno)
        original = pipe.encode_prompt

        diffusion_factory._load_video_pipeline(
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", True, "float16"
        )

        assert entorno["quant"]["quant_backend"] == "bitsandbytes_4bit"
        assert entorno["quant"]["components_to_quantize"] == ["text_encoder"]
        # Transformer y VAE con hooks propios, no el offload genérico.
        assert entorno["offload"] == [pipe.transformer, pipe.vae]
        assert pipe.offloaded is False
        # El encode queda envuelto: sube el TE, codifica y lo devuelve a CPU.
        assert pipe.encode_prompt is not original
        # Y tras cargar el TE queda en RAM, no ocupando 5,5 GB ociosos.
        assert pipe.text_encoder.device == "cpu"

    def test_wan_gpu_usa_bfloat16_y_decodifica_el_vae_en_fp32(
        self, entorno, monkeypatch
    ):
        """fp16 satura al decodificar 81 frames: bf16 + VAE fp32."""
        monkeypatch.setitem(
            sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes")
        )
        pipe = self._pipe_video(entorno)
        pipe.vae = torch.nn.Linear(2, 2, dtype=torch.float16)

        diffusion_factory._load_video_pipeline(
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", True, "float16"
        )

        # La spec pide float16, pero en GPU Wan se carga en bf16.
        assert entorno["kwargs"]["torch_dtype"] is torch.bfloat16
        assert (
            entorno["quant"]["quant_kwargs"]["bnb_4bit_compute_dtype"]
            is torch.bfloat16
        )
        assert pipe.vae.weight.dtype is torch.float32

    def test_video_gpu_tambien_activa_el_tiling_del_vae(self, entorno):
        """Sin tiling el decode de 81 frames no entra en 8 GB.

        Medido: sin tiling el driver pagina (16 min sin devolver un frame, GPU
        al 100 % a 33 W); con tiling y VAE fp32 el decode tarda 66,8 s con un
        pico de 2,28 GB.
        """
        pipe = self._pipe_video(entorno)
        pipe.vae = TestVideoMemoryTweaks._Vae()

        diffusion_factory._load_video_pipeline(
            "Lightricks/LTX-Video", True, "float16"
        )

        assert pipe.vae.tiling is True

    def test_offload_sequentially_castea_los_fp32_del_text_encoder(self):
        """bnb deja las FFN `wo` en fp32 y `te.to(dtype)` está bloqueado."""

        class _Te:
            def __init__(self):
                self.plano = torch.nn.Parameter(
                    torch.zeros(2, 2, dtype=torch.float32)
                )
                self.cuantizado = torch.nn.Parameter(
                    torch.zeros(2, 2, dtype=torch.uint8), requires_grad=False
                )

            def parameters(self):
                return iter((self.plano, self.cuantizado))

            def to(self, device):
                self.device = device

        class _Pipe:
            encode_prompt = staticmethod(lambda *a, **k: "embeds")

            def __init__(self):
                # Módulos reales: acá se ejercita el hook de accelerate de verdad.
                self.transformer = torch.nn.Module()
                self.vae = torch.nn.Module()
                self.text_encoder = _Te()

        pipe = _Pipe()
        diffusion_factory._offload_sequentially(pipe)

        assert pipe.text_encoder.plano.dtype is torch.float16
        assert pipe.text_encoder.cuantizado.dtype is torch.uint8

    def test_offload_sequentially_hookea_transformer_2(self):
        """Wan 2.2 TI2V-5B trae dos transformers: los dos entran por turno."""
        pipe = types.SimpleNamespace(
            transformer=torch.nn.Module(),
            transformer_2=torch.nn.Module(),
            vae=torch.nn.Module(),
        )

        diffusion_factory._offload_sequentially(pipe)

        assert hasattr(pipe.transformer, "_hf_hook")
        assert hasattr(pipe.transformer_2, "_hf_hook")

    def test_offload_sequentially_sin_text_encoder_no_rompe(self):
        """Algunas familias de video no tienen text encoder (p. ej. I2V puro)."""
        pipe = types.SimpleNamespace(
            transformer=torch.nn.Module(), vae=torch.nn.Module()
        )

        diffusion_factory._offload_sequentially(pipe)

        assert hasattr(pipe.transformer, "_hf_hook")

    def test_wrap_encode_prompt_no_se_envuelve_dos_veces(self):
        """Envolver dos veces subiría y bajaría el TE dos veces por prompt."""

        class _Te:
            def to(self, device):
                self.device = device

        class _Pipe:
            encode_prompt = staticmethod(lambda *a, **k: "embeds")

        pipe, te = _Pipe(), _Te()
        diffusion_factory._wrap_encode_prompt(pipe, te, torch)
        envuelto = pipe.encode_prompt

        diffusion_factory._wrap_encode_prompt(pipe, te, torch)

        assert pipe.encode_prompt is envuelto
        assert pipe.encode_prompt("un prompt") == "embeds"

    def test_encode_prompt_devuelve_el_te_a_cpu_aunque_falle(self):
        """Si el encode explota, el TE no puede quedar ocupando 5,5 GB."""

        class _Te:
            def __init__(self):
                self.device = "cpu"

            def to(self, device):
                self.device = device

        class _Pipe:
            @staticmethod
            def encode_prompt(*args, **kwargs):
                raise RuntimeError("sin memoria")

        pipe, te = _Pipe(), _Te()
        diffusion_factory._wrap_encode_prompt(pipe, te, torch)

        with pytest.raises(RuntimeError):
            pipe.encode_prompt("un prompt")

        assert te.device == "cpu"


class TestReleaseVram:
    """Al terminar un job el transformer y el VAE vuelven a RAM."""

    def test_usa_offload_y_si_no_hay_usa_init_hook(self):
        llamadas = []

        class _HookOffload:
            def offload(self):
                llamadas.append("offload")

            def init_hook(self, module):  # no debe usarse si hay `offload`
                llamadas.append("init_hook")

        class _HookInit:
            def init_hook(self, module):
                llamadas.append("init_hook-cpuoffload")

        con_offload = types.SimpleNamespace(_hf_hook=_HookOffload())
        con_init = types.SimpleNamespace(_hf_hook=_HookInit())
        sin_hook = types.SimpleNamespace()
        pipe = types.SimpleNamespace(
            components={"a": con_offload, "b": con_init, "c": sin_hook}
        )

        diffusion_factory.release_vram(pipe)

        # Un componente sin hook (p. ej. el TE 4-bit) no se toca acá.
        assert llamadas == ["offload", "init_hook-cpuoffload"]


class TestWarmupTextEncoder:
    """El primer forward del TE (40 s de kernels de bnb) se adelanta al cargar."""

    class _Te:
        def __init__(self):
            self.llamadas = 0

        def __call__(self, ids):
            self.llamadas += 1
            return None

    class _Tokenizer:
        model_max_length = 512

        def __init__(self):
            self.largo = None

        def __call__(self, textos, **kwargs):
            self.largo = kwargs["max_length"]
            return types.SimpleNamespace(
                input_ids=torch.zeros(1, 4, dtype=torch.long)
            )

    def test_adelanta_el_primer_forward(self, monkeypatch):
        # Sin GPU el `.to("cuda")` del warmup fallaría: acá sólo importa que el
        # forward se ejecute una vez y con el largo acotado.
        monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
        pipe = types.SimpleNamespace(tokenizer=self._Tokenizer())
        te = self._Te()

        diffusion_factory._warmup_text_encoder(pipe, te, torch)

        assert te.llamadas == 1
        # 64 tokens alcanzan para calentar: no se rellena a los 512 de UMT5.
        assert pipe.tokenizer.largo == 64

    def test_sin_tokenizer_no_hace_nada(self):
        te = self._Te()

        diffusion_factory._warmup_text_encoder(object(), te, torch)

        assert te.llamadas == 0

    def test_si_el_forward_falla_no_rompe_la_carga(self, monkeypatch):
        monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

        class _Roto:
            def __call__(self, ids):
                raise RuntimeError("sin kernels")

        # No debe propagar: el calentamiento es un adelanto, no un requisito.
        diffusion_factory._warmup_text_encoder(
            types.SimpleNamespace(tokenizer=self._Tokenizer()), _Roto(), torch
        )


class TestSeedVideo:
    """Dos jobs de video con la misma seed tienen que dar el mismo clip."""

    class _Pipe:
        def __init__(self):
            self.kwargs = None

        def __call__(self, **kwargs):
            self.kwargs = kwargs
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            return types.SimpleNamespace(frames=[np.stack([frame] * 8)])

    @staticmethod
    def _correr(pipe, tmp_path, seed: int):
        req = types.SimpleNamespace(
            job_id="seed", prompt="un gato", num_frames=8, fps=8, seed=seed,
            negative_prompt="",
        )
        spec = types.SimpleNamespace(guidance_scale=0.0)
        diffusion_factory._run_video(
            pipe, req, spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=2,
        )
        return pipe.kwargs

    def test_pasa_el_generator_con_la_seed(self, tmp_path):
        kwargs = self._correr(self._Pipe(), tmp_path, 1234)

        generador = kwargs["generator"]
        assert isinstance(generador, torch.Generator)
        # El estado del generator lo determina la seed: comparación exacta.
        esperado = torch.Generator(device=generador.device)
        esperado.manual_seed(1234)
        assert torch.equal(generador.get_state(), esperado.get_state())

    def test_sin_seed_no_pasa_generator(self, tmp_path):
        kwargs = self._correr(self._Pipe(), tmp_path, 0)

        assert "generator" not in kwargs


class TestVideoDims:
    """El video respeta el ratio pedido.

    Regresión: `_run_video` no pasaba width/height, así que un pedido 9:16
    salía con el default del pipeline (832x480, horizontal) aunque el back
    mandara 480x832.
    """

    @pytest.mark.parametrize(
        ("ratio_w", "ratio_h", "esperado"),
        [
            (480, 832, (480, 832)),   # 9:16
            (832, 480, (832, 480)),   # 16:9
            (512, 512, (480, 480)),   # 1:1
            (640, 480, (640, 480)),   # 4:3
            (480, 640, (480, 640)),   # 3:4
        ],
    )
    def test_lado_corto_en_el_max_side_y_multiplos_de_32(
        self, ratio_w, ratio_h, esperado
    ):
        req = types.SimpleNamespace(width=ratio_w, height=ratio_h)
        spec = types.SimpleNamespace(max_side=480)

        dims = diffusion_factory._video_dims(req, spec)

        assert dims == esperado
        assert all(lado % 32 == 0 for lado in dims)

    def test_sin_ratio_usa_el_cuadrado_del_max_side(self):
        req = types.SimpleNamespace(width=0, height=0)
        spec = types.SimpleNamespace(max_side=704)

        assert diffusion_factory._video_dims(req, spec) == (704, 704)

    def test_pedido_chico_no_se_agranda(self):
        # 480p 9:16 con max_side 704/720 se queda en 480x832: agrandarlo a
        # 704x1216 multiplicaba por 2,2 los píxeles y el tiempo por paso.
        req = types.SimpleNamespace(width=480, height=832)
        for max_side in (704, 720):
            spec = types.SimpleNamespace(max_side=max_side)

            ancho, alto = diffusion_factory._video_dims(req, spec)

            assert (ancho, alto) == (480, 832)
        assert ancho % 32 == 0 and alto % 32 == 0

    def test_pedido_grande_se_achica_al_max_side(self):
        req = types.SimpleNamespace(width=1280, height=720)
        spec = types.SimpleNamespace(max_side=720)

        ancho, alto = diffusion_factory._video_dims(req, spec)

        assert (ancho, alto) == (1248, 704)
        assert ancho % 32 == 0 and alto % 32 == 0

    def test_run_video_le_pasa_las_dims_al_pipeline(self, tmp_path):
        class _Pipe:
            def __init__(self):
                self.kwargs = None

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                frame = np.zeros((8, 8, 3), dtype=np.uint8)
                return types.SimpleNamespace(frames=[np.stack([frame] * 4)])

        pipe = _Pipe()
        req = types.SimpleNamespace(
            job_id="ratio", prompt="un gato astronauta", num_frames=4, fps=8,
            seed=0, negative_prompt="", width=480, height=832,
        )
        spec = types.SimpleNamespace(guidance_scale=0.0, max_side=480)

        diffusion_factory._run_video(
            pipe, req, spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=2,
        )

        assert (pipe.kwargs["width"], pipe.kwargs["height"]) == (480, 832)


class TestVideoQuality:
    """Calidad del clip: frames 4k+1 y negative prompt por defecto de Wan."""

    class _Pipe:
        def __init__(self):
            self.kwargs = None

        def __call__(self, **kwargs):
            self.kwargs = kwargs
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            return types.SimpleNamespace(frames=[np.stack([frame] * 4)])

    @classmethod
    def _correr(cls, tmp_path, spec_repo, negative="", num_frames=80):
        pipe = cls._Pipe()
        req = types.SimpleNamespace(
            job_id="calidad", prompt="un gato astronauta",
            num_frames=num_frames, fps=16, seed=0, negative_prompt=negative,
            width=480, height=832,
        )
        spec = types.SimpleNamespace(
            guidance_scale=5.0, max_side=480, repo=spec_repo
        )
        diffusion_factory._run_video(
            pipe, req, spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=2,
        )
        return pipe.kwargs

    @pytest.mark.parametrize(
        ("pedido", "esperado"),
        [(0, 49), (8, 9), (32, 33), (80, 81), (81, 81), (100, 101),
         (257, 257), (400, 257)],
    )
    def test_num_frames_queda_en_4k_mas_1(self, pedido, esperado):
        frames = diffusion_factory._video_frames(pedido)

        assert frames == esperado
        assert frames % 4 == 1

    @pytest.mark.parametrize(
        ("pedido", "tope", "esperado"),
        [(80, 49, 49), (33, 49, 33), (80, 0, 81), (80, 257, 81)],
    )
    def test_el_tope_de_frames_del_modelo_recorta_el_clip(
        self, pedido, tope, esperado
    ):
        # Wan GGUF declara max_frames=49: un pedido de 5 s (80 frames a 16 fps)
        # sale de 3 s en vez de tardar horas.
        frames = diffusion_factory._video_frames(pedido, tope)

        assert frames == esperado
        assert frames % 4 == 1

    def test_run_video_aplica_el_tope_de_frames_del_modelo(self, tmp_path):
        pipe = self._Pipe()
        req = types.SimpleNamespace(
            job_id="tope", prompt="un gato astronauta", num_frames=80, fps=16,
            seed=0, negative_prompt="", width=480, height=832,
        )
        spec = types.SimpleNamespace(
            guidance_scale=5.0, max_side=480, repo="unsloth/Wan2.2-TI2V-5B-GGUF",
            key="Wan2.2-TI2V-5B-GGUF", max_frames=49,
        )

        diffusion_factory._run_video(
            pipe, req, spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=2,
        )

        assert pipe.kwargs["num_frames"] == 49

    def test_wan_recibe_su_negative_prompt_por_defecto(self, tmp_path):
        kwargs = self._correr(
            tmp_path, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        )

        assert kwargs["negative_prompt"] == diffusion_factory._WAN_NEGATIVE_PROMPT
        assert kwargs["num_frames"] == 81

    def test_el_negative_prompt_del_job_gana_al_de_wan(self, tmp_path):
        kwargs = self._correr(
            tmp_path, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", negative="borroso"
        )

        assert kwargs["negative_prompt"] == "borroso"

    def test_otras_familias_no_reciben_el_negative_de_wan(self, tmp_path):
        kwargs = self._correr(tmp_path, "Lightricks/LTX-Video")

        assert "negative_prompt" not in kwargs


class TestMockArtifacts:
    """El artefacto mock tiene que corresponder al modo pedido."""

    @pytest.mark.parametrize(
        ("mode", "ext", "magic"),
        [
            ("image", ".png", b"\x89PNG"),
            ("video", ".mp4", b"BM_MOCK_VIDEO"),
            ("tts", ".wav", b"RIFF"),
            ("audio", ".wav", b"RIFF"),
        ],
    )
    async def test_artifact_matches_mode(
        self, mode, ext, magic, tmp_path, monkeypatch
    ):
        import asyncio

        import inference_pb2
        from engines.base import EngineContext

        monkeypatch.setattr(registry, "FORCE_MOCK", True)
        req = inference_pb2.MediaGenerationRequest(
            job_id=f"m_{mode}", mode=mode, model_name="cualquiera",
            prompt="hola", steps=1,
        )
        ctx = EngineContext(out_dir=str(tmp_path), cancel=asyncio.Event())
        events = []
        async for evt in registry.run_generation(req, ctx):
            events.append(evt)

        assert events[-1][1] == "COMPLETED", events[-1]
        assert events[-1][2] == f"m_{mode}{ext}"
        data = (tmp_path / events[-1][2]).read_bytes()
        assert data.startswith(magic)
        if ext == ".wav":
            # WAV real: cabecera RIFF/WAVE + bloque fmt PCM.
            assert data[8:12] == b"WAVE"
            assert data[12:16] == b"fmt "


class TestDevicePlacement:
    """La factoría carga según el dispositivo real: XPU, CUDA o CPU.

    Es lo que hace que SD-1.5 / SD-Turbo corran en una Intel Arc (`xpu`) y en
    una iGPU Ryzen (`cpu`, fp32) en vez de morir buscando CUDA.
    """

    @pytest.fixture
    def entorno(self, monkeypatch):
        return _entorno_diffusers(monkeypatch)

    @staticmethod
    def _pipe(entorno, *, acepta_device=True):
        class _Pipe:
            def __init__(self):
                self.offloaded = False
                self.offload_device = None
                self.sliced = False
                self.device = None

            def enable_model_cpu_offload(self, device=None):
                if not acepta_device and device is not None:
                    raise TypeError(
                        "enable_model_cpu_offload() got an unexpected keyword "
                        "argument 'device'"
                    )
                self.offloaded = True
                self.offload_device = device

            def enable_attention_slicing(self):
                self.sliced = True

            def to(self, device):
                self.device = device

        entorno["pipe"] = _Pipe()
        return entorno["pipe"]

    def _override(self, monkeypatch, backend, torch_device, precision="float16"):
        import device as device_mod

        monkeypatch.setattr(
            device_mod, "_OVERRIDE",
            device_mod.DeviceInfo(
                backend=backend, torch_device=torch_device, name=f"{backend} test",
                vendor="Intel" if backend == "xpu" else "NVIDIA",
                total_mb=8192, free_mb=7000, precision=precision, fixed=True,
            ),
        )

    def test_xpu_offloadea_al_device_real(self, entorno, monkeypatch):
        self._override(monkeypatch, "xpu", "xpu:0")
        pipe = self._pipe(entorno)

        diffusion_factory._load_image_pipeline(
            "stabilityai/sd-turbo", True, "float16"
        )

        assert pipe.offloaded is True
        # Sin `device=` accelerate asume CUDA y en una Arc explota.
        assert pipe.offload_device == "xpu:0"
        assert entorno["kwargs"]["torch_dtype"] == torch.float16

    def test_xpu_sin_soporte_de_device_deja_el_pipeline_residente(
        self, entorno, monkeypatch
    ):
        self._override(monkeypatch, "xpu", "xpu:0")
        pipe = self._pipe(entorno, acepta_device=False)

        diffusion_factory._load_image_pipeline(
            "stabilityai/sd-turbo", True, "float16"
        )

        assert pipe.device == "xpu:0"

    def test_cpu_carga_en_fp32_y_no_toca_cuda(self, entorno, monkeypatch):
        self._override(monkeypatch, "cpu", "cpu", precision="float32")
        pipe = self._pipe(entorno)

        diffusion_factory._load_image_pipeline(
            "stable-diffusion-v1-5/stable-diffusion-v1-5", False, "float16"
        )

        assert entorno["kwargs"]["torch_dtype"] == torch.float32
        assert pipe.sliced is True
        assert pipe.offloaded is False

    def test_video_xpu_usa_offload_de_modelos(self, entorno, monkeypatch):
        self._override(monkeypatch, "xpu", "xpu:0")
        pipe = self._pipe(entorno)

        diffusion_factory._load_video_pipeline(
            "Lightricks/LTX-Video", True, "float16"
        )

        assert pipe.offloaded is True
        assert pipe.offload_device == "xpu:0"

    def test_wan_en_xpu_falla_con_mensaje_claro(self, entorno, monkeypatch):
        """Wan necesita 4-bit (sólo CUDA): mejor decirlo antes de cargar."""
        self._override(monkeypatch, "xpu", "xpu:0")
        self._pipe(entorno)

        with pytest.raises(RuntimeError, match="Wan no está soportado"):
            diffusion_factory._load_video_pipeline(
                "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", True, "float16"
            )

        assert "kwargs" not in entorno


class TestHighQualityVideo:
    """LTX-2.5 y MiniMax-H3: familias nativas de diffusers >= 0.43.

    Son las dos únicas que devuelven video y audio juntos. La pila fijada por
    el instalador (diffusers 0.36) no trae esas clases, así que se prueba el
    dispatch, el mensaje cuando falta la clase y la llamada de cada contrato.
    """

    def test_familia_ltx2_gana_a_ltx(self):
        familia = diffusion_factory._video_family

        assert familia("Lightricks/LTX-2.5-Diffusers") == "ltx2"
        assert familia("Lightricks/LTX-2") == "ltx2"
        assert familia("MiniMaxAI/MiniMax-H3") == "minimax"
        assert familia("Lightricks/LTX-Video") == "ltx"
        assert familia("Wan-AI/Wan2.1-T2V-1.3B-Diffusers") == "wan"

    def test_sin_ltx2pipeline_dice_que_instalar(self, monkeypatch):
        _entorno_diffusers(monkeypatch)  # diffusers falso sin LTX2Pipeline

        with pytest.raises(RuntimeError, match="diffusers>=0.43"):
            diffusion_factory._load_video_pipeline(
                "Lightricks/LTX-2.5-Diffusers", False, "bfloat16"
            )

    def test_sin_modular_pipeline_dice_que_instalar(self, monkeypatch):
        _entorno_diffusers(monkeypatch)

        with pytest.raises(RuntimeError, match="diffusers>=0.43"):
            diffusion_factory._load_video_pipeline(
                "MiniMaxAI/MiniMax-H3", False, "bfloat16"
            )

    @staticmethod
    def _con_hq(monkeypatch):
        """Entorno falso + las clases nuevas de diffusers 0.43."""
        estado = _entorno_diffusers(monkeypatch)
        modulo = sys.modules["diffusers"]

        class ModularPipeline:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                estado["repo"] = repo
                estado["modular_kwargs"] = kwargs
                estado["pipe"] = estado["modular"]
                return estado["modular"]

        class ComponentsManager:
            def enable_auto_cpu_offload(self, device=None):
                estado["offload_device"] = device

        modulo.LTX2Pipeline = type("LTX2Pipeline", (object,), {})
        modulo.ModularPipeline = ModularPipeline
        modulo.ComponentsManager = ComponentsManager
        modulo.LTX2Pipeline.from_pretrained = classmethod(
            lambda cls, repo, **kw: (
                estado.update({"repo": repo, "kwargs": kw}) or estado["pipe"]
            )
        )
        return estado

    def test_ltx2_carga_con_offload_de_modelos(self, monkeypatch):
        estado = self._con_hq(monkeypatch)

        class _Pipe:
            offloaded = False

            def enable_model_cpu_offload(self):
                self.offloaded = True

            def enable_tiling(self):
                pass

            def enable_vae_tiling(self):
                pass

        estado["pipe"] = _Pipe()
        pipe = diffusion_factory._load_video_pipeline(
            "Lightricks/LTX-2.5-Diffusers", True, "bfloat16"
        )

        assert estado["repo"] == "Lightricks/LTX-2.5-Diffusers"
        assert estado["kwargs"]["torch_dtype"] is torch.bfloat16
        assert pipe.offloaded is True

    def test_minimax_carga_modular_con_workflow_t2va(self, monkeypatch):
        estado = self._con_hq(monkeypatch)

        class _Modular:
            def load_components(self, **kwargs):
                self.loaded = kwargs

        estado["modular"] = _Modular()

        pipe = diffusion_factory._load_video_pipeline(
            "MiniMaxAI/MiniMax-H3", True, "bfloat16"
        )

        assert estado["modular_kwargs"]["workflow"] == "t2va"
        # El manager es lo que impide que los dos transformers de 61,7 GB
        # queden residentes en la GPU.
        assert estado["offload_device"] == "cuda:0"
        assert pipe.loaded["dtype"] is torch.bfloat16

    @staticmethod
    def _req(**cambios):
        base = dict(
            job_id="hq", prompt="un zorro en la nieve", negative_prompt="",
            num_frames=8, fps=24, seed=0, width=768, height=512,
        )
        base.update(cambios)
        return types.SimpleNamespace(**base)

    def test_variante_y_familia_de_pika_y_singularity(self):
        base = dict(engine="diffusers", mode="video", dtype="bfloat16")
        pika = ModelSpec(
            key="Pika-H3-Flex", label="pika", repo="Pika-Labs/Pika-H3-Flex",
            pipeline="pika_h3_flex", **base,
        )
        lora = ModelSpec(
            key="Pika-H3-Flex-Turbo-LoRA", label="lora",
            repo="Pika-Labs/Pika-H3-Flex-Turbo-LoRA",
            base_repo="MiniMaxAI/MiniMax-H3",
            allow_patterns=("pika_h3_flex_turbo_4step_fl2va.safetensors",),
            pipeline="pika_h3_lora", **base,
        )
        sing = ModelSpec(
            key="Minimax-H3-Singularity-V3", label="sing",
            repo="DataifyResearch/Minimax-h3_Singularity_V3",
            base_repo="MiniMaxAI/MiniMax-H3",
            allow_patterns=("Minimax-h3_Singularity_ref2va_v3_bf16.safetensors",),
            pipeline="minimax_h3_ref2va", **base,
        )

        assert diffusion_factory._pipeline_variant(pika) == "pika_flex"
        assert diffusion_factory._pipeline_variant(lora) == "pika_lora"
        assert diffusion_factory._pipeline_variant(sing) == "singularity"
        assert diffusion_factory._hq_family(pika) == "pika"
        assert diffusion_factory._hq_family(lora) == "minimax_lora"
        assert diffusion_factory._hq_family(sing) == "minimax_ref"

        vace = ModelSpec(
            key="Wan2.1-VACE-1.3B", label="vace",
            repo="Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            pipeline="wan_vace", **base,
        )
        svd = ModelSpec(
            key="Stable-Video-Diffusion-XT", label="svd",
            repo="stabilityai/stable-video-diffusion-img2vid-xt",
            pipeline="svd", **base,
        )
        assert diffusion_factory._pipeline_variant(vace) == "vace"
        assert diffusion_factory._pipeline_variant(svd) == "svd"

    def test_svd_sin_imagen_de_entrada_se_explica(self, tmp_path):
        spec = ModelSpec(
            key="Stable-Video-Diffusion-XT", label="svd",
            repo="stabilityai/stable-video-diffusion-img2vid-xt",
            engine="diffusers", mode="video", dtype="float16",
            pipeline="svd", family="svd", max_frames=25,
        )
        req = self._req(num_frames=0, width=0, height=0)
        req.reference_image = b""

        with pytest.raises(RuntimeError, match="imagen de entrada"):
            diffusion_factory._run_svd_video(
                lambda **_k: {}, req, spec, str(tmp_path), lambda *_: None,
                types.SimpleNamespace(is_set=lambda: False), 25,
            )

    def test_singularity_sin_imagen_de_referencia_se_explica(
        self, tmp_path, monkeypatch
    ):
        def _no_mux(*_a, **_k):
            raise AssertionError("no debería llegar a mezclar video")

        monkeypatch.setattr(diffusion_factory, "_mux_video", _no_mux)
        spec = ModelSpec(
            key="Minimax-H3-Singularity-V3", label="sing",
            repo="DataifyResearch/Minimax-h3_Singularity_V3",
            engine="diffusers", mode="video", dtype="bfloat16",
            pipeline="minimax_h3_ref2va", family="minimax",
        )
        req = self._req()
        req.reference_image = b""

        with pytest.raises(RuntimeError, match="imagen de referencia"):
            diffusion_factory._run_high_quality_video(
                lambda **_k: {}, req, spec, str(tmp_path), lambda *_: None,
                types.SimpleNamespace(is_set=lambda: False), 8, "minimax_ref",
            )

    def test_ltx2_pasa_frame_rate_y_mezcla_el_audio(self, tmp_path, monkeypatch):
        llamadas = {}

        def _encode(frames, fps, output_path, audio, audio_sample_rate):
            llamadas.update(
                fps=fps, path=output_path, audio=audio,
                sample_rate=audio_sample_rate,
            )

        monkeypatch.setattr(
            "diffusers.utils.encode_video", _encode, raising=False
        )

        class _Pipe:
            vocoder = types.SimpleNamespace(
                config=types.SimpleNamespace(output_sampling_rate=24000)
            )

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                frames = np.zeros((4, 8, 8, 3), dtype=np.uint8)
                return frames, np.zeros((1, 2, 100), dtype=np.float32)

        pipe = _Pipe()
        spec = types.SimpleNamespace(
            guidance_scale=3.0, max_side=768,
            repo="Lightricks/LTX-2.5-Diffusers", key="LTX-Video-2.5",
        )

        nombre = diffusion_factory._run_video(
            pipe, self._req(), spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=30,
        )

        assert pipe.kwargs["frame_rate"] == 24.0
        assert pipe.kwargs["return_dict"] is False
        assert pipe.kwargs["num_inference_steps"] == 30
        assert llamadas["sample_rate"] == 24000
        assert llamadas["audio"] is not None
        assert nombre == "hq.mp4"

    def test_minimax_usa_el_dict_de_salida(self, tmp_path):
        class _Pipe:
            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return {
                    "videos": np.zeros((4, 8, 8, 3), dtype=np.uint8),
                    "audio": None,
                    "sampling_rate": 44100,
                }

        pipe = _Pipe()
        spec = types.SimpleNamespace(
            guidance_scale=1.0, max_side=768,
            repo="MiniMaxAI/MiniMax-H3", key="MiniMax-H3-High",
        )

        diffusion_factory._run_video(
            pipe, self._req(fps=24), spec, str(tmp_path), lambda *a, **k: None,
            cancel=types.SimpleNamespace(is_set=lambda: False), steps=30,
        )

        assert pipe.kwargs["output"] == ["videos", "audio", "sampling_rate"]
        assert pipe.kwargs["prompt"] == "un zorro en la nieve"
        assert (tmp_path / "hq.mp4").is_file()

    def test_catalogo_declara_las_dos_familias(self):
        ltx = MODEL_CATALOG["LTX-Video-2.5"]
        minimax = MODEL_CATALOG["MiniMax-H3-High"]

        assert (ltx.engine, ltx.pipeline) == ("diffusers", "ltx2")
        assert (minimax.engine, minimax.pipeline) == ("diffusers", "minimax_h3")
        assert "LTX-2.5" in ltx.repo and "MiniMax-H3" in minimax.repo

    def test_wan22_apunta_al_repo_diffusers(self):
        wan = MODEL_CATALOG["Wan2.2-TI2V-5B"]

        assert wan.repo == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        assert wan.dtype == "bfloat16"
