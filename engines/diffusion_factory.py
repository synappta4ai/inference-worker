"""Factoría genérica de difusión para familias de imagen y video.

Cubre todos los modelos públicos con pipeline diffusers estándar:
- Imagen: SD 1.5, SDXL/Turbo, Flux (schnell/dev), Qwen-Image, HiDream
- Video: LTX-Video, Wan 2.1, HunyuanVideo, CogVideoX

Un solo motor paramétrico por familia: cada ModelSpec declara `pipeline`
(clave de PIPELINE_FACTORIES) + repo + defaults, y esta factoría hace la
carga cacheada, el loop de progreso real, la cancelación y el guardado.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import gc
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from typing import Callable

from .base import EngineContext, ModelSpec
import device as device_mod

logger = logging.getLogger("DiffusionFactory")

# Cache global de pipelines (repo, gpu) — el peso está en GB: nunca recargar.
_PIPELINES: dict[tuple[str, str, str, bool], object] = {}
_LOCK = threading.Lock()


def _has_cuda() -> bool:
    """true sólo si el acelerador elegido es NVIDIA (o ROCm).

    Se mantiene por compatibilidad: el worker ya no asume CUDA en ningún
    lado, usa `device` (CUDA / XPU / CPU).
    """
    return device_mod.current().backend == "cuda"


def _device_for(use_gpu: bool) -> device_mod.DeviceInfo:
    """Dispositivo real de la carga.

    `use_gpu=False` fuerza CPU (no importa torch); `True` detecta el mejor
    acelerador disponible: Intel Arc (XPU) o NVIDIA (CUDA).
    """
    return device_mod.current(use_accel=use_gpu)


def _enable_offload(pipe, dev: device_mod.DeviceInfo) -> None:
    """Deja el pipeline por etapas en el acelerador real (CUDA o XPU).

    Sin `device=` accelerate asume `cuda` y en una Intel Arc falla con
    "Torch not compiled with CUDA enabled". Si el diffusers instalado no
    acepta el parámetro, se deja el pipeline entero en el dispositivo.
    """
    try:
        if dev.backend == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_model_cpu_offload(device=dev.torch_device)
    except TypeError:
        pipe.to(dev.torch_device)
    except Exception as exc:  # noqa: BLE001 — offload es optimización
        logger.warning(
            "[Factory] offload no disponible (%s): pipeline entero en %s",
            exc, dev.torch_device,
        )
        pipe.to(dev.torch_device)


def _release_pipelines() -> int:
    """Suelta TODOS los pipelines cacheados y limpia cachés de torch.

    Los pipelines viejos quedan referenciados en _PIPELINES para siempre:
    empty_cache() solo no los libera. Devuelve cuántos se soltaron.
    """
    with _LOCK:
        n = len(_PIPELINES)
        _PIPELINES.clear()
    if n:
        gc.collect()
        device_mod.empty_cache()
        logger.info("[Factory] %d pipeline(s) cacheados liberados", n)
    return n


# RAM extra mientras se cargan los shards (intérprete, tensores temporales,
# buffers de activación). No es el modelo: es el costo fijo de cargarlo.
_RAM_OVERHEAD_GB = 1.5


def _load_need_gb(spec: ModelSpec, use_gpu: bool) -> tuple[float, str, float]:
    """Cuánta RAM necesita el modelo al cargar, medido con sus pesos REALES.

    El catálogo declara VRAM estimada (Wan-1.3B dice 6 GB), que en CPU no
    significa nada: sus safetensors pesan ~27 GB y el pipeline vive entero en
    RAM. Antes el guardia comparaba 6 x 1.5 = 9 GB contra 25 GB "libres" y
    dejaba cargar hasta que el sistema mataba el proceso a mitad de un shard.

    Devuelve (GB necesarios, de dónde sale el número, GB de pesos en disco).
    """
    try:
        from model_ops import weights_spec_bytes  # tardío: evita ciclo de imports

        weights_gb = weights_spec_bytes(spec) / 1024**3
    except Exception:  # noqa: BLE001 — sin medida real se usa el catálogo
        weights_gb = 0.0
    if weights_gb <= 0:
        # Sin pesos en disco no hay nada que medir: vuelve la estimación
        # declarada (sólo sirve como orden de magnitud).
        return spec.vram_gb * (1.1 if use_gpu else 1.5), "catálogo", 0.0
    if spec.quantize_4bit:
        # nf4 gasta ~0,5 byte por parámetro: los transformers (bf16) y el text
        # encoder (fp32) quedan en ~18 GB de RAM, más el pico de carga.
        return weights_gb * 0.30 + 2.0, "disco (4-bit)", weights_gb
    if use_gpu:
        # En GPU los pesos terminan en VRAM (y Wan cuantiza su text encoder a
        # 4-bit): en RAM queda el pico de carga, ~60 % del disco (fp32 → fp16).
        need = max(weights_gb * 0.6, spec.vram_gb * 1.1) + _RAM_OVERHEAD_GB
        return need, "disco", weights_gb
    # CPU: todo el pipeline se materializa en RAM, y la precisión efectiva
    # pesa: fp32 ocupa el doble que los safetensors fp16 del repo.
    factor = 2.0 if device_mod.dtype_name(spec.dtype, _device_for(False)) == "float32" else 1.1
    return weights_gb * factor + _RAM_OVERHEAD_GB, "disco", weights_gb


def _check_memory_before_load(spec: ModelSpec, use_gpu: bool) -> None:
    """Rechaza el modelo ANTES de cargar si no entra en la máquina.

    Sin este guardia, un modelo 14B en una laptop revienta el proceso con un
    abort de Rust (OOM no capturable) y tumba el worker entero. Corre dentro
    del hijo: si aun así se quedara sin memoria, muere el hijo y no el worker.

    Si no hay espacio, primero suelta pipelines cacheados (un SD-1.5 quedado
    de un job anterior puede ocupar los GB que este modelo necesita) y vuelve
    a medir; solo falla si aún así no cabe.
    """
    try:
        import psutil

        avail_gb = psutil.virtual_memory().available / 1024**3
    except Exception:
        return
    need_gb, basis, weights_gb = _load_need_gb(spec, use_gpu)
    if avail_gb >= need_gb:
        return
    _release_pipelines()
    try:
        avail_gb = psutil.virtual_memory().available / 1024**3
    except Exception:
        return
    if avail_gb >= need_gb:
        return
    detalle = (
        f"{weights_gb:.1f} GB de pesos en disco"
        if basis == "disco"
        else f"estimación del catálogo: ~{spec.vram_gb} GB"
    )
    raise MemoryError(
        f"el modelo '{spec.label}' no entra en esta máquina: necesita "
        f"~{need_gb:.1f} GB de RAM para cargar ({detalle}) y solo hay "
        f"{avail_gb:.1f} GB libres. Probá un modelo más chico, liberá memoria "
        "o usá una máquina con más memoria."
    )


# ----------------------------------------------------------------------
# Carga por familia
# ----------------------------------------------------------------------

def _place_image_pipeline(pipe, dev, use_gpu: bool) -> None:
    """Deja el pipeline listo para SU dispositivo.

    - CUDA/XPU: offload de modelos (entra y sale de VRAM); es lo que hace
      entrar SDXL/Flux en 8 GB.
    - CPU: fp32 + attention slicing + VAE slicing/tiling. Sin esto, SD-1.5 en
      una iGPU Ryzen arma todo el pipeline de golpe y el SO mata el proceso.
    """
    if not use_gpu or not dev.is_gpu:
        pipe.enable_attention_slicing()
        _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
        _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
        logger.info(
            "[Factory] CPU (%s, %s): attention slicing + VAE slicing/tiling",
            dev.name, dev.pretty_precision,
        )
        return
    _enable_offload(pipe, dev)


def _load_image_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    import torch
    from diffusers import (
        FluxPipeline,
        StableDiffusionPipeline,
        StableDiffusionXLPipeline,
    )

    dev = _device_for(use_gpu)
    nombre_dtype = device_mod.dtype_name(dtype_str, dev)
    dtype = getattr(torch, nombre_dtype)
    if "flux" in repo.lower():
        cls = FluxPipeline
    elif "sdxl" in repo.lower() or "xl-base" in repo.lower():
        cls = StableDiffusionXLPipeline
    else:
        cls = StableDiffusionPipeline

    logger.info(
        "[Factory] imagen %s · %s (pedido %s)", repo, dev.describe(), dtype_str
    )
    # Sin pesos en disco no se genera: la descarga se pide desde /gpu
    # (modo personal) en vez de saturar la máquina por sorpresa.
    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(repo)
    pipe = cls.from_pretrained(repo, torch_dtype=dtype)
    _place_image_pipeline(pipe, dev, use_gpu)
    return pipe


def _enable_vae_opt(pipe, *names: str) -> None:
    """Activa slicing/tiling del VAE, esté donde esté el método.

    No todos los pipelines exponen `enable_vae_slicing` (WanPipeline solo tiene
    el del VAE: `pipe.vae.enable_slicing`), y en CPU es la única forma de que
    quepa un video. Es una optimización: si no existe, se genera igual.
    """
    for target in (getattr(pipe, "vae", None), pipe):
        if target is None:
            continue
        for name in names:
            fn = getattr(target, name, None)
            if not callable(fn):
                continue
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 — optimización best-effort
                logger.warning("[Factory] no pude activar %s: %s", name, exc)
            return


def _offload_sequentially(pipe, dtype=None, dev=None) -> None:
    """Uso secuencial de la VRAM: TE, transformer y VAE nunca conviven.

    Medido en la RTX 5070 (8 GB): con el pipeline entero residente el driver
    paginaba pesos a RAM del sistema (0 GB físicos libres) y un paso de
    denoising tardaba 141 s en vez de 0,8 s. El text encoder 4-bit solo ya pide
    5,5 GB, así que tampoco alcanza para tenerlo residente junto al resto.

    El transformer (2,65 GB en fp16) y el VAE entran en VRAM con hooks de
    accelerate y vuelven a CPU al terminar (`release_vram`); el text encoder se
    sube para codificar el prompt y baja dentro del mismo `encode_prompt`.
    """
    import torch
    from accelerate import cpu_offload_with_hook

    dev = dev or _device_for(True)
    # El VAE se llama con `.decode()`, así que su hook va en el módulo entero
    # (diffusers aplica `apply_forward_hook` ahí). Wan 2.2 TI2V-5B trae dos
    # transformers (transformer + transformer_2): los dos entran por turno.
    for name in ("transformer", "transformer_2"):
        modulo = getattr(pipe, name, None)
        if modulo is not None:
            cpu_offload_with_hook(modulo, dev.torch_device)
    cpu_offload_with_hook(pipe.vae, dev.torch_device)

    te = getattr(pipe, "text_encoder", None)
    if te is None:
        return
    # bnb cuantiza 144 capas a 4-bit pero deja el embedding (1,96 GB) y las FFN
    # `wo` en fp32 (24 x 0,16 GB; UMT5 las marca `_keep_in_fp32_modules`).
    # `te.to(dtype)` lo bloquea bnb, así que se castea parámetro por parámetro.
    destino = dtype or torch.float16
    for prm in te.parameters():
        if prm.dtype == torch.float32:
            prm.data = prm.data.to(destino)

    _wrap_encode_prompt(pipe, te, torch, dev)

    # El primer forward del TE paga ~40 s de kernels de bitsandbytes (el
    # segundo tarda 0,4 s). Se hace acá, mientras la carga ya está pagando la
    # cuantización, y se devuelve el TE a RAM para no dejar 5,5 GB ociosos.
    _warmup_text_encoder(pipe, te, torch, dev)
    te.to("cpu")
    device_mod.empty_cache(dev)


def _wrap_encode_prompt(pipe, te, torch, dev=None) -> None:
    """Sube el TE para codificar y lo baja dentro del mismo `encode_prompt`.

    No alcanza con moverlo antes del `pipe(...)`: el encode ocurre dentro, y el
    TE (5,5 GB en 4-bit) no entra en VRAM junto al transformer. Por eso se
    envuelve el método del pipeline en vez de duplicar acá su firma, que cambia
    entre familias de video.
    """
    if getattr(pipe, "_bm_encode_wrapped", False):
        return
    dev = dev or _device_for(True)
    original = pipe.encode_prompt

    @functools.wraps(original)
    def encode_then_offload(*args, **kwargs):
        t0 = time.time()
        te.to(dev.torch_device)
        t1 = time.time()
        try:
            out = original(*args, **kwargs)
        finally:
            t2 = time.time()
            te.to("cpu")
            device_mod.empty_cache(dev)
        logger.info(
            "[Factory] encode del prompt en %.1f s (subir %.1f, forward %.1f, "
            "bajar %.1f)", time.time() - t0, t1 - t0, t2 - t1, time.time() - t2
        )
        return out

    pipe.encode_prompt = encode_then_offload
    pipe._bm_encode_wrapped = True


def _warmup_text_encoder(pipe, te, torch, dev=None) -> None:
    """Adelanta el primer forward del text encoder durante la carga.

    Medido en la RTX 5070: ese forward cuesta ~40 s (init de kernels de
    bitsandbytes) y los siguientes 0,4 s. Hacerlo al cargar deja el primer job
    con el mismo tiempo que los demás. Es un adelanto, no un requisito: si el
    pipeline no expone tokenizer o el forward falla, se sigue igual.
    """
    tokenizer = getattr(pipe, "tokenizer", None)
    if not callable(tokenizer):
        return
    dev = dev or _device_for(True)
    t0 = time.time()
    try:
        largos = [64]
        maximo = getattr(tokenizer, "model_max_length", 64)
        if isinstance(maximo, int) and 0 < maximo < 10**6:
            largos.append(maximo)
        ids = tokenizer(
            ["calentamiento"],
            padding="max_length",
            max_length=min(largos),
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(dev.torch_device)
        with torch.no_grad():
            te(ids)
    except Exception as exc:  # noqa: BLE001 — best-effort
        logger.warning("[Factory] calentamiento del text encoder falló: %s", exc)
        return
    logger.info("[Factory] text encoder caliente en %.1f s", time.time() - t0)


# ----------------------------------------------------------------------
# Familias de video de alta gama (LTX-2.5, MiniMax-H3 y Pika H3 Flex)
# ----------------------------------------------------------------------
# Todas existen en diffusers >= 0.43 (el ModularPipeline de MiniMax-H3 y el
# de Pika H3 Flex, con el cargador de LoRA MiniMaxH3LoraLoaderMixin).
# requirements.txt fija esa pila (diffusers 0.43 + transformers 5.x). Igual se
# importan tarde y, si no están, el worker dice qué instalar en vez de fallar
# con AttributeError en medio de la carga.
MIN_HQ_DIFFUSERS = "0.43"


def _import_pipeline_class(name: str):
    """Clase del pipeline de video HQ, o RuntimeError con qué instalar."""
    import diffusers

    cls = getattr(diffusers, name, None)
    if cls is None:
        instalado = getattr(diffusers, "__version__", "desconocida")
        raise RuntimeError(
            f"este modelo necesita diffusers>={MIN_HQ_DIFFUSERS} "
            f"(instalado: {instalado}): la clase {name} todavía no "
            "existe. Actualizá el worker (requirements.txt) o corré "
            "pip install -U -r requirements.txt para instalar la pila de "
            "video HQ."
        )
    return cls


def _video_family(repo: str) -> str:
    """Familia diffusers de video a partir del repo de pesos.

    `ltx-2` / `ltx2` va antes que `ltx` a propósito: LTX-2.5 y LTX-Video 0.9
    comparten prefijo y no comparten pipeline.
    """
    lower = (repo or "").lower()
    if "ltx-2" in lower or "ltx2" in lower:
        return "ltx2"
    if "minimax" in lower:
        return "minimax"
    if "ltx" in lower:
        return "ltx"
    if "wan" in lower:
        return "wan"
    if "hunyuan" in lower:
        return "hunyuan"
    if "cogvideo" in lower:
        return "cogvideo"
    return ""


def _load_minimax_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    """MiniMax-H3: ModularPipeline con workflow `t2va` (texto → video + audio).

    No es un DiffusionPipeline: se cargan bloques por workflow y el
    ComponentsManager mueve cada componente dentro y fuera de la GPU. Los
    otros workflows (`fl2va`, `ref2va`) piden keyframes o referencias, que el
    job del gateway no manda, así que sólo se sirve texto a video con audio.
    """
    import torch

    ModularPipeline = _import_pipeline_class("ModularPipeline")
    ComponentsManager = _import_pipeline_class("ComponentsManager")

    dev = _device_for(use_gpu)
    dtype = getattr(torch, device_mod.dtype_name(dtype_str, dev))

    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(repo)
    kwargs: dict = {}
    manager = None
    if use_gpu:
        # Los dos transformers (61,7 GB cada uno) no conviven en una GPU: el
        # manager los sube por bloques y los devuelve a CPU al terminar.
        manager = ComponentsManager()
        kwargs["components_manager"] = manager

    logger.info(
        "[Factory] MiniMax-H3 %s · %s (%s)", repo, dev.describe(), dtype_str
    )
    pipe = ModularPipeline.from_pretrained(repo, workflow="t2va", **kwargs)
    # workflow explícito también al cargar: nunca toca transformer_ref/ (61,7 GB
    # que pertenecen a ref2va y no se descargan).
    pipe.load_components(workflow="t2va", dtype=dtype)
    if manager is not None:
        manager.enable_auto_cpu_offload(device=dev.torch_device)
        logger.info("[Factory] MiniMax-H3 por bloques fuera de la GPU")
    return pipe


def _hq_dtype(torch) -> dict:
    """dtype por componente de los pipelines de video HQ: VAE en fp32."""
    return {"vae": torch.float32, "audio_vae": torch.float32,
            "default": torch.bfloat16}


def _hq_manager():
    """ComponentsManager: mueve cada componente dentro y fuera de la GPU."""
    return _import_pipeline_class("ComponentsManager")()


def _load_pika_h3_flex_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    """Pika H3 Flex: ModularPipeline de seis pasos con su adaptador fl2va.

    El adaptador `fl2va/adapter.safetensors` sirve los workflows `fl2va`
    (`prompt` y, opcionalmente, la primera imagen) y `t2va` (sólo texto): los
    dos usan `transformer/`. `ref2va` usa el otro transformer y no se carga
    acá. Seis pasos fijos: el pipeline no acepta `num_inference_steps`.
    """
    import torch

    ModularPipeline = _import_pipeline_class("ModularPipeline")
    dev = _device_for(use_gpu)

    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(repo)
    kwargs: dict = {}
    manager = None
    if use_gpu:
        # 61,7 GB de transformer + 62 GB de text encoder no conviven en una
        # GPU: el manager los sube por bloques y los devuelve a CPU.
        manager = _hq_manager()
        kwargs["components_manager"] = manager

    logger.info(
        "[Factory] Pika H3 Flex %s · %s (%s)", repo, dev.describe(), dtype_str
    )
    pipe = ModularPipeline.from_pretrained(repo, workflow="fl2va", **kwargs)
    pipe.load_components(dtype=_hq_dtype(torch))
    pipe.load_lora_weights(repo, weight_name="fl2va/adapter.safetensors")
    if manager is not None:
        manager.enable_auto_cpu_offload(device=dev.torch_device)
        logger.info("[Factory] Pika H3 Flex por bloques fuera de la GPU")
    return pipe


def _load_pika_lora_pipeline(spec: ModelSpec, use_gpu: bool):
    """MiniMax-H3 (t2va) con la LoRA Turbo de Pika H3 Flex.

    La LoRA es un archivo de la comunidad con el formato `diffusion_model.*`;
    el mixin de MiniMax-H3 lo convierte y lo aplica sobre los pesos base. El
    archivo es el de 4 pasos fl2va, que entrena sobre el mismo transformer que
    usa t2va.
    """
    import torch

    ModularPipeline = _import_pipeline_class("ModularPipeline")
    dev = _device_for(use_gpu)
    base_repo = spec.base_repo or "MiniMaxAI/MiniMax-H3"

    from model_ops import local_repo_file, require_spec_weights

    require_spec_weights(spec)
    weight = next(iter(spec.allow_patterns or ()), "")
    weight_path = local_repo_file(spec.repo, weight) if weight else ""
    if not weight_path:
        raise RuntimeError(
            f"no encontré {weight or 'la LoRA'} en la caché de '{spec.repo}'. "
            "Descargala desde el panel Tu GPU y reintentá."
        )
    kwargs: dict = {}
    manager = None
    if use_gpu:
        manager = _hq_manager()
        kwargs["components_manager"] = manager

    logger.info(
        "[Factory] MiniMax-H3 + LoRA Pika (%s) · %s", weight, dev.describe()
    )
    pipe = ModularPipeline.from_pretrained(base_repo, workflow="t2va", **kwargs)
    pipe.load_components(workflow="t2va", dtype=torch.bfloat16)
    pipe.load_lora_weights(weight_path)
    if manager is not None:
        manager.enable_auto_cpu_offload(device=dev.torch_device)
        logger.info("[Factory] MiniMax-H3 + LoRA Pika por bloques fuera de la GPU")
    return pipe


def _load_wan_vace_pipeline(spec: ModelSpec, use_gpu: bool):
    """Wan 2.1 VACE 1.3B: WanVACEPipeline (diffusers).

    Acepta texto suelto (texto → video) y una imagen de referencia
    (`reference_images`), que es lo único que el pedido puede transportar: el
    video/máscara de control de VACE no viaja en el proto.
    """
    import torch

    WanVACEPipeline = _import_pipeline_class("WanVACEPipeline")
    dev = _device_for(use_gpu)
    if use_gpu and dev.backend != "cuda":
        raise RuntimeError(
            f"Wan VACE no está soportado en {dev.display}: el text encoder "
            "necesita cuantización 4-bit (bitsandbytes sólo corre en CUDA). "
            "En esta máquina funcionan SD-1.5 y SD-Turbo."
        )
    dtype = getattr(torch, device_mod.dtype_name("bfloat16", dev))
    kwargs: dict = {"torch_dtype": dtype}
    if use_gpu:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Wan VACE en GPU requiere 'bitsandbytes' para cuantizar el "
                "text encoder (21 GB fp32 -> ~2,5 GB); instalalo y reintenta"
            ) from exc
        from diffusers.quantizers import PipelineQuantizationConfig

        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=["text_encoder"],
        )

    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(spec.repo or "")
    logger.info(
        "[Factory] Wan VACE %s · %s", spec.repo, dev.describe()
    )
    pipe = WanVACEPipeline.from_pretrained(spec.repo or "", **kwargs)
    if use_gpu:
        device_mod.empty_cache(dev)
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            vae.to(torch.float32)
        if "quantization_config" in kwargs:
            _offload_sequentially(pipe, dtype, dev)
        else:
            _enable_offload(pipe, dev)
    else:
        pipe.enable_attention_slicing()
        _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


def _load_svd_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    """Stable Video Diffusion XT: imagen → video con StableVideoDiffusionPipeline.

    Sólo hay pesos fp16 (`variant="fp16"`): el repo trae además copias fp32
    y single-file que el catálogo ignora para no bajar lo mismo tres veces.
    """
    import torch

    StableVideoDiffusionPipeline = _import_pipeline_class(
        "StableVideoDiffusionPipeline"
    )
    dev = _device_for(use_gpu)
    dtype = torch.float16

    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(repo)
    logger.info("[Factory] SVD %s · %s", repo, dev.describe())
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        repo, torch_dtype=dtype, variant="fp16",
    )
    if use_gpu:
        device_mod.empty_cache(dev)
        _enable_offload(pipe, dev)
    else:
        pipe.enable_attention_slicing()
    _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


def _load_minimax_singularity_pipeline(spec: ModelSpec, use_gpu: bool):
    """MiniMax-H3 ref2va con el transformer_ref de Singularity V3.

    Los componentes (text encoder, VAE, audio VAE, tokenizer…) y la config
    salen de MiniMax-H3. El transformer_ref se arma con el archivo único de
    Singularity (formato del checkpoint original de MiniMax) usando
    `from_single_file`, que trae el conversor de diffusers.
    """
    import torch

    ModularPipeline = _import_pipeline_class("ModularPipeline")
    Transformer = _import_pipeline_class("MiniMaxH3Transformer3DModel")
    dev = _device_for(use_gpu)
    base_repo = spec.base_repo or "MiniMaxAI/MiniMax-H3"

    from model_ops import local_repo_file, require_spec_weights

    require_spec_weights(spec)
    weight = next(iter(spec.allow_patterns or ()), "")
    weight_path = local_repo_file(spec.repo, weight) if weight else ""
    if not weight_path:
        raise RuntimeError(
            f"no encontré {weight or 'los pesos'} en la caché de '{spec.repo}'. "
            "Descargalos desde el panel Tu GPU y reintentá."
        )
    kwargs: dict = {}
    manager = None
    if use_gpu:
        manager = _hq_manager()
        kwargs["components_manager"] = manager

    logger.info(
        "[Factory] MiniMax-H3 Singularity V3 (%s) · %s", weight, dev.describe()
    )
    pipe = ModularPipeline.from_pretrained(base_repo, workflow="ref2va", **kwargs)
    pipe.load_components(workflow="ref2va", dtype=torch.bfloat16)
    transformer = Transformer.from_single_file(
        weight_path, config=base_repo, subfolder="transformer_ref",
    )
    pipe.update_components(transformer_ref=transformer)
    if manager is not None:
        manager.enable_auto_cpu_offload(device=dev.torch_device)
        logger.info("[Factory] MiniMax-H3 Singularity por bloques fuera de la GPU")
    return pipe


def _load_video_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    """Carga un pipeline de texto-a-video según su familia diffusers."""
    import torch
    from diffusers import (
        CogVideoXPipeline,
        HunyuanVideoPipeline,
        LTXPipeline,
        WanPipeline,
    )

    dev = _device_for(use_gpu)
    family = _video_family(repo)
    wan = family == "wan"
    pedido = dtype_str
    if use_gpu and wan and dtype_str != "bfloat16":
        # Wan en fp16 satura al decodificar clips largos (5 bits de exponente
        # contra los 8 de bf16) y el video sale lavado. En Blackwell bf16 corre
        # a la misma velocidad, así que no cuesta tiempo.
        pedido = "bfloat16"
        logger.info("[Factory] Wan en GPU con bfloat16 (pedido %s)", dtype_str)
    if use_gpu and wan and dev.backend != "cuda":
        # El UMT5-XXL en fp16 pide ~10,6 GB y sólo entra cuantizado a 4-bit, y
        # bitsandbytes 4-bit no tiene kernels de XPU. Mejor decirlo claro que
        # fallar a mitad de la carga en una Arc.
        raise RuntimeError(
            f"Wan no está soportado en {dev.display}: el text encoder necesita "
            "cuantización 4-bit (bitsandbytes sólo corre en CUDA). En esta "
            "máquina funcionan SD-1.5 y SD-Turbo."
        )
    dtype = getattr(torch, device_mod.dtype_name(pedido, dev))
    if family == "minimax":
        return _load_minimax_pipeline(repo, use_gpu, dtype_str)
    if family == "ltx2":
        cls = _import_pipeline_class("LTX2Pipeline")
    elif family == "ltx":
        cls = LTXPipeline
    elif family == "wan":
        cls = WanPipeline
    elif family == "hunyuan":
        cls = HunyuanVideoPipeline
    elif family == "cogvideo":
        cls = CogVideoXPipeline
    else:
        raise ValueError(f"familia de video no soportada para {repo}")

    logger.info(
        "[Factory] video %s · %s (pedido %s)", repo, dev.describe(), dtype_str
    )
    kwargs = {"torch_dtype": dtype}
    if use_gpu and wan:
        # El UMT5-XXL en fp16 pide ~10,6 GB: sin 4-bit Wan-1.3B no entra en 8.
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Wan en GPU requiere 'bitsandbytes' para cuantizar el text "
                "encoder (21 GB fp32 -> ~2,5 GB); instalalo y reintenta"
            ) from exc
        # diffusers >= 0.34 cuantiza por componente con
        # PipelineQuantizationConfig (`text_encoder_quant_config` no existe).
        from diffusers.quantizers import PipelineQuantizationConfig

        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=["text_encoder"],
        )
        logger.info("[Factory] text encoder a 4-bit (nf4): ahorra ~18 GB")

    from model_ops import require_weights  # tardío: evita ciclo de imports

    require_weights(repo)
    pipe = cls.from_pretrained(repo, **kwargs)
    if use_gpu:
        # La cuantización deja ~5 GB de área de trabajo en el allocator: si no
        # se devuelve, el job arranca paginando pesos a RAM del sistema.
        device_mod.empty_cache(dev)
        if wan:
            # El VAE en fp16 desborda al decodificar un clip largo: los latentes
            # de 81 frames tienen picos fuera de rango y el frame sale lavado.
            # En fp32 son ~0,5 GB y va offloadeado, así que no quita VRAM.
            vae = getattr(pipe, "vae", None)
            if vae is not None:
                vae.to(torch.float32)
                logger.info("[Factory] VAE de %s en fp32 para el decode", repo)
        if "quantization_config" in kwargs:
            _offload_sequentially(pipe, dtype, dev)
            logger.info(
                "[Factory] %s por etapas: text encoder 4-bit, transformer y VAE "
                "entran y salen de VRAM",
                repo,
            )
        else:
            _enable_offload(pipe, dev)
    else:
        pipe.enable_attention_slicing()
        _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
    # Tiling también en GPU: sin él el decode de 81 frames se va de los 8 GB y
    # el driver pagina (medido: 16 min sin devolver un solo frame, GPU al 100 %
    # pero a 33 W). Se pierde algo de detalle en las costuras, pero es lo único
    # que entra en una laptop de 8 GB.
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


def _load_wan_gguf_pipeline(spec: ModelSpec, use_gpu: bool):
    """Wan 2.2 TI2V-5B con transformer GGUF y componentes del repo base.

    El repo GGUF sólo trae el transformer cuantizado (y el VAE convertido):
    text encoder, tokenizer, scheduler y VAE salen de `base_repo`, que se
    descarga sin su transformer (lo reemplaza el GGUF).
    """
    import torch
    from diffusers import (
        GGUFQuantizationConfig,
        WanPipeline,
        WanTransformer3DModel,
    )

    from model_ops import gguf_transformer_path, require_spec_weights

    dev = _device_for(use_gpu)
    if use_gpu and dev.backend != "cuda":
        raise RuntimeError(
            f"Wan GGUF no está soportado en {dev.display}: el text encoder "
            "necesita cuantización 4-bit (bitsandbytes sólo corre en CUDA). "
            "En esta máquina funcionan SD-1.5 y SD-Turbo."
        )
    # Igual que el Wan normal: bf16 evita clips lavados en el decode.
    dtype = getattr(torch, device_mod.dtype_name("bfloat16", dev))
    require_spec_weights(spec)
    gguf_file = gguf_transformer_path(spec)
    logger.info(
        "[Factory] Wan GGUF %s · %s", os.path.basename(gguf_file),
        dev.describe(),
    )
    # La config del transformer sale del repo base (dim del TI2V-5B, no el
    # default 5120 del 14B): sin esto el GGUF no entra por forma.
    transformer = WanTransformer3DModel.from_single_file(
        gguf_file,
        config=spec.base_repo,
        subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype,
    )
    kwargs: dict[str, object] = {
        "torch_dtype": dtype,
        "transformer": transformer,
    }
    if use_gpu:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Wan GGUF en GPU requiere 'bitsandbytes' para cuantizar el "
                "text encoder (21 GB fp32 -> ~2,5 GB); instalalo y reintenta"
            ) from exc
        from diffusers.quantizers import PipelineQuantizationConfig

        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=["text_encoder"],
        )
        logger.info("[Factory] text encoder a 4-bit (nf4): ahorra ~18 GB")

    pipe = WanPipeline.from_pretrained(spec.base_repo, **kwargs)
    if use_gpu:
        device_mod.empty_cache(dev)
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            vae.to(torch.float32)
        _offload_sequentially(pipe, dtype, dev)
        logger.info(
            "[Factory] %s por etapas: text encoder 4-bit, transformer GGUF y "
            "VAE entran y salen de VRAM",
            spec.key,
        )
    else:
        pipe.enable_attention_slicing()
        _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


def _load_wan_4bit_pipeline(spec: ModelSpec, use_gpu: bool):
    """Wan grande con transformers y text encoder en 4-bit (nf4).

    El disco no baja (se usan los mismos pesos del repo), pero la RAM sí:
    los 27B de los dos transformers pasan de ~54 GB a ~14 GB y el UMT5 de
    ~21 GB a ~3 GB. En 8 GB de VRAM el offload secuencial los va turnando;
    es lento, pero cabe. bitsandbytes 4-bit sólo tiene kernels CUDA.
    """
    import torch
    from diffusers import WanPipeline
    from diffusers.quantizers import PipelineQuantizationConfig

    from model_ops import require_spec_weights

    if not use_gpu:
        raise RuntimeError(
            f"'{spec.key}' usa bitsandbytes 4-bit y necesita GPU CUDA. En CPU "
            "no es viable; usá un modelo más chico."
        )
    dev = _device_for(True)
    if dev.backend != "cuda":
        raise RuntimeError(
            f"'{spec.key}' usa bitsandbytes 4-bit y sólo corre en CUDA "
            f"(detectado: {dev.display})."
        )
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "este modelo requiere 'bitsandbytes' para cargar en 4-bit; "
            "instalalo y reintenta"
        ) from exc

    dtype = getattr(torch, device_mod.dtype_name("bfloat16", dev))
    components = list(spec.quantize_4bit or ())
    require_spec_weights(spec)
    logger.info(
        "[Factory] %s en 4-bit (nf4): %s · %s", spec.key,
        ", ".join(components), dev.describe(),
    )
    kwargs: dict[str, object] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "quantization_config": PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                # Doble cuantización: recorta ~1 GB por cada 14B y deja aire
                # para las activaciones en una GPU de 8 GB (sin esto el
                # transformer no entra y el driver pagina cada paso).
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=components,
        ),
    }
    pipe = WanPipeline.from_pretrained(spec.repo, **kwargs)
    device_mod.empty_cache(dev)
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        # El VAE en fp16 lava los clips largos; en fp32 va offloadeado.
        vae.to(torch.float32)
    _offload_sequentially(pipe, dtype, dev)
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


def _load_upscale_pipeline(repo: str, use_gpu: bool, dtype_str: str):
    """Carga un pipeline de upscaling (SD x4) sobre una imagen ya generada."""
    import torch
    from diffusers import StableDiffusionUpscalePipeline

    from model_ops import require_weights

    dev = _device_for(use_gpu)
    dtype = getattr(torch, device_mod.dtype_name(dtype_str, dev))
    logger.info("[Factory] upscaler %s · %s", repo, dev.describe())
    require_weights(repo)
    pipe = StableDiffusionUpscalePipeline.from_pretrained(repo, torch_dtype=dtype)
    if use_gpu:
        _enable_offload(pipe, dev)
    else:
        pipe.enable_attention_slicing()
        _enable_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
    _enable_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    return pipe


LOADERS = {
    "image": _load_image_pipeline,
    "video": _load_video_pipeline,
    "upscale": _load_upscale_pipeline,
}


def _pipeline_loaded(spec: ModelSpec, use_gpu: bool) -> bool:
    """true si este proceso ya tiene el pipeline cargado y cacheado."""
    variant = "gguf" if spec.base_repo and spec.allow_patterns else (
        "4bit" if spec.quantize_4bit else "")
    with _LOCK:
        return (spec.pipeline, variant, spec.repo, use_gpu) in _PIPELINES


def release_vram(pipe) -> None:
    """Devuelve a RAM las componentes con hook de offload al terminar un job.

    Sin esto el transformer y el VAE quedan en VRAM entre jobs (el pipeline
    sigue cacheado en RAM, que es barato de volver a subir).
    """
    for module in list(getattr(pipe, "components", {}).values()):
        hook = getattr(module, "_hf_hook", None)
        if hook is None:
            continue
        try:
            # Hay dos tipos de hook: los de `cpu_offload_with_hook`
            # (`UserCpuOffloadHook`, con `offload()`) y el `CpuOffload` de
            # `enable_model_cpu_offload`, que sólo sabe volver a CPU por
            # `init_hook(module)`.
            apagar = getattr(hook, "offload", None)
            if callable(apagar):
                apagar()
            else:
                iniciar = getattr(hook, "init_hook", None)
                if callable(iniciar):
                    iniciar(module)
        except Exception:  # noqa: BLE001 — limpieza best-effort
            pass
    device_mod.empty_cache()


def _get_pipeline(spec: ModelSpec, use_gpu: bool):
    # Un mode fuera de LOADERS es una spec mal declarada (engine diffusers con
    # un modo que no es de difusión): mejor decirlo acá, con modelo y modo, que
    # dejar que reviente el dict. Se valida antes de la caché para que el error
    # no dependa de si el pipeline ya estaba cargado.
    _validate_mode(spec)
    _reject_image_to_video(spec)
    loader = LOADERS[spec.mode]
    # Dos entradas pueden compartir repo con cargas distintas (14B normal y
    # 4-bit): la variante entra en la clave para no devolver el pipeline
    # equivocado.
    variant = _pipeline_variant(spec)
    key = (spec.pipeline, variant, spec.repo, use_gpu)
    with _LOCK:
        if key in _PIPELINES:
            return _PIPELINES[key]
        if variant == "gguf":
            pipe = _load_wan_gguf_pipeline(spec, use_gpu)
        elif variant == "4bit":
            pipe = _load_wan_4bit_pipeline(spec, use_gpu)
        elif variant == "pika_flex":
            pipe = _load_pika_h3_flex_pipeline(spec.repo or "", use_gpu, spec.dtype)
        elif variant == "pika_lora":
            pipe = _load_pika_lora_pipeline(spec, use_gpu)
        elif variant == "singularity":
            pipe = _load_minimax_singularity_pipeline(spec, use_gpu)
        elif variant == "vace":
            pipe = _load_wan_vace_pipeline(spec, use_gpu)
        elif variant == "svd":
            pipe = _load_svd_pipeline(spec.repo or "", use_gpu, spec.dtype)
        else:
            pipe = loader(spec.repo, use_gpu, spec.dtype)
        _PIPELINES[key] = pipe
        return pipe


def _pipeline_variant(spec: ModelSpec) -> str:
    """Carga especial según la spec (también es la variante de la caché).

    El GGUF sólo cuando el repo base aporta los componentes y el transformer
    llega en un `.gguf`; las demás entradas con repo base (LoRA de Pika,
    Singularity V3) tienen su propio loader.
    """
    pipeline = (spec.pipeline or "").lower()
    if pipeline == "pika_h3_flex":
        return "pika_flex"
    if pipeline == "pika_h3_lora":
        return "pika_lora"
    if pipeline == "minimax_h3_ref2va":
        return "singularity"
    if pipeline == "wan_vace":
        return "vace"
    if pipeline == "svd":
        return "svd"
    if spec.base_repo and spec.allow_patterns and any(
        str(p).lower().endswith(".gguf") for p in spec.allow_patterns
    ):
        return "gguf"
    if spec.quantize_4bit:
        return "4bit"
    return ""


# ----------------------------------------------------------------------
# Ejecución bloqueante (thread del executor)
# ----------------------------------------------------------------------

class _CancelledError(RuntimeError):
    pass


def _run_image(pipe, req, spec: ModelSpec, report: Callable, cancel, steps: int):
    from PIL import Image

    def on_step_end(_p, step_index, _t, cb_kwargs):
        if cancel.is_set():
            raise _CancelledError()
        report(min(step_index + 1, steps) / steps * 88.0, "GENERATING")
        return {}

    generator = device_mod.generator(req.seed)

    kwargs = dict(
        prompt=req.prompt or "",
        width=spec.max_side,
        height=spec.max_side,
        num_inference_steps=steps,
        callback_on_step_end=on_step_end,
    )
    if spec.guidance_scale:
        kwargs["guidance_scale"] = spec.guidance_scale
    if (req.negative_prompt or "").strip() and "flux" not in spec.repo.lower():
        kwargs["negative_prompt"] = req.negative_prompt
    if generator is not None:
        kwargs["generator"] = generator

    result = pipe(**kwargs)
    image = result.images[0]
    # Recorte/escala al aspect ratio solicitado (width/height del job).
    target_w = req.width or spec.max_side
    target_h = req.height or spec.max_side
    if (target_w, target_h) != image.size:
        image = image.resize((max(8, target_w), max(8, target_h)), Image.LANCZOS)
    return image


# Los pipelines de video exigen lados múltiplos de 32 (LTX) o 16 (Wan):
# redondear a 32 cumple las dos familias.
_VIDEO_DIM_STEP = 32


def _round_to_step(value: float, step: int = _VIDEO_DIM_STEP) -> int:
    return max(step, int(round(value / step)) * step)


# Negative prompt oficial de Wan. Sin él el sampler no tiene nada que empuje
# fuera de "imagen plana": los clips salen lavados (brillo medio 201/255) y
# casi estáticos. Solo se usa cuando el job no manda uno propio.
_WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def _video_frames(value, cap: int = 0) -> int:
    """`num_frames` en 4k+1, como espera el VAE temporal de Wan.

    Comprime el tiempo 4:1 y agrega el frame inicial: con 80 (múltiplo de 16
    "redondo") el último grupo de latentes queda incompleto y se decodifican
    frames de relleno. 257 es el máximo que banca el modelo. `cap` es el tope
    por modelo (`spec.max_frames`): en 8 GB un clip largo tarda horas.
    """
    tope = 257
    if int(cap or 0) > 0:
        tope = min(tope, int(cap))
    frames = max(8, min(int(value or 48), tope))
    return max(5, min(4 * int(round((frames - 1) / 4)) + 1, tope))


def _video_dims(req, spec: ModelSpec) -> tuple[int, int]:
    """Dimensiones del video a partir del tamaño pedido (width/height del job).

    Se usa el tamaño pedido (redondeado a múltiplos de 32) y sólo se achica si
    se pasa del `max_side` del modelo. Nunca se agranda: pedir 480p generaba
    704x1216 con max_side 720 (2,2x más píxeles y ~10 min por paso). Sin
    width/height se usa un cuadrado del `max_side`.
    """
    max_side = _round_to_step(float(getattr(spec, "max_side", 0) or 512))
    target_w = int(getattr(req, "width", 0) or 0)
    target_h = int(getattr(req, "height", 0) or 0)
    if target_w <= 0 or target_h <= 0:
        return max_side, max_side
    scale = min(1.0, max_side / float(min(target_w, target_h)))
    width = max(32, _round_to_step(target_w * scale))
    height = max(32, _round_to_step(target_h * scale))
    return width, height


def _accepts_step_callback(pipe) -> bool:
    """¿El `__call__` del pipeline acepta `callback_on_step_end`?

    LTX-2/2.5 y los ModularPipeline no exponen el mismo gancho que Wan o LTX
    0.9: pasárselo a ciegas revienta con TypeError. Con esto la cancelación
    sigue funcionando donde existe y el resto reporta progreso por etapa.
    """
    try:
        params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):  # firmas que Python no puede leer
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return "callback_on_step_end" in params
    return "callback_on_step_end" in params


def _mux_video(frames, out_path: str, fps: int, report: Callable,
               audio=None, sample_rate=None) -> None:
    """Escribe el MP4; con audio lo mezcla con el encoder de diffusers.

    LTX-2.5 y MiniMax-H3 devuelven video y sonido del mismo paso de denoising.
    Tirar el audio dejaba clips mudos, así que cuando viene se mezcla acá.
    """
    if audio is None:
        import imageio

        with imageio.get_writer(
            out_path, fps=fps, codec="libx264", quality=7,
            pixelformat="yuv420p",
        ) as writer:
            for i, frame in enumerate(frames):
                import numpy as _np

                arr = frame if isinstance(frame, _np.ndarray) else _np.asarray(frame)
                writer.append_data(arr)
                if i % 24 == 0:
                    report(90 + (i / max(1, len(frames))) * 8.0, "POSTPROCESSING")
        return

    from diffusers.utils import encode_video

    encode_video(
        frames, fps=fps, output_path=out_path, audio=audio,
        audio_sample_rate=sample_rate,
    )
    report(98.0, "POSTPROCESSING")


def _run_svd_video(pipe, req, spec: ModelSpec, out_dir: str, report: Callable,
                   cancel, steps: int):
    """Stable Video Diffusion XT: una imagen → hasta 25 cuadros de video.

    SVD no es texto a video: el texto no entra al pipeline y la imagen inicial
    es obligatoria (`reference_image` del job). El cuadro se redimensiona con
    `height`/`width` (sin pedido: 576p apaisado, el default del modelo).
    """
    etiqueta = getattr(spec, "key", "") or spec.repo
    image = _reference_image_or_none(req)
    if image is None:
        raise RuntimeError(
            f"'{etiqueta}' es imagen a video y necesita una imagen de entrada; "
            "el job no la trae."
        )
    tope = int(getattr(spec, "max_frames", 0) or 25)
    tope = max(8, min(tope, 25))
    frames = max(8, min(int(req.num_frames or tope), tope))
    if int(getattr(req, "width", 0) or 0) > 0 and int(
        getattr(req, "height", 0) or 0
    ) > 0:
        width, height = _video_dims(req, spec)
    else:
        height, width = 576, 1024
    fps = min(25, max(1, int(req.fps or 7)))
    logger.info(
        "[Factory] SVD %s: %sx%s, %s frames, %s fps (%s pasos)",
        etiqueta, width, height, frames, fps, steps,
    )
    report(0.0, "GENERATING")

    marca = {"t": time.time()}

    def on_step_end(_p, step_index, _t, cb_kwargs):
        if cancel.is_set():
            raise _CancelledError()
        ahora = time.time()
        logger.info("[Factory] paso %s/%s en %.1f s", step_index + 1, steps,
                    ahora - marca["t"])
        marca["t"] = ahora
        report((step_index + 1) / max(1, steps) * 88.0, "GENERATING")
        return {}

    kwargs = dict(
        image=image,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=steps,
        fps=fps,
        decode_chunk_size=8,
        output_type="np",
    )
    if _accepts_step_callback(pipe):
        kwargs["callback_on_step_end"] = on_step_end
    if req.seed:
        generador = device_mod.generator(req.seed)
        if generador is not None:
            kwargs["generator"] = generador
    result = pipe(**kwargs)
    video = getattr(result, "frames", None)
    if video is None or len(video) == 0:
        raise RuntimeError(f"{etiqueta} no devolvió frames")
    report(90.0, "POSTPROCESSING")
    out_name = f"{req.job_id}.mp4"
    _mux_video(video[0], os.path.join(out_dir, out_name), fps, report)
    return out_name


def _reference_image_or_none(req):
    """Imagen de referencia del job como PIL, o None si el job no la trae.

    Igual que en el upscaler, los bytes pueden llegar en base64 (el job viaja
    como JSON al proceso hijo).
    """
    from io import BytesIO

    from PIL import Image

    raw = getattr(req, "reference_image", b"") or b""
    if isinstance(raw, str):
        raw = base64.b64decode(raw) if raw else b""
    if not raw:
        return None
    try:
        return Image.open(BytesIO(bytes(raw))).convert("RGB")
    except Exception as exc:  # noqa: BLE001 — imagen corrupta o formato raro
        raise RuntimeError(
            f"la imagen de referencia no se pudo abrir: {exc}"
        ) from exc


def _hq_family(spec: ModelSpec) -> str:
    """Familia de video HQ: por pipeline declarado o, si no, por repo."""
    pipeline = (getattr(spec, "pipeline", "") or "").lower()
    if pipeline == "pika_h3_flex":
        return "pika"
    if pipeline == "pika_h3_lora":
        return "minimax_lora"
    if pipeline == "minimax_h3_ref2va":
        return "minimax_ref"
    return _video_family(getattr(spec, "repo", "") or "")


def _run_high_quality_video(pipe, req, spec: ModelSpec, out_dir: str,
                            report: Callable, cancel, steps: int,
                            family: str):
    """Video con audio de alta gama: LTX-2.5, MiniMax-H3, Pika H3 Flex y
    Singularity V3 (MiniMax-H3 ref2va).

    LTX-2 devuelve `(video, audio)` con `return_dict=False`. Los
    ModularPipeline (MiniMax-H3, Pika H3 Flex y Singularity) devuelven un
    dict con `videos`, `audio` y `sampling_rate`. MiniMax-H3/Pika no aceptan
    pasos por llamada: el workflow trae su propio reloj.
    """
    import numpy as np

    frames = _video_frames(req.num_frames, getattr(spec, "max_frames", 0) or 0)
    fps = max(1, int(req.fps or 24))
    width, height = _video_dims(req, spec)
    report(0.0, "GENERATING")

    generator = device_mod.generator(req.seed) if req.seed else None
    etiqueta = getattr(spec, "key", "") or spec.repo
    logger.info(
        "[Factory] %s %sx%s con %s frames (%s)",
        etiqueta, width, height, frames, family,
    )

    if family in ("minimax", "minimax_lora", "minimax_ref", "pika"):
        if family in ("minimax", "minimax_lora"):
            # t2va no acepta lienzo ni pasos por llamada: el workflow trae su
            # propio reloj (24 fps) y su resolución de referencia.
            kwargs = dict(
                prompt=req.prompt or "",
                num_frames=frames,
                output=["videos", "audio", "sampling_rate"],
            )
        elif family == "minimax_ref":
            # ref2va: referencias ordenadas; el pedido sólo trae una imagen.
            image = _reference_image_or_none(req)
            if image is None:
                raise RuntimeError(
                    f"'{etiqueta}' es de referencias (ref2va) y necesita al "
                    "menos una imagen de referencia; el job no la trae."
                )
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3ImageReference,
            )
            kwargs = dict(
                prompt=req.prompt or "",
                references=[MiniMaxH3ImageReference(image=image)],
                num_frames=frames,
                output=["videos", "audio", "sampling_rate"],
            )
        else:
            # Pika H3 Flex (fl2va / t2va): tamaño del job y, si hay imagen,
            # como primer cuadro. Seis pasos fijos, sin num_inference_steps.
            kwargs = dict(
                prompt=req.prompt or "",
                width=width,
                height=height,
                num_frames=frames,
                output=["videos", "audio", "sampling_rate"],
            )
            image = _reference_image_or_none(req)
            if image is not None:
                kwargs["image"] = image
        if generator is not None:
            kwargs["generator"] = generator
        result = pipe(**kwargs) or {}
        video = result.get("videos")
        if video is None or len(video) == 0:
            raise RuntimeError(f"{etiqueta} no devolvió frames")
        frames_out = video[0]
        audio = result.get("audio")
        sample_rate = result.get("sampling_rate")
    else:
        kwargs = dict(
            prompt=req.prompt or "",
            width=width,
            height=height,
            num_frames=frames,
            frame_rate=float(fps),
            num_inference_steps=steps,
            output_type="np",
            return_dict=False,
        )
        if spec.guidance_scale:
            kwargs["guidance_scale"] = spec.guidance_scale
        if (req.negative_prompt or "").strip():
            kwargs["negative_prompt"] = req.negative_prompt
        if generator is not None:
            kwargs["generator"] = generator
        result = pipe(**kwargs)
        # (video, audio): el audio puede venir en None si el pipeline no lo trae.
        video, audio = (result + (None,))[:2] if isinstance(result, tuple) else (
            getattr(result, "frames", None), getattr(result, "audio", None))
        if video is None:
            raise RuntimeError(f"{etiqueta} no devolvió frames")
        frames_out = video[0] if isinstance(video, (list, tuple)) else np.asarray(video)
        sample_rate = getattr(pipe, "vocoder", None)
        sample_rate = getattr(getattr(sample_rate, "config", None),
                              "output_sampling_rate", None)

    out_name = f"{req.job_id}.mp4"
    report(90.0, "POSTPROCESSING")
    _mux_video(
        frames_out, os.path.join(out_dir, out_name), fps, report,
        audio=audio, sample_rate=sample_rate,
    )
    return out_name


def _upscale_source_image(req):
    """Lee la imagen de entrada del job (`reference_image`).

    El pedido viaja como JSON al proceso hijo, así que los bytes llegan en
    base64. Se aceptan bytes y texto para no depender del transporte.
    """
    from io import BytesIO

    from PIL import Image

    raw = getattr(req, "reference_image", b"") or b""
    if isinstance(raw, str):
        raw = base64.b64decode(raw) if raw else b""
    if not raw:
        raise RuntimeError(
            "el upscaler necesita una imagen de entrada y el job no la trae"
        )
    try:
        image = Image.open(BytesIO(bytes(raw)))
    except Exception as exc:  # noqa: BLE001 — imagen corrupta o formato raro
        raise RuntimeError(f"la imagen de entrada no se pudo abrir: {exc}") from exc
    return image.convert("RGB")


def _run_upscale(pipe, req, spec: ModelSpec, out_dir: str, report: Callable,
                 cancel, steps: int):
    """Agranda la imagen del job 4x y la guarda como PNG."""
    image = _upscale_source_image(req)
    logger.info(
        "[Factory] upscale %sx%s con %s (%s pasos)",
        image.width, image.height, getattr(spec, "key", "") or spec.repo, steps,
    )
    report(20.0, "GENERATING")

    def on_step_end(_p, step_index, _t, cb_kwargs):
        if cancel.is_set():
            raise _CancelledError()
        report(20 + (min(step_index + 1, steps) / steps) * 68.0, "GENERATING")
        return {}

    kwargs = dict(
        image=image,
        prompt=req.prompt or "",
        num_inference_steps=steps,
    )
    if spec.guidance_scale:
        kwargs["guidance_scale"] = spec.guidance_scale
    if _accepts_step_callback(pipe):
        kwargs["callback_on_step_end"] = on_step_end

    result = pipe(**kwargs)
    out = result.images[0]
    out_name = f"{req.job_id}.png"
    report(92.0, "POSTPROCESSING")
    out.save(os.path.join(out_dir, out_name), format="PNG")
    logger.info(
        "[Factory] upscale listo: %sx%s → %sx%s",
        image.width, image.height, out.width, out.height,
    )
    return out_name


def _run_video(pipe, req, spec: ModelSpec, out_dir: str, report: Callable,
               cancel, steps: int):
    """Genera video real: frames decodificados del VAE + MP4 con imageio."""
    import imageio
    import numpy as np

    family = _hq_family(spec)
    if family in ("ltx2", "minimax", "minimax_lora", "minimax_ref", "pika"):
        return _run_high_quality_video(
            pipe, req, spec, out_dir, report, cancel, steps, family
        )
    if (getattr(spec, "pipeline", "") or "").lower() == "svd":
        return _run_svd_video(pipe, req, spec, out_dir, report, cancel, steps)

    frames = _video_frames(req.num_frames, getattr(spec, "max_frames", 0) or 0)
    fps = max(1, int(req.fps or 16))
    pedidas = int(getattr(req, "num_frames", 0) or 0)
    if pedidas and frames < pedidas:
        # El clip sale más corto que lo pedido: se dice en el log con la
        # duración real en segundos (el tope es del modelo, no del job).
        logger.info(
            "[Factory] frames recortados por %s: pedido %s, tope %s (%.1f s a %s fps)",
            getattr(spec, "key", "") or spec.repo, pedidas, frames,
            frames / float(fps), fps,
        )

    marca = {"t": time.time()}

    def on_step_end(_p, step_index, _t, cb_kwargs):
        if cancel.is_set():
            raise _CancelledError()
        ahora = time.time()
        logger.info("[Factory] paso %s/%s en %.1f s", step_index + 1, steps,
                    ahora - marca["t"])
        marca["t"] = ahora
        report(min(step_index + 1, steps) / steps * 88.0, "GENERATING")
        return {}


    width, height = _video_dims(req, spec)
    logger.info(
        "[Factory] video %sx%s con %s frames (pedido %sx%s, max_side %s)",
        width, height, frames, getattr(req, "width", 0) or "?",
        getattr(req, "height", 0) or "?", getattr(spec, "max_side", 0) or "?",
    )

    kwargs = dict(
        prompt=req.prompt or "",
        width=width,
        height=height,
        num_frames=frames,
        num_inference_steps=steps,
    )
    if _accepts_step_callback(pipe):
        kwargs["callback_on_step_end"] = on_step_end
    if spec.guidance_scale:
        kwargs["guidance_scale"] = spec.guidance_scale
    negative = (req.negative_prompt or "").strip()
    if not negative and "wan" in str(getattr(spec, "repo", "")).lower():
        negative = _WAN_NEGATIVE_PROMPT
        logger.info("[Factory] negative prompt por defecto de Wan")
    if negative:
        kwargs["negative_prompt"] = negative
    if (getattr(spec, "pipeline", "") or "").lower() == "wan_vace":
        # VACE: si el job trae imagen, se usa como referencia de sujeto.
        image = _reference_image_or_none(req)
        if image is not None:
            kwargs["reference_images"] = image
            logger.info("[Factory] Wan VACE con imagen de referencia")
    if family == "wan" and "ti2v" in (getattr(spec, "key", "") or "").lower():
        # Wan 2.2 TI2V: si el job trae imagen, es el primer cuadro (i2v).
        image = _reference_image_or_none(req)
        if image is not None:
            kwargs["image"] = image
            logger.info("[Factory] Wan TI2V con imagen inicial")
    if req.seed:
        # Misma seed, mismo clip: sin esto cada job arranca de otros latentes.
        generador = device_mod.generator(req.seed)
        if generador is not None:
            kwargs["generator"] = generador

    t_pipe = time.time()
    result = pipe(**kwargs)
    logger.info("[Factory] pipeline completo en %.1f s", time.time() - t_pipe)
    video_frames = result.frames[0]  # lista/array de frames RGB

    out_name = f"{req.job_id}.mp4"
    report(90.0, "POSTPROCESSING")
    # Igual que la imagen: el archivo va al out_dir del motor (el que sirve el
    # artifact server) y el evento devuelve el nombre relativo.
    with imageio.get_writer(
        os.path.join(out_dir, out_name),
        fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
    ) as writer:
        for i, frame in enumerate(video_frames):
            arr = frame if isinstance(frame, np.ndarray) else np.asarray(frame)
            writer.append_data(arr)
            if i % 24 == 0:
                report(90 + (i / len(video_frames)) * 8.0, "POSTPROCESSING")
    return out_name


# ----------------------------------------------------------------------
# Supervisión: un proceso hijo por modelo (aislamiento de memoria)
# ----------------------------------------------------------------------
#
# Un pipeline grande vive en `engines/worker_host.py`, nunca acá. Motivo: si
# un modelo agota la RAM, el SO mata el proceso de golpe (no hay excepción que
# atrapar) y antes eso se llevaba al worker entero. En un hijo, ese final es un
# job FAILED y el servicio sigue vivo. Al morir el hijo, el SO recupera toda su
# memoria de inmediato: `gc.collect()` dentro del worker dejaba páginas que el
# proceso no devolvía y la siguiente carga de Wan se quedaba sin RAM.

_WORKER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Lista (no string) para que los tests puedan sustituir el intérprete por un
# hijo falso y ejercitar la supervisión sin cargar pesos reales.
_HOST_CMD = [sys.executable, "-u", "-m", "engines.worker_host"]

# repo → hijo vivo. Un solo modelo cargado a la vez: con dos de ~27 GB la
# máquina se queda sin RAM aunque "quepan" por separado.
_HOSTS: dict[str, "_Host"] = {}
_HOST_LOCK = threading.Lock()

_CRASH_ERR = (
    "el proceso de generación se cerró de golpe con '{label}' (lo más "
    "probable: se quedó sin RAM). El worker sigue funcionando: probá un "
    "modelo más liviano o liberá memoria y reintentá."
)


class _Host:
    """Proceso hijo que carga un modelo y ejecuta jobs de a uno.

    El hijo cachea su pipeline entre jobs (misma ventaja de antes), pero su
    memoria es suya: si se cae, se descarta el proceso y el worker sobrevive.
    """

    def __init__(self, key: str, payload: dict) -> None:
        self.key = key
        self.label = str(payload.get("label") or payload.get("key") or key)
        self.proc = subprocess.Popen(
            list(_HOST_CMD) + [json.dumps(payload), "auto"],
            cwd=_WORKER_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # stderr heredado: los warnings de diffusers y el tqdm siguen
            # cayendo en worker.log, y no ensucian el canal JSON.
            stderr=None,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1",
                 "PYTHONIOENCODING": "utf-8"},
        )
        self._queue = None
        self._loop = None
        self._job_open = True   # reservado desde que existe
        self._terminal = False
        self._lock = None
        # EOF del canal JSON: el hijo ya no sirve aunque `proc.poll()` tarde
        # unas milésimas en reportar su salida (test de crash era flaky).
        self._eof = False
        threading.Thread(
            target=self._read_stdout, name=f"host-{key}", daemon=True
        ).start()

    # -- estado -------------------------------------------------------
    @property
    def alive(self) -> bool:
        return self.proc.poll() is None and not self._eof

    @property
    def idle(self) -> bool:
        return not self._job_open

    @property
    def finished(self) -> bool:
        return self._terminal

    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    # -- E/S ----------------------------------------------------------
    def _deliver(self, evt) -> None:
        loop, queue = self._loop, self._queue
        if loop is None or queue is None:
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, evt)
        except RuntimeError:  # loop cerrado (apagando el worker)
            pass

    def _read_stdout(self) -> None:
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    logger.debug("[Host %s] salida no-JSON: %s", self.key, line[:200])
                    continue
                kind = msg.get("type")
                if kind == "log":
                    logger.info("[Host %s] %s", self.key, msg.get("msg", ""))
                    continue
                if kind != "event":
                    continue
                evt = (
                    float(msg.get("pct") or 0.0),
                    str(msg.get("status") or ""),
                    str(msg.get("out") or ""),
                    str(msg.get("err") or ""),
                )
                if evt[1] in ("COMPLETED", "FAILED", "CANCELLED"):
                    self._terminal = True
                self._deliver(evt)
        finally:
            self._eof = True
            # EOF: el hijo murió (OOM del sistema, crash nativo, kill).
            if self._job_open and not self._terminal:
                self._terminal = True
                self._deliver(
                    (0.0, "FAILED", "", _CRASH_ERR.format(label=self.label))
                )
            logger.info("[Host %s] proceso terminó (código %s)",
                        self.key, self.proc.poll())

    def send(self, msg: dict) -> None:
        if not self.alive or self.proc.stdin is None:
            raise OSError("el proceso de generación ya no está vivo")
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def cancel(self) -> None:
        try:
            self.send({"cmd": "cancel"})
        except OSError:
            pass

    def kill(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass

    # -- ciclo de vida de un job --------------------------------------
    def attach(self, loop, queue) -> None:
        self._loop, self._queue = loop, queue
        self._terminal = False
        self._job_open = True

    def finish(self) -> None:
        self._job_open = False
        self._loop, self._queue = None, None


def _host_for(spec: ModelSpec) -> "_Host":
    """Hijo del modelo `spec`, matando a los ociosos de otros modelos."""
    key = spec.repo or spec.key
    if spec.quantize_4bit:
        # Mismo repo que la entrada normal: hijo (y pipeline) distinto.
        key = f"{key}#4bit"
    with _HOST_LOCK:
        host = _HOSTS.get(key)
        if host is not None and host.alive and not host.idle:
            return host
        if host is not None and host.alive:
            return host
        _HOSTS.pop(key, None)
        for other_key, other in list(_HOSTS.items()):
            if other.idle:
                other.kill()
                _HOSTS.pop(other_key, None)
        host = _Host(key, asdict(spec))
        _HOSTS[key] = host
        return host


def active_hosts() -> list[str]:
    """Repos cargados ahora mismo (telemetría y tests)."""
    with _HOST_LOCK:
        return [key for key, host in _HOSTS.items() if host.alive]


# Pipelines con pesos publicados en el catálogo pero sin motor en la
def _reject_image_to_video(spec: ModelSpec) -> None:
    """Un modelo image-to-video necesita un loader que pase la imagen inicial.

    El pedido ya lleva `reference_image`, pero la factoría no sabe dársela a
    `CogVideoXImageToVideoPipeline`: el job fallaría dentro de diffusers con un
    TypeError confuso. Se dice acá, antes de cargar pesos, con el modelo y el
    motivo. Sólo el modo `upscale` consume la imagen hoy.
    """
    if (spec.pipeline or "").lower() == "i2v":
        raise RuntimeError(
            f"'{spec.key}' es image-to-video y su loader todavía no está: la "
            "factoría no le pasa la imagen de entrada al pipeline. Por ahora "
            "usá un modelo de texto a video."
        )


def _validate_mode(spec: ModelSpec) -> None:
    """Un `mode` fuera de LOADERS es una spec mal declarada (engine diffusers
    con un modo que no es de difusión): se dice acá, con modelo y modo."""
    if spec.mode not in LOADERS:
        raise ValueError(
            f"modo sin loader diffusers: {spec.mode!r} (modelo {spec.key!r}); "
            f"modes soportados: {sorted(LOADERS)}"
        )


def _request_payload(req) -> dict:
    """Campos que necesitan los runners, serializables en JSON."""
    return {
        "job_id": str(getattr(req, "job_id", "") or ""),
        "prompt": str(getattr(req, "prompt", "") or ""),
        "negative_prompt": str(getattr(req, "negative_prompt", "") or ""),
        "width": int(getattr(req, "width", 0) or 0),
        "height": int(getattr(req, "height", 0) or 0),
        "num_frames": int(getattr(req, "num_frames", 0) or 0),
        "fps": int(getattr(req, "fps", 0) or 0),
        "seed": int(getattr(req, "seed", 0) or 0),
        # La imagen de entrada viaja en base64: el hijo la recibe por JSON.
        "reference_image": base64.b64encode(
            bytes(getattr(req, "reference_image", b"") or b"")
        ).decode("ascii"),
    }


# ----------------------------------------------------------------------
# Generador async: puente cola del hijo → evento gRPC
# Umbral (GB) a partir del cual un modelo pesa demasiado para convivir con
# otro: dos pipelines de ~27 GB (Wan, FLUX, SDXL) no entran juntos en una
# máquina de 32 GB y el SO terminaría matando a los dos hijos. Los livianos
# (SD-Tiny ~2 GB, SD-1.5 ~4 GB) sí pueden correr en paralelo.
_HEAVY_GB = 6

# Compuerta de un solo carril para los modelos pesados. Se ata al loop en uso
# (el worker tiene uno; los tests abren uno por caso).
_GATE: tuple[object, asyncio.Semaphore] | None = None


def _heavy(spec: ModelSpec) -> bool:
    """true si el modelo, cargado, ocupa RAM como para no convivir con otro."""
    return int(spec.vram_gb or 0) >= _HEAVY_GB


def _heavy_gate() -> asyncio.Semaphore:
    global _GATE
    loop = asyncio.get_running_loop()
    if _GATE is None or _GATE[0] is not loop:
        _GATE = (loop, asyncio.Semaphore(1))
    return _GATE[1]


# ----------------------------------------------------------------------
# Generador async: puente cola del hijo → evento gRPC
# ----------------------------------------------------------------------

async def _stream_from_host(req, spec: ModelSpec, ctx: EngineContext):
    """Pide el job al hijo del modelo y traduce su salida a eventos gRPC."""
    loop = asyncio.get_running_loop()
    steps = max(1, min(int(req.steps or spec.steps), 60))
    t0 = time.time()

    try:
        host = _host_for(spec)
    except OSError as exc:
        logger.exception("[Factory] no pude arrancar el hijo de %s", spec.repo)
        yield (0.0, "FAILED", "", f"no pude arrancar el proceso de generación: {exc}")
        return

    queue: asyncio.Queue = asyncio.Queue()
    async with host.lock:
        host.attach(loop, queue)
        cancel_sent = False
        try:
            try:
                host.send({
                    "cmd": "job",
                    "steps": steps,
                    "out_dir": ctx.out_dir,
                    "request": _request_payload(req),
                })
            except OSError:
                yield (0.0, "FAILED", "", _CRASH_ERR.format(label=spec.label))
                return

            while True:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    # CancelGeneration del gateway: se traduce al hijo, que
                    # corta en el próximo callback de paso.
                    if ctx.cancel.is_set() and not cancel_sent:
                        host.cancel()
                        cancel_sent = True
                    continue
                yield evt
                if evt[1] in ("COMPLETED", "FAILED", "CANCELLED"):
                    logger.info(
                        "[Factory] %s %s en %.1fs", req.job_id,
                        "completado" if evt[1] == "COMPLETED" else evt[1].lower(),
                        time.time() - t0,
                    )
                    return
        finally:
            host.finish()
            # Cliente desconectado o consumo cortado: el hijo no puede seguir
            # generando solo (y ocupando RAM) sin que nadie escuche.
            if not host.finished and host.alive:
                host.cancel()


async def generate(req, spec: ModelSpec, ctx: EngineContext):
    _validate_mode(spec)  # falla antes de arrancar un proceso

    gate = _heavy_gate() if _heavy(spec) else None
    if gate is not None:
        if gate.locked():
            # Encolado detrás de otro modelo pesado: se emite LOADING_MODEL
            # para que el front no muestre un job mudo. Sólo espera ESTE job:
            # el loop sigue sirviendo ListModels, telemetría y cancelaciones.
            yield (0.0, "LOADING_MODEL")
        while True:
            if ctx.cancel.is_set():
                yield (0.0, "CANCELLED")
                return
            try:
                await asyncio.wait_for(gate.acquire(), timeout=0.2)
                break
            except asyncio.TimeoutError:
                continue
        if ctx.cancel.is_set():
            gate.release()
            yield (0.0, "CANCELLED")
            return

    try:
        async for evt in _stream_from_host(req, spec, ctx):
            yield evt
    finally:
        # También al cerrar el generador (cliente desconectado): el carril se
        # libera siempre, sin dejar pesados esperando para siempre.
        if gate is not None:
            gate.release()
