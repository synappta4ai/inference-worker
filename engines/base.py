"""Contrato común de motores y catálogo de modelos.

Un Engine convierte una MediaGenerationRequest en una secuencia de eventos
(LOADING_MODEL → GENERATING* → POSTPROCESSING → COMPLETED/FAILED) y escribe
el artefacto en `out_dir`. La cancelación es cooperativa vía asyncio.Event.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from inference_pb2 import MediaGenerationRequest  # type: ignore[import-not-found]

logger = logging.getLogger("ModelCatalog")


@dataclass
class EngineContext:
    """Entorno de ejecución pasado a cada motor."""

    out_dir: str
    cancel: asyncio.Event


@dataclass
class ModelSpec:
    """Definición declarativa de un modelo generativo.

    engine: "diffusers" (factoría genérica) | "v1_bridge" (código V1)
          | "mock" (sin pesos).
    pipeline: familia del pipeline diffusers (clave de LOADERS en la
          factoría) o punto de entrada del bridge V1.
    repo: repo de Hugging Face con los pesos.
    """

    key: str
    label: str
    engine: str
    repo: str | None
    mode: str = "image"
    pipeline: str = "sd15"
    dtype: str = "float16"
    steps: int = 20
    guidance_scale: float = 7.5
    max_side: int = 512
    # Tope de frames por clip (0 = sin tope). El costo de Wan crece con los
    # frames: un modelo que corre con offload en 8 GB de VRAM necesita un
    # clip más corto para no tardar horas.
    max_frames: int = 0
    # Requisitos de despliegue (catálogo dinámico / planificación)
    vram_gb: int = 8
    family: str = ""
    # Tareas que el modelo sabe hacer, en el vocabulario del catálogo
    # (`text-to-image`, `image-to-video`, ...). Un modelo puede tener varias
    # (Wan 2.2 TI2V: texto → video e imagen → video).
    tasks: tuple[str, ...] = ()
    notes: str = ""
    # Patrones glob de ficheros del repo que el motor no necesita. La descarga
    # los ignora: un repo puede traer checkpoints originales o variantes que
    # el pipeline no pide (MiniMax-H3 pesa 464 GB y t2va usa ~125 GB).
    ignore_patterns: tuple[str, ...] = ()
    # Modelos cuantizados (GGUF): el transformer vive en `repo` y `base_repo`
    # aporta los demás componentes diffusers (text encoder, VAE, tokenizer…).
    # `allow_patterns` limita `repo` (p. ej. un solo quant) y
    # `base_ignore_patterns` descarta del base lo que el GGUF reemplaza.
    base_repo: str = ""
    base_ignore_patterns: tuple[str, ...] = ()
    allow_patterns: tuple[str, ...] = ()
    # Componentes que se cargan en 4-bit (nf4) con bitsandbytes. Sirve para
    # modelos grandes en máquinas con poca RAM/VRAM (Wan 14B: ~75 GB → ~18 GB
    # en RAM, pero el disco no baja). Requiere GPU CUDA.
    quantize_4bit: tuple[str, ...] = ()


class Engine(Protocol):
    """Protocolo que implementan todos los motores."""

    async def generate(
        self, req: MediaGenerationRequest, ctx: EngineContext
    ) -> Iterator[tuple[float, str, str, str]]:
        """Produce eventos (pct, status, output_path, error) y escribe el output."""
        ...  # pragma: no cover


# ----------------------------------------------------------------------
# Catálogo embebido de modelos (claves = request.model_name del gateway)
#
# Fallback de `load_catalog()`: se usa sólo si model_catalog.yaml falta, no
# se puede parsear o no tiene entradas válidas. Mantener ambos lados en
# sync: tests/test_catalog_yaml.py compara campo por campo.
# ----------------------------------------------------------------------

BUILTIN_CATALOG: dict[str, ModelSpec] = {
    # ==================================================================
    # IMAGEN — factoría genérica diffusers (pesos públicos de HF)
    # ==================================================================
    "SD-1.5": ModelSpec(
        key="SD-1.5",
        tasks=("text-to-image",),
        label="Stable Diffusion 1.5 (imagen real, ligera)",
        engine="diffusers", repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
        mode="image", pipeline="sd15",
        steps=20, guidance_scale=7.5, max_side=512, vram_gb=4, family="sd",
        notes="3060, 4060, 5050 e Intel Arc: 512 px en fp16; en iGPU Ryzen corre en CPU fp32",
    ),
    "SD-Turbo": ModelSpec(
        key="SD-Turbo",
        tasks=("text-to-image",),
        label="SD Turbo (imagen en 1-4 pasos)",
        engine="diffusers", repo="stabilityai/sd-turbo",
        mode="image", pipeline="sd15", dtype="float16",
        steps=4, guidance_scale=0.0, max_side=512, vram_gb=4, family="sd",
        notes="CPU/iGPU (Ryzen, Intel UHD): 512 px en 4 pasos, fp32 automático",
    ),
    "SDXL-Turbo": ModelSpec(
        key="SDXL-Turbo",
        tasks=("text-to-image",),
        label="SDXL Turbo (imagen real, 1-2 pasos)",
        engine="diffusers", repo="stabilityai/sdxl-turbo",
        mode="image", pipeline="sdxl", dtype="float16",
        steps=2, guidance_scale=0.0, max_side=512, vram_gb=8, family="sdxl",
        notes="8 GB en adelante: 512 px en 2 pasos",
    ),
    "SDXL-1.0": ModelSpec(
        key="SDXL-1.0",
        tasks=("text-to-image",),
        label="Stable Diffusion XL 1.0 (imagen real, alta calidad)",
        engine="diffusers", repo="stabilityai/stable-diffusion-xl-base-1.0",
        mode="image", pipeline="sdxl",
        steps=30, guidance_scale=7.5, max_side=1024, vram_gb=8, family="sd",
        notes="Necesita VRAM alta, pero excelente calidad",
    ),
    "FLUX.1-schnell": ModelSpec(
        key="FLUX.1-schnell",
        tasks=("text-to-image",),
        label="FLUX.1 schnell (imagen rápida, 4 pasos)",
        engine="diffusers", repo="black-forest-labs/FLUX.1-schnell",
        mode="image", pipeline="flux", dtype="bfloat16",
        steps=4, guidance_scale=0.0, max_side=1024, vram_gb=16, family="flux",
        notes="12 GB; en 8 GB solo con NF4/offload",
    ),
    "FLUX.1-dev": ModelSpec(
        key="FLUX.1-dev",
        tasks=("text-to-image",),
        label="FLUX.1 dev (imagen HQ)",
        engine="diffusers", repo="black-forest-labs/FLUX.1-dev",
        mode="image", pipeline="flux", dtype="bfloat16",
        steps=28, guidance_scale=3.5, max_side=1024, vram_gb=24, family="flux",
    ),

    # ==================================================================
    # VIDEO — factoría genérica diffusers (pesos públicos de HF)
    # ==================================================================
    "LTX-Video": ModelSpec(
        key="LTX-Video",
        tasks=("text-to-video",),
        label="LTX-Video 0.9 (video rápido 2B)",
        engine="diffusers", repo="Lightricks/LTX-Video",
        mode="video", pipeline="ltx", dtype="bfloat16",
        steps=30, guidance_scale=3.0, max_side=704, vram_gb=12, family="ltx",
    ),
    "Wan2.1-T2V-1.3B": ModelSpec(
        key="Wan2.1-T2V-1.3B",
        tasks=("text-to-video",),
        label="Wan 2.1 T2V 1.3B (video ligero)",
        engine="diffusers", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        mode="video", pipeline="wan", dtype="float16",
        # 10 era el spec fp16 del modelo entero; con el text encoder cuantizado
        # a 4-bit (pico real en VRAM) alcanza de sobra en la T4 de Colab.
        steps=30, guidance_scale=5.0, max_side=480, vram_gb=6, family="wan",
        notes="8 GB: TE 4-bit + VAE fp32 (pico medido 7,69 GB)",
    ),
    "Wan2.1-T2V-14B": ModelSpec(
        key="Wan2.1-T2V-14B",
        tasks=("text-to-video",),
        label="Wan 2.1 Video (14B High Quality)",
        engine="diffusers", repo="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        mode="video", pipeline="wan", dtype="bfloat16",
        steps=40, guidance_scale=5.0, max_side=720, vram_gb=40, family="wan",
        notes="multi-GPU u offload agresivo",
    ),
    "Wan2.1-T2V-14B-4bit": ModelSpec(
        key="Wan2.1-T2V-14B-4bit",
        tasks=("text-to-video",),
        label="Wan 2.1 Video 14B (4-bit, bajo RAM)",
        engine="diffusers", repo="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        mode="video", pipeline="wan", dtype="bfloat16",
        steps=20, guidance_scale=5.0, max_side=320, vram_gb=8, family="wan",
        notes=("Mismos pesos que Wan2.1-T2V-14B (74,9 GB de disco) pero los dos "
               "transformers y el text encoder en 4-bit nf4 con doble "
               "cuantización: ~15 GB de RAM y ~22 GB de pico al cargar (en vez "
               "de ~58). Medido en una RTX 5070 Laptop de 8 GB: carga ~2,5 min "
               "y a 320 px ~3 min por paso (4 pasos ~11 min). A 480 px pagina "
               "mucho más. Sólo GPU CUDA").strip(),
        quantize_4bit=("transformer", "transformer_2", "text_encoder"),
    ),
    "HunyuanVideo": ModelSpec(
        key="HunyuanVideo",
        tasks=("text-to-video",),
        label="HunyuanVideo (video HQ)",
        engine="diffusers", repo="tencent/HunyuanVideo",
        mode="video", pipeline="hunyuan", dtype="bfloat16",
        steps=30, guidance_scale=6.0, max_side=720, vram_gb=45, family="hunyuan",
    ),
    "CogVideoX-5B": ModelSpec(
        key="CogVideoX-5B",
        tasks=("text-to-video",),
        label="CogVideoX 5B (video)",
        engine="diffusers", repo="zai-org/CogVideoX-5b",
        mode="video", pipeline="cogvideo", dtype="bfloat16",
        steps=6, guidance_scale=6.0, max_side=720, vram_gb=16, family="cogvideo",
        notes="Repo canónico (antes THUDM/CogVideoX-5b, mismo commit): ~20 GB",
    ),
    "CogVideoX-5B-I2V": ModelSpec(
        key="CogVideoX-5B-I2V",
        tasks=("image-to-video",),
        label="CogVideoX 5B I2V (imagen a video)",
        engine="diffusers", repo="zai-org/CogVideoX-5b-I2V",
        mode="video", pipeline="i2v", dtype="bfloat16",
        steps=20, guidance_scale=6.0, max_side=720, max_frames=49, vram_gb=18,
        family="cogvideo",
        notes=("Imagen de entrada + texto → video de 6 s a 720x480 (repo de "
               "21,6 GB). Usa CogVideoXImageToVideoPipeline. El pedido gRPC "
               "del worker todavía no lleva la imagen inicial: se lista y se "
               "descarga, pero la generación responde con error explícito "
               "hasta que el protocolo la transporte. Licencia CogVideoX: uso "
               "comercial con condiciones.").strip(),
    ),
    "Wan2.2-TI2V-5B": ModelSpec(
        key="Wan2.2-TI2V-5B",
        tasks=("text-to-video", "image-to-video",),
        label="Wan 2.2 TI2V-5B (Video, 5B params)",
        engine="diffusers", repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        mode="video", pipeline="t2v", dtype="bfloat16",
        steps=16, guidance_scale=6.0, max_side=720, vram_gb=6, family="wan2",
        notes=("Wan 2.2 TI2V 5B en diffusers (WanPipeline con transformer_2): "
               "~32 GB de disco; en 8 GB de VRAM con offload secuencial y "
               "text encoder 4-bit").strip(),
    ),
    "Wan2.2-TI2V-5B-GGUF": ModelSpec(
        key="Wan2.2-TI2V-5B-GGUF",
        tasks=("text-to-video", "image-to-video",),
        label="Wan 2.2 TI2V-5B GGUF Q4_K_M (video, bajo VRAM)",
        engine="diffusers", repo="unsloth/Wan2.2-TI2V-5B-GGUF",
        mode="video", pipeline="t2v", dtype="bfloat16",
        # 10 pasos y 49 frames (3 s a 16 fps): con 16 pasos y 81 frames el
        # clip de 5 s tardaba ~3,7 h en la RTX 5070 de 8 GB.
        steps=10, guidance_scale=6.0, max_side=720, max_frames=49, vram_gb=6,
        family="wan2",
        notes=("Transformer GGUF Q4_K_M (3,2 GB) + componentes de "
               "Wan-AI/Wan2.2-TI2V-5B-Diffusers (~13 GB): pensado para 8 GB "
               "de VRAM con offload secuencial y text encoder 4-bit. "
               "El original es QuantStack/Wan2.2-TI2V-5B-GGUF; unsloth es un "
               "espejo con el mismo archivo (mismo SHA256), por eso hay una "
               "sola entrada").strip(),
        allow_patterns=("Wan2.2-TI2V-5B-Q4_K_M.gguf",),
        base_repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        # El transformer lo pone el GGUF; su config.json (dim 3072) sí hace
        # falta para instanciar el modelo con la forma correcta.
        base_ignore_patterns=("transformer/diffusion_pytorch_model*.safetensors",),
    ),
    "HunyuanVideo-1.5": ModelSpec(
        key="HunyuanVideo-1.5",
        tasks=("text-to-video",),
        label="Hunyuan Video 1.5 (Video, 8.3B params)",
        engine="diffusers", repo="Tencent-Hunyuan/HunyuanVideo-1.5",
        mode="video", pipeline="t2v", dtype="bfloat16",
        steps=50, guidance_scale=6.0, max_side=720, vram_gb=14, family="hunyuan",
        notes="Alta calidad, requiere offloading para VRAM baja",
    ),

    # ==================================================================
    # FAMILIAS V1 CON CÓDIGO PROPIETARIO → bridge (activar montando app/models)
    # ==================================================================
    # LTX-2.5 y MiniMax-H3 ya NO van acá: son diffusers nativo (LTX2Pipeline y
    # ModularPipeline) desde diffusers 0.40.
    "LTX-Video-2.5": ModelSpec(
        key="LTX-Video-2.5",
        tasks=("text-to-video",),
        label="LTX-2.5 22B (video + audio en un solo paso)",
        engine="diffusers", repo="Lightricks/LTX-2.5-Diffusers",
        mode="video", pipeline="ltx2", dtype="bfloat16",
        steps=30, guidance_scale=3.0, max_side=768, vram_gb=48, family="ltx2.5",
        notes=("video y sonido juntos (LTX2Pipeline); necesita diffusers>=0.40 y "
               "offload. Repo con acceso restringido: aceptá la licencia en "
               "Hugging Face e iniciá sesión con un token (HF_TOKEN). Pide "
               "~76 GB libres.").strip(),
        # El repo pesa 162 GiB: trae transformer_full/, upsamplers, una LoRA
        # suelta y shards duplicados (of-00008 y el archivo único de connectors).
        # LTX2Pipeline usa el índice of-00004 y connectors of-00002.
        ignore_patterns=(
            "transformer_full/*",
            "transformer/*-of-00008.safetensors",
            "connectors/diffusion_pytorch_model.safetensors",
            "latent_upsampler/*",
            "temporal_latent_upsampler/*",
            "ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
        ),
    ),
    "MiniMax-H3-High": ModelSpec(
        key="MiniMax-H3-High",
        tasks=("text-to-video",),
        label="MiniMax H3 33B (video con audio)",
        engine="diffusers", repo="MiniMaxAI/MiniMax-H3",
        mode="video", pipeline="minimax_h3", dtype="bfloat16",
        steps=30, guidance_scale=1.0, max_side=768, vram_gb=48, family="minimax",
        notes=("Calidad máxima (BF16 sin cuantizar): video + audio en un "
               "denoising. En VRAM baja corre por bloques desde RAM/disco: "
               "lento pero es la opción de mayor calidad. Pide ~135 GB libres "
               "y 64 GB de RAM (32 GB es el mínimo absoluto).").strip(),
        # t2va usa transformer/ + componentes compartidos; FL2VA/, Ref2VA/ y
        # transformer_ref/ son otros workflows (el repo completo pesa 464 GB).
        ignore_patterns=("FL2VA/*", "Ref2VA/*", "transformer_ref/*",
                         "assets/*", "docs/*", "scripts/*"),
    ),

    # ==================================================================
    # UPSCALERS — pesos para aumentar resolución
    # ==================================================================
    # El modo `upscale` corre SD-x4-Upscaler (StableDiffusionUpscalePipeline) con
    # la imagen de referencia del job. Las otras dos entradas son sólo pesos: su
    # motor sigue pendiente y se listan y descargan igual desde /admin/gpu.
    "MinimaxH3-Temporal-Upscaler4x": ModelSpec(
        key="MinimaxH3-Temporal-Upscaler4x",
        tasks=("video-to-video",),
        label="MiniMax H3 Temporal Upscaler 4x (video, latent)",
        engine="diffusers", repo="BobMcoy/MinimaxH3_Temporal_Upscaler4x",
        mode="upscale", pipeline="minimax_h3_upscale", dtype="bfloat16",
        steps=1, guidance_scale=0.0, max_side=1088, vram_gb=8,
        family="upscaler",
        notes=("Latent temporal upscaler 4x para el pipeline MiniMax H3: usa "
               "los pesos de MiniMax-H3-High (~135 GB) como base. El repo "
               "(2,8 GB) trae cuatro variantes; se baja la v3 desmear bf16 "
               "(693 MB). Licencia CC-BY-NC-4.0: no permite uso comercial. "
               "Pendiente de motor: el modo upscale sólo corre SD-x4-Upscaler.").strip(),
        allow_patterns=(
            "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        ),
    ),
    "SD-x4-Upscaler": ModelSpec(
        key="SD-x4-Upscaler",
        tasks=("image-to-image",),
        label="SD x4 Upscaler (imagen, 4x)",
        engine="diffusers", repo="stabilityai/stable-diffusion-x4-upscaler",
        mode="upscale", pipeline="sd_x4_upscale", dtype="float16",
        steps=1, guidance_scale=0.0, max_side=512, vram_gb=10,
        family="upscaler",
        notes=("StableDiffusionUpscalePipeline: sube 4x la imagen de "
               "referencia del job (mode \"upscale\" en la factoría). Se bajan "
               "sólo los componentes diffusers; los dos checkpoints sueltos de "
               "la raíz (3,5 GB cada uno) se ignoran. Licencia openrail++.").strip(),
        ignore_patterns=("*.ckpt", "x4-upscaler-ema.safetensors"),
    ),
    "SeedVR2-3B": ModelSpec(
        key="SeedVR2-3B",
        tasks=("video-to-video",),
        label="SeedVR2 3B (restauración y upscale de video)",
        engine="diffusers", repo="ByteDance-Seed/SeedVR2-3B",
        mode="upscale", pipeline="seedvr2", dtype="bfloat16",
        steps=1, guidance_scale=0.0, max_side=1280, vram_gb=12,
        family="upscaler",
        notes=("Upscaler y restaurador de video en un paso (Apache-2.0). "
               "Pesos en .pth: 13,6 GB el modelo y 1 GB el VAE. El código "
               "vive en github.com/ByteDance-Seed/SeedVR, no es un pipeline "
               "diffusers. Pendiente de motor: el modo upscale sólo corre "
               "SD-x4-Upscaler.").strip(),
    ),

    # ==================================================================
    # VIDEO AVANZADO — MiniMax-H3 ref2va, Pika H3 Flex y su LoRA Turbo
    # ==================================================================
    # Corren con diffusers >= 0.43 (ModularPipeline de MiniMax-H3/Pika H3
    # Flex + MiniMaxH3LoraLoaderMixin). Singularity V3 y la LoRA Turbo reusan
    # los componentes de MiniMaxAI/MiniMax-H3 (base_repo).
    "Minimax-H3-Singularity-V3": ModelSpec(
        key="Minimax-H3-Singularity-V3",
        tasks=("image-to-video",),
        label="MiniMax H3 Singularity V3 (ajuste ref2va)",
        engine="diffusers", repo="DataifyResearch/Minimax-h3_Singularity_V3",
        base_repo="MiniMaxAI/MiniMax-H3",
        base_ignore_patterns=("FL2VA/*", "Ref2VA/*", "transformer/*",
                              "assets/*", "docs/*", "scripts/*"),
        mode="video", pipeline="minimax_h3_ref2va", dtype="bfloat16",
        steps=8, guidance_scale=1.0, max_side=768, vram_gb=48,
        family="minimax",
        notes=("Ajuste de la comunidad sobre MiniMax-H3 para el flujo "
               "ref2va (imagen de referencia + texto → video con audio). "
               "Sólo trae los pesos del transformer_ref (bf16, int8 y "
               "pruned int8): usa los componentes y el transformer_ref de "
               "MiniMax-H3 como base y se baja la variante bf16. La "
               "generación toma la imagen de referencia del job "
               "(reference_image).").strip(),
        allow_patterns=(
            "Minimax-h3_Singularity_ref2va_v3_bf16.safetensors",
        ),
    ),
    "Pika-H3-Flex": ModelSpec(
        key="Pika-H3-Flex",
        tasks=("text-to-video", "image-to-video",),
        label="Pika H3 Flex (video con audio, 6 pasos)",
        engine="diffusers", repo="Pika-Labs/Pika-H3-Flex",
        mode="video", pipeline="pika_h3_flex", dtype="bfloat16",
        steps=6, guidance_scale=1.0, max_side=768, vram_gb=48,
        family="pika",
        notes=("Familia de video con audio estéreo sobre MiniMax-H3, con dos "
               "adaptadores: FL2VA (texto y cuadros de inicio/fin) y Ref2VA "
               "(hasta 9 imágenes, 3 videos y 3 audios de referencia). Trae "
               "los componentes diffusers (~210 GB: transformer, "
               "transformer_ref, text_encoder, VAE y audio VAE) y los "
               "adaptadores en fl2va/ y ref2va/. El worker sirve fl2va/t2va: "
               "el adaptador fl2va en 6 pasos fijos, con la imagen del job "
               "como primer cuadro si la trae. Licencia de la comunidad "
               "MiniMax-H3.").strip(),
        ignore_patterns=("assets/*", "comfy/*", "examples/*",
                         "licenses/*", "SHA256SUMS"),
    ),
    "Pika-H3-Flex-Turbo-LoRA": ModelSpec(
        key="Pika-H3-Flex-Turbo-LoRA",
        tasks=("text-to-video",),
        label="Pika H3 Flex Turbo LoRA (4 pasos)",
        engine="diffusers", repo="Pika-Labs/Pika-H3-Flex-Turbo-LoRA",
        base_repo="MiniMaxAI/MiniMax-H3",
        base_ignore_patterns=("FL2VA/*", "Ref2VA/*", "transformer_ref/*",
                              "assets/*", "docs/*", "scripts/*"),
        mode="video", pipeline="pika_h3_lora", dtype="bfloat16",
        steps=4, guidance_scale=1.0, max_side=768, vram_gb=48,
        family="minimax",
        notes=("LoRA de destilado few-step para MiniMax-H3: 2 pasos draft, "
               "4 pasos rápido y 8 pasos HD, en variante fl2va y ref2va. No "
               "es un modelo suelto: el worker aplica la LoRA fl2va de 4 "
               "pasos sobre los pesos base de MiniMax-H3 (t2va) con "
               "load_lora_weights (MiniMaxH3LoraLoaderMixin).").strip(),
        allow_patterns=("pika_h3_flex_turbo_4step_fl2va.safetensors",),
    ),
    "Stable-Video-Diffusion-XT": ModelSpec(
        key="Stable-Video-Diffusion-XT",
        tasks=("image-to-video",),
        label="Stable Video Diffusion XT (imagen → video)",
        engine="diffusers",
        repo="stabilityai/stable-video-diffusion-img2vid-xt",
        mode="video", pipeline="svd", dtype="float16",
        steps=25, guidance_scale=0.0, max_side=1024, max_frames=25,
        vram_gb=10, family="svd",
        notes=("Stable Video Diffusion XT (Stability AI, licencia de la "
               "comunidad): imagen de entrada → video de 25 cuadros (2 s a "
               "7 fps). Usa StableVideoDiffusionPipeline con pesos fp16; el "
               "texto no condiciona el clip. Se ignora la copia fp32 y los "
               "single-file (.safetensors sueltos) para no duplicar la "
               "descarga.").strip(),
        ignore_patterns=("svd_xt.safetensors", "svd_xt_image_decoder.safetensors",
                         "unet/diffusion_pytorch_model.safetensors",
                         "vae/diffusion_pytorch_model.safetensors",
                         "image_encoder/model.safetensors",
                         "comparison.png", "output_tile.gif"),
    ),
    "Wan2.1-VACE-1.3B": ModelSpec(
        key="Wan2.1-VACE-1.3B",
        tasks=("text-to-video", "image-to-video",),
        label="Wan 2.1 VACE 1.3B (video, referencia)",
        engine="diffusers", repo="Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        mode="video", pipeline="wan_vace", dtype="bfloat16",
        steps=30, guidance_scale=5.0, max_side=720, vram_gb=8,
        family="wan",
        notes=("Wan 2.1 VACE 1.3B en diffusers (WanVACEPipeline, ~18 GB): "
               "texto → video de 81 cuadros; si el job trae imagen, se usa "
               "como referencia de sujeto (reference_images). El video y la "
               "máscara de control de VACE no viajan en el pedido gRPC."
               ).strip(),
        ignore_patterns=("assets/*",),
    ),
}


# ----------------------------------------------------------------------
# Catálogo en runtime: model_catalog.yaml con fallback al dict embebido
# ----------------------------------------------------------------------

CATALOG_FILENAME = "model_catalog.yaml"
# Ruta explícita (despliegues con el catálogo fuera del repo).
CATALOG_ENV = "BM_MODEL_CATALOG"

# Campos declarativos del YAML. `null` / ausente = default del ModelSpec.
_SPEC_FIELDS = (
    "label", "engine", "repo", "mode", "pipeline", "dtype", "steps",
    "guidance_scale", "max_side", "max_frames", "vram_gb", "family", "notes",
    "tasks", "ignore_patterns", "base_repo", "base_ignore_patterns",
    "allow_patterns", "quantize_4bit",
)
_ENGINES = ("diffusers", "v1_bridge", "mock")


def catalog_candidates() -> list[Path]:
    """Rutas donde buscar el catálogo, en orden de prioridad."""
    root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    explicit = os.environ.get(CATALOG_ENV, "").strip()
    if explicit:
        candidates.append(Path(explicit))
    meipass = getattr(sys, "_MEIPASS", None)  # worker congelado (instalador)
    if meipass:
        candidates.append(Path(meipass) / CATALOG_FILENAME)
    candidates.append(root / CATALOG_FILENAME)
    return candidates


def _spec_from_entry(key: str, raw: object) -> ModelSpec:
    """Valida una entrada del YAML y la convierte en ModelSpec."""
    if not isinstance(raw, dict):
        raise ValueError("la entrada debe ser un mapa de campos")
    if raw.get("key") is not None and str(raw["key"]) != key:
        logger.warning(
            "[Catalog] '%s' declara key='%s': manda la clave del mapa",
            key, raw["key"],
        )
    kwargs = {f: raw[f] for f in _SPEC_FIELDS if raw.get(f) is not None}
    for field_name in ("ignore_patterns", "base_ignore_patterns",
                       "allow_patterns", "quantize_4bit", "tasks"):
        if field_name in kwargs:
            # YAML trae una lista; ModelSpec declara una tupla (asdict iguala).
            kwargs[field_name] = tuple(kwargs[field_name] or ())
    # repo es posicional obligatorio en ModelSpec: los mock no tienen pesos.
    kwargs.setdefault("repo", None)
    engine = str(kwargs.get("engine", ""))
    if engine not in _ENGINES:
        raise ValueError(f"engine inválido: {engine!r} (esperado {_ENGINES})")
    if not kwargs.get("pipeline"):
        raise ValueError("falta pipeline")
    if not kwargs.get("family"):
        raise ValueError("falta family")
    if engine != "mock" and not kwargs.get("repo"):
        raise ValueError("falta repo (obligatorio salvo engine=mock)")
    return ModelSpec(key=key, **kwargs)


def load_catalog(path: Path | None = None) -> dict[str, ModelSpec]:
    """Lee el catálogo del YAML; si no se puede, usa BUILTIN_CATALOG.

    Nunca lanza: un YAML roto (o la falta de PyYAML) no puede dejar al worker
    sin catálogo.
    """
    try:
        import yaml  # tardío: sin PyYAML el worker arranca con el embebido
    except ImportError:
        logger.warning(
            "[Catalog] PyYAML no instalado: uso el catálogo embebido (%d modelos)",
            len(BUILTIN_CATALOG),
        )
        return dict(BUILTIN_CATALOG)

    candidates = [Path(path)] if path is not None else catalog_candidates()
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        logger.warning(
            "[Catalog] no se encontró %s (buscado en %s): uso el catálogo embebido",
            CATALOG_FILENAME, ", ".join(str(p) for p in candidates),
        )
        return dict(BUILTIN_CATALOG)

    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.error("[Catalog] %s ilegible (%s): uso el catálogo embebido", source, exc)
        return dict(BUILTIN_CATALOG)

    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict) or not models:
        logger.error("[Catalog] %s sin un mapa 'models': uso el catálogo embebido", source)
        return dict(BUILTIN_CATALOG)

    catalog: dict[str, ModelSpec] = {}
    for entry_key, entry in models.items():
        try:
            catalog[str(entry_key)] = _spec_from_entry(str(entry_key), entry)
        except (TypeError, ValueError) as exc:
            # Una entrada mala no invalida el resto del catálogo.
            logger.error("[Catalog] entrada '%s' inválida en %s: %s", entry_key, source, exc)
    if not catalog:
        logger.error("[Catalog] sin entradas válidas en %s: uso el catálogo embebido", source)
        return dict(BUILTIN_CATALOG)

    logger.info("[Catalog] %d modelos cargados desde %s", len(catalog), source)
    return catalog


MODEL_CATALOG: dict[str, ModelSpec] = load_catalog()


def resolve(model_name: str, mode: str) -> ModelSpec:
    """Resuelve la spec de un modelo por nombre.

    Estrategia:
      1. Coincidencia exacta en el catálogo.
      2. Desconocido + modo image → el menor modelo real de imagen
         (evita descargar 57 GB por un typo en el nombre).
      3. Desconocido + resto → primer modelo real del modo pedido, o
         mock. Nunca un modelo de video 14B por accidente.
    """
    spec = MODEL_CATALOG.get(model_name or "")
    if spec is not None:
        return spec

    wanted = (mode or "").lower()
    candidates = [
        s for s in MODEL_CATALOG.values()
        if s.engine == "diffusers" and s.mode == wanted
    ]
    if not candidates:
        candidates = [s for s in MODEL_CATALOG.values() if s.engine == "diffusers"]
    if candidates:
        return min(candidates, key=lambda s: s.vram_gb)
    return MODEL_CATALOG["Wan2.1-T2V-14B"]
