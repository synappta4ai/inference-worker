"""Modo `upscale`: la factoría agranda la imagen de referencia del job.

Sin pesos: se usa un pipeline falso que devuelve la imagen de entrada
agrandada, para cubrir la lectura de `reference_image`, el guardado del PNG y
los errores de un job sin imagen.
"""

from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from engines import diffusion_factory as factory
from engines.base import MODEL_CATALOG


def _png(width: int = 8, height: int = 8) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeUpscalePipe:
    """Devuelve la imagen de entrada al cuádruple, como el pipeline real."""

    def __call__(self, image=None, prompt="", num_inference_steps=1, **kwargs):
        out = image.resize((image.width * 4, image.height * 4))
        return SimpleNamespace(images=[out])


def _request(reference: object) -> SimpleNamespace:
    return SimpleNamespace(
        job_id="syn_test",
        prompt="una foto",
        negative_prompt="",
        width=0,
        height=0,
        num_frames=0,
        fps=0,
        seed=0,
        reference_image=reference,
    )


def test_upscale_tiene_loader(tmp_path):
    assert factory.LOADERS["upscale"] is factory._load_upscale_pipeline

    out_name = factory._run_upscale(
        _FakeUpscalePipe(),
        _request(_png()),
        MODEL_CATALOG["SD-x4-Upscaler"],
        str(tmp_path),
        lambda *_: None,
        SimpleNamespace(is_set=lambda: False),
        4,
    )

    saved = tmp_path / out_name
    assert saved.is_file()
    assert Image.open(saved).size == (32, 32)


def test_upscale_acepta_la_imagen_en_base64(tmp_path):
    """El padre manda el pedido como JSON: la imagen llega en base64."""
    encoded = base64.b64encode(_png()).decode("ascii")

    out_name = factory._run_upscale(
        _FakeUpscalePipe(),
        _request(encoded),
        MODEL_CATALOG["SD-x4-Upscaler"],
        str(tmp_path),
        lambda *_: None,
        SimpleNamespace(is_set=lambda: False),
        4,
    )

    assert (tmp_path / out_name).is_file()


def test_upscale_sin_imagen_falla_claro(tmp_path):
    with pytest.raises(RuntimeError, match="necesita una imagen de entrada"):
        factory._run_upscale(
            _FakeUpscalePipe(),
            _request(b""),
            MODEL_CATALOG["SD-x4-Upscaler"],
            str(tmp_path),
            lambda *_: None,
            SimpleNamespace(is_set=lambda: False),
            4,
        )


def test_request_payload_lleva_la_imagen_en_base64():
    payload = factory._request_payload(_request(b"\x89PNG"))

    assert base64.b64decode(payload["reference_image"]) == b"\x89PNG"


def test_imagen_a_video_sigue_bloqueado():
    """Sólo el upscaler acepta imagen: i2v necesita más que esto."""
    with pytest.raises(RuntimeError, match="image-to-video"):
        factory._reject_image_to_video(MODEL_CATALOG["CogVideoX-5B-I2V"])
