"""Tests for the image-to-image / editing surface of ``image_generate``.

Mirrors the video-gen image-to-video tests: the unified ``image_generate``
tool routes to a provider's edit endpoint when ``image_url`` /
``reference_image_urls`` is supplied, otherwise to text-to-image. Coverage:

- In-tree FAL edit payload construction (``_build_fal_edit_payload``)
- In-tree FAL routing (text vs edit endpoint) via ``image_generate_tool``
- Plugin dispatch forwards image_url / reference_image_urls to ``generate()``
- ``capabilities()`` honesty drives the dynamic tool-schema description
- Models without an edit endpoint reject image inputs with a clear error
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
import yaml

from agent import image_gen_registry
from agent.image_gen_provider import ImageGenProvider


@pytest.fixture(autouse=True)
def _reset_registry():
    image_gen_registry._reset_for_tests()
    yield
    image_gen_registry._reset_for_tests()


@pytest.fixture
def cfg_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _write_cfg(home, cfg: dict):
    (home / "config.yaml").write_text(yaml.safe_dump(cfg))


# ---------------------------------------------------------------------------
# In-tree FAL edit payload + routing
# ---------------------------------------------------------------------------


class TestFalEditPayload:
    def test_edit_payload_includes_image_urls(self):
        from tools.image_generation_tool import _build_fal_edit_payload

        payload = _build_fal_edit_payload(
            "fal-ai/nano-banana-pro", "make it night", ["https://x/y.png"],
            "landscape",
        )
        assert payload["prompt"] == "make it night"
        assert payload["image_urls"] == ["https://x/y.png"]
        # nano-banana edit advertises aspect_ratio in edit_supports
        assert payload.get("aspect_ratio") == "16:9"

    def test_edit_payload_strips_keys_outside_edit_supports(self):
        from tools.image_generation_tool import _build_fal_edit_payload

        # gpt-image-2 edit does NOT advertise image_size (auto-inferred), so
        # it must be stripped even though the text-to-image path sets it.
        payload = _build_fal_edit_payload(
            "fal-ai/gpt-image-2", "swap bg", ["https://x/y.png"], "square",
        )
        assert "image_size" not in payload
        assert payload["image_urls"] == ["https://x/y.png"]
        assert payload["quality"] == "medium"

    def test_text_only_model_has_no_edit_endpoint(self):
        from tools.image_generation_tool import FAL_MODELS

        # z-image/turbo is a pure text-to-image model — no edit endpoint.
        assert "edit_endpoint" not in FAL_MODELS["fal-ai/z-image/turbo"]
        # while nano-banana-pro is edit-capable
        assert FAL_MODELS["fal-ai/nano-banana-pro"].get("edit_endpoint")


class TestMandatoryKeysSurviveWhitelist:
    """A model whose whitelist forgets the mandatory keys must not produce a
    request with the prompt / source images silently stripped."""

    _SIZES = {"square": "1024x1024", "landscape": "1536x1024", "portrait": "1024x1536"}

    def test_edit_keeps_prompt_and_image_urls(self, monkeypatch):
        from tools import image_generation_tool as t

        fake = {
            "size_style": "image_size_preset",
            "sizes": self._SIZES,
            "edit_supports": {"seed"},  # intentionally omits prompt + image_urls
        }
        monkeypatch.setitem(t.FAL_MODELS, "test/edit-model", fake)
        payload = t._build_fal_edit_payload(
            "test/edit-model", "make it blue", ["https://x/y.png"], "square",
        )
        assert payload["prompt"] == "make it blue"
        assert payload["image_urls"] == ["https://x/y.png"]

    def test_text_keeps_prompt(self, monkeypatch):
        from tools import image_generation_tool as t

        fake = {
            "size_style": "image_size_preset",
            "sizes": self._SIZES,
            "supports": {"seed"},  # intentionally omits prompt
        }
        monkeypatch.setitem(t.FAL_MODELS, "test/text-model", fake)
        payload = t._build_fal_payload("test/text-model", "a cat", aspect_ratio="square")
        assert payload["prompt"] == "a cat"


class TestFalRouting:
    def _patch_submit(self, monkeypatch, image_tool, capture: dict):
        class _Handler:
            def get(self_inner):
                return {"images": [{"url": "https://out/img.png", "width": 1, "height": 1}]}

        def fake_submit(endpoint, arguments):
            capture["endpoint"] = endpoint
            capture["arguments"] = arguments
            return _Handler()

        monkeypatch.setattr(image_tool, "_submit_fal_request", fake_submit)
        monkeypatch.setattr(image_tool, "fal_key_is_configured", lambda: True)
        monkeypatch.setattr(image_tool, "_resolve_managed_fal_gateway", lambda: None)

    def test_text_to_image_uses_base_endpoint(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)

        raw = image_tool.image_generate_tool(prompt="a cat", aspect_ratio="square")
        out = json.loads(raw)
        assert out["success"] is True
        assert out["modality"] == "text"
        assert capture["endpoint"] == "fal-ai/nano-banana-pro"
        assert "image_urls" not in capture["arguments"]

    def test_image_to_image_routes_to_edit_endpoint(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)

        raw = image_tool.image_generate_tool(
            prompt="make it night",
            aspect_ratio="square",
            image_url="https://in/src.png",
        )
        out = json.loads(raw)
        assert out["success"] is True
        assert out["modality"] == "image"
        assert capture["endpoint"] == "fal-ai/nano-banana-pro/edit"
        assert capture["arguments"]["image_urls"] == ["https://in/src.png"]

    def test_local_source_path_is_sent_as_data_url(self, cfg_home, monkeypatch):
        """FAL downloads source images itself, so a path on this machine has to
        travel as the image bytes, not as the path string."""
        import base64

        import tools.image_generation_tool as image_tool

        monkeypatch.setenv("TERMINAL_ENV", "local")
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
        src = cfg_home / "scene.png"
        src.write_bytes(png)

        raw = image_tool._handle_image_generate(
            {"prompt": "make it night", "aspect_ratio": "square", "image_url": str(src)},
        )
        assert json.loads(raw)["success"] is True
        sent = capture["arguments"]["image_urls"][0]
        assert sent.startswith("data:image/png;base64,")
        assert base64.b64decode(sent.split(",", 1)[1]) == png

    def test_missing_local_source_fails_before_calling_fal(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        monkeypatch.setenv("TERMINAL_ENV", "local")
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)

        raw = image_tool._handle_image_generate(
            {"prompt": "x", "image_url": str(cfg_home / "nope.png")},
        )
        out = json.loads(raw)
        assert out["success"] is False
        assert "Could not read the source image" in out["error"]
        assert "endpoint" not in capture

    def test_oversized_local_source_is_shrunk_under_the_cap(self, cfg_home, monkeypatch):
        import base64
        import io

        PIL = pytest.importorskip("PIL.Image")
        import tools.image_generation_tool as image_tool

        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setattr(image_tool, "_INLINE_SOURCE_MAX_BYTES", 20_000)
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)
        buf = io.BytesIO()
        PIL.effect_noise((600, 600), 80).convert("RGB").save(buf, format="PNG")
        src = cfg_home / "big.png"
        src.write_bytes(buf.getvalue())
        assert src.stat().st_size > 20_000

        raw = image_tool._handle_image_generate({"prompt": "x", "image_url": str(src)})
        assert json.loads(raw)["success"] is True
        sent = capture["arguments"]["image_urls"][0]
        assert sent.startswith("data:image/jpeg;base64,")
        assert len(base64.b64decode(sent.split(",", 1)[1])) <= 20_000

    def test_inlined_photo_loses_its_exif_and_keeps_its_orientation(self, cfg_home, monkeypatch):
        import base64
        import io

        Image = pytest.importorskip("PIL.Image")
        import tools.image_generation_tool as image_tool

        monkeypatch.setenv("TERMINAL_ENV", "local")
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        for orientation, expected_size in ((1, (90, 30)), (6, (30, 90))):
            capture: dict = {}
            self._patch_submit(monkeypatch, image_tool, capture)
            exif = Image.Exif()
            exif[0x0112] = orientation
            exif[0x010F] = "SomeCameraMaker"
            buf = io.BytesIO()
            Image.new("RGB", (90, 30), "red").save(
                buf, format="JPEG", exif=exif, icc_profile=b"fake-icc")
            src = cfg_home / f"photo{orientation}.jpg"
            src.write_bytes(buf.getvalue())

            image_tool._handle_image_generate({"prompt": "x", "image_url": str(src)})
            sent = base64.b64decode(capture["arguments"]["image_urls"][0].split(",", 1)[1])
            assert b"SomeCameraMaker" not in sent
            out = Image.open(io.BytesIO(sent))
            assert out.size == expected_size
            assert not out.getexif()
            assert out.info.get("icc_profile") == b"fake-icc"

    def test_broken_lossless_strip_falls_back_to_a_clean_reencode(self, monkeypatch):
        import io

        Image = pytest.importorskip("PIL.Image")
        import tools.image_generation_tool as image_tool

        exif = Image.Exif()
        exif[0x010F] = "SomeCameraMaker"
        buf = io.BytesIO()
        Image.new("RGB", (40, 20), "blue").save(buf, format="JPEG", exif=exif)
        data = buf.getvalue()
        monkeypatch.setattr(image_tool, "_strip_jpeg_metadata_segments", lambda d: d[: len(d) // 2])

        out, mime = image_tool._strip_image_metadata(data, "image/jpeg")
        img = Image.open(io.BytesIO(out))
        img.load()
        assert img.size == (40, 20)
        assert b"SomeCameraMaker" not in out

    def test_references_past_the_model_cap_are_never_read(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        monkeypatch.setenv("TERMINAL_ENV", "local")
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)
        seen: list = []
        monkeypatch.setattr(image_tool, "_inline_local_source", lambda s, t: seen.append(s) or s)
        cap = int(image_tool.FAL_MODELS["fal-ai/nano-banana-pro"].get("max_reference_images") or 1)
        refs = [f"https://in/{i}.png" for i in range(cap + 5)]

        image_tool._handle_image_generate({"prompt": "x", "image_url": "https://in/src.png",
                                           "reference_image_urls": refs})
        assert len(seen) == cap

    def test_reference_images_clamped_to_model_cap(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        # nano-banana-pro caps at 2 reference images.
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)

        raw = image_tool.image_generate_tool(
            prompt="blend",
            image_url="https://in/a.png",
            reference_image_urls=["https://in/b.png", "https://in/c.png", "https://in/d.png"],
        )
        out = json.loads(raw)
        assert out["success"] is True
        assert capture["arguments"]["image_urls"] == ["https://in/a.png", "https://in/b.png"]

    def test_text_only_model_rejects_image_url(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/z-image/turbo"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)

        raw = image_tool.image_generate_tool(
            prompt="edit this", image_url="https://in/src.png",
        )
        out = json.loads(raw)
        assert out["success"] is False
        assert "image-to-image" in out["error"]
        # Must NOT have submitted anything.
        assert capture == {}

    def test_edit_skips_upscaler(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool

        # flux-2-pro has upscale=True for text-to-image, but edits must skip it.
        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/flux-2-pro"}})
        capture: dict = {}
        self._patch_submit(monkeypatch, image_tool, capture)
        upscale_called = {"hit": False}
        monkeypatch.setattr(
            image_tool, "_upscale_image",
            lambda *a, **k: upscale_called.__setitem__("hit", True) or None,
        )

        raw = image_tool.image_generate_tool(
            prompt="tweak", image_url="https://in/src.png",
        )
        out = json.loads(raw)
        assert out["success"] is True
        assert out["modality"] == "image"
        assert upscale_called["hit"] is False


# ---------------------------------------------------------------------------
# Plugin dispatch forwarding
# ---------------------------------------------------------------------------


class _EditCapableProvider(ImageGenProvider):
    def __init__(self):
        self.received: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "editcap"

    def capabilities(self) -> Dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 4}

    def generate(self, prompt, aspect_ratio="landscape", *, image_url=None,
                 reference_image_urls=None, **kwargs):
        self.received = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "image_url": image_url,
            "reference_image_urls": reference_image_urls,
        }
        return {
            "success": True, "image": "/tmp/out.png", "model": "editcap-1",
            "prompt": prompt, "aspect_ratio": aspect_ratio,
            "modality": "image" if image_url else "text", "provider": "editcap",
        }


class _LegacyProvider(ImageGenProvider):
    """Provider whose generate() predates image_url (no **kwargs absorb)."""

    @property
    def name(self) -> str:
        return "legacy"

    def generate(self, prompt, aspect_ratio="landscape"):  # narrow signature
        return {"success": True, "image": "/tmp/legacy.png", "provider": "legacy"}


class TestPluginDispatchImageToImage:
    def test_dispatch_forwards_image_url(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool
        from hermes_cli import plugins as plugins_module
        from agent import image_gen_registry as reg

        provider = _EditCapableProvider()
        reg.register_provider(provider)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "editcap")
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(reg, "get_provider", lambda n: provider if n == "editcap" else None)

        raw = image_tool._dispatch_to_plugin_provider(
            "make night", "square",
            image_url="https://in/src.png",
            reference_image_urls=["https://in/ref.png"],
        )
        out = json.loads(raw)
        assert out["success"] is True
        assert out["modality"] == "image"
        assert provider.received["image_url"] == "https://in/src.png"
        assert provider.received["reference_image_urls"] == ["https://in/ref.png"]

    def test_dispatch_text_only_when_no_image(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool
        from hermes_cli import plugins as plugins_module
        from agent import image_gen_registry as reg

        provider = _EditCapableProvider()
        reg.register_provider(provider)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "editcap")
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(reg, "get_provider", lambda n: provider if n == "editcap" else None)

        raw = image_tool._dispatch_to_plugin_provider("a dog", "landscape")
        out = json.loads(raw)
        assert out["success"] is True
        assert provider.received["image_url"] is None
        assert "reference_image_urls" not in provider.received or provider.received["reference_image_urls"] is None

    def test_legacy_provider_edit_request_surfaces_clear_error(self, cfg_home, monkeypatch):
        import tools.image_generation_tool as image_tool
        from hermes_cli import plugins as plugins_module
        from agent import image_gen_registry as reg

        provider = _LegacyProvider()
        reg.register_provider(provider)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "legacy")
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(reg, "get_provider", lambda n: provider if n == "legacy" else None)

        raw = image_tool._dispatch_to_plugin_provider(
            "edit it", "square", image_url="https://in/src.png",
        )
        out = json.loads(raw)
        assert out["success"] is False
        assert out["error_type"] == "modality_unsupported"


# ---------------------------------------------------------------------------
# Dynamic schema reflects active capabilities
# ---------------------------------------------------------------------------


class _PluginBothProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return "both"

    def is_available(self) -> bool:
        return True

    def default_model(self) -> Optional[str]:
        return "both-v1"

    def capabilities(self) -> Dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 5}

    def generate(self, prompt, aspect_ratio="landscape", *, image_url=None,
                 reference_image_urls=None, **kwargs):
        return {"success": True}


class TestDynamicSchema:
    def _no_discovery(self, monkeypatch):
        import hermes_cli.plugins as plugins_module
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)

    def test_fal_edit_model_advertises_both(self, cfg_home, monkeypatch):
        from tools.image_generation_tool import _build_dynamic_image_schema

        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/nano-banana-pro"}})
        desc = _build_dynamic_image_schema()["description"]
        assert "text-to-image" in desc and "image-to-image" in desc
        assert "routes automatically" in desc

    def test_fal_text_only_model_warns(self, cfg_home, monkeypatch):
        from tools.image_generation_tool import _build_dynamic_image_schema

        _write_cfg(cfg_home, {"image_gen": {"model": "fal-ai/z-image/turbo"}})
        desc = _build_dynamic_image_schema()["description"]
        assert "text-to-image only" in desc
        assert "NOT capable of image-to-image" in desc

    def test_plugin_both_provider_advertises_refs(self, cfg_home, monkeypatch):
        from tools.image_generation_tool import _build_dynamic_image_schema
        from agent import image_gen_registry as reg

        _write_cfg(cfg_home, {"image_gen": {"provider": "both"}})
        reg.register_provider(_PluginBothProvider())
        self._no_discovery(monkeypatch)

        desc = _build_dynamic_image_schema()["description"]
        assert "image-to-image / editing" in desc
        assert "up to 5 reference image(s)" in desc

    def test_builder_wired_into_registry(self):
        from tools.registry import discover_builtin_tools, registry

        discover_builtin_tools()
        entry = registry._tools["image_generate"]
        assert entry.dynamic_schema_overrides is not None
        out = entry.dynamic_schema_overrides()
        assert "description" in out
