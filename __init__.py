"""GPU Dictation: local Whisper for Hermes on NVIDIA, AMD and Intel GPUs.

Registers the speech-to-text provider `gpu-dictation`. It runs Whisper with transcribe.cpp, which
uses Vulkan (Metal on Apple silicon) and falls back to the CPU.
"""

from __future__ import annotations

import logging
from typing import Any

from hermes_sdk import CliArgument, CliContext, CliResult, Plugin, SetupContext
from hermes_sdk.providers import TranscriptionProvider

from .assets import MODELS, InstallError, Store, native_wheel
from .audio import decode
from .engine import Engine, EngineError
from .installer import Installer, warm_up
from .live import LiveSession

NAME = "gpu-dictation"
DEFAULT_MODEL = "turbo"
DEFAULT_IDLE_SECONDS = 900
MODEL_NOTES = {
    "turbo": "Whisper large-v3-turbo, most accurate",
    "small": "Whisper small, less memory",
    "base": "Whisper base, for slow computers",
}

plugin = Plugin()
logger = logging.getLogger(__name__)
_providers: list[GpuDictation] = []


def _new_engine(services) -> Engine:
    def options() -> tuple[str, float]:
        device = str(services.settings.get("device") or "auto").strip().lower()
        idle = services.settings.get("unload_after_idle_seconds", DEFAULT_IDLE_SECONDS)
        return device, idle if isinstance(idle, (int, float)) else DEFAULT_IDLE_SECONDS

    return Engine(Store(services.data_dir), options)


def _language(tag: str | None) -> str | None:
    """`id-ID` becomes `id`. None lets Whisper detect the language."""
    code = (tag or "").replace("_", "-").split("-")[0].lower()
    return None if code in ("", "auto") else code


class GpuDictation(TranscriptionProvider):
    def __init__(self, engine: Engine, services) -> None:
        self._engine = engine
        self._services = services
        self._installer = Installer(engine)

    @property
    def name(self) -> str:
        return NAME

    @property
    def display_name(self) -> str:
        return "GPU Dictation"

    def get_setup_schema(self) -> dict[str, Any]:
        tag = "Local Whisper on NVIDIA, AMD and Intel GPUs"
        if not self._engine.store.has_engine:
            tag += " (downloads about 0.9 GB with the first dictation)"
        return {"name": self.display_name, "badge": "free", "tag": tag, "env_vars": []}

    def is_available(self) -> bool:
        return native_wheel() is not None

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": name, "display": MODEL_NOTES[name]} for name in MODELS]

    def transcribe(
        self, file_path: str, *, model: str | None = None, language: str | None = None, **extra: Any
    ) -> dict[str, Any]:
        model = model or DEFAULT_MODEL
        store = self._engine.store
        try:
            if model not in MODELS:
                raise EngineError(f"Unknown model {model!r}. Choose one of: {', '.join(MODELS)}")
            if not (store.has_engine and store.has_model(model)):
                if self._services.settings.get("auto_download", True) is False:
                    raise EngineError(f"The {model} model is not installed. Run: hermes {NAME} setup --model {model}")
                self._installer.start(model)
                return self._transcribe_with_hermes(file_path)
            if self._installer.running:
                return self._transcribe_with_hermes(file_path)
            text = self._engine.transcribe(decode(file_path), model, _language(language), extra.get("prompt"))
        except EngineError as exc:
            return self._failed(str(exc))
        except Exception as exc:  # The provider contract: never raise.
            logger.exception("GPU dictation failed")
            return self._failed(f"GPU dictation failed: {exc}")
        return {"success": True, "transcript": text, "provider": NAME}

    def _chosen_model(self) -> str:
        return self._services.backends.config(NAME, family="transcription").get("model") or DEFAULT_MODEL

    @property
    def streaming_capable(self) -> bool:
        """Without a GPU or before the setup is done, Hermes shows words its own way or not at all."""
        store = self._engine.store
        on_cpu = "cpu" in (self._engine.device_type, self._services.settings.get("device"))
        if on_cpu or self._installer.running or not store.has_engine:
            return False
        model = self._chosen_model()
        return model in MODELS and store.has_model(model)

    def open_stream_session(self, *, language: str | None = None, prompt: str | None = None) -> LiveSession:
        model = self._chosen_model()

        def recognize(audio: bytes, spoken: str | None, live: bool) -> dict:
            return self._engine.request(audio, model, spoken, prompt, live=live)

        return LiveSession(recognize, _language(language), NAME)

    def _transcribe_with_hermes(self, file_path: str) -> dict[str, Any]:
        """Hermes's own local speech-to-text, until the engine is ready."""
        try:
            result = self._services.media.transcribe_local(file_path)
        except Exception as exc:
            logger.info("Hermes's own local speech-to-text is not usable meanwhile: %s", exc)
            if self._installer.error:
                return self._failed(f"GPU Dictation could not finish its setup: {self._installer.error}")
            return self._failed(
                f"GPU Dictation is still setting itself up ({self._installer.percent}%). Try again in a few minutes."
            )
        return {"success": True, "transcript": result.text, "provider": result.provider}

    @staticmethod
    def _failed(message: str) -> dict[str, Any]:
        return {"success": False, "transcript": "", "error": message, "provider": NAME}

    def close(self) -> None:
        self._installer.close()
        self._engine.close()


def _build_provider(services) -> GpuDictation:
    provider = GpuDictation(_new_engine(services), services)
    _providers.append(provider)
    return provider


plugin.speech(_build_provider)
plugin.skill("setup", "skills/setup/SKILL.md", "Set up, tune, troubleshoot or remove GPU Dictation.")


@plugin.setup
def setup(ctx: SetupContext):
    def close() -> None:
        while _providers:
            _providers.pop().close()

    return close


@plugin.cli_command(
    f"{NAME} setup",
    "Download the engine and a Whisper model, test them, and use them for speech-to-text",
    arguments=(
        CliArgument("--model", help="Whisper model", choices=tuple(MODELS), default=DEFAULT_MODEL),
        CliArgument("--yes", help="Download without asking", flag=True, aliases=("-y",)),
    ),
)
def set_up(ctx: CliContext, args) -> CliResult:
    model = args["model"]
    engine = _new_engine(ctx.services)
    try:
        wanted = engine.store.missing(model)
        if wanted and not args["yes"]:
            size = sum(asset.size for asset in wanted) // 1_000_000
            ctx.echo(f"This downloads about {size} MB from pypi.org and huggingface.co.")
            if not (ctx.interactive and ctx.ui.confirm("Continue?")):
                return CliResult("Nothing was downloaded. Use --yes to skip this question.", 1)
        engine.store.install(model, _progress(ctx))
        ctx.echo("Testing the engine. The first run on a GPU can take half a minute...")
        warm_up(engine, model)
    except (InstallError, EngineError) as exc:
        return CliResult(str(exc), 1)
    finally:
        engine.close()
    ready = f"Ready: {model} runs on {engine.device}."
    try:
        ctx.services.backends.update_config(
            NAME, lambda block: block.update(model=model), family="transcription", select=True
        )
    except (PermissionError, ValueError) as exc:
        return CliResult(
            f"{ready}\nHermes did not switch to it ({exc}). Run:\n"
            f"  hermes config set stt.provider {NAME}\n  hermes config set stt.{NAME}.model {model}",
            1,
        )
    return CliResult(
        f"{ready}\nHermes now uses it for dictation and voice messages. Two settings you may want:\n"
        "  hermes config set stt.language id      the language you speak; Hermes assumes en\n"
        "  hermes config set stt.streaming true   show the words while you speak"
    )


def _progress(ctx: CliContext):
    shown: set[tuple[str, int]] = set()

    def progress(name: str, done: int, total: int) -> None:
        step = (name, done * 10 // total)
        if total > 10_000_000 and step not in shown:
            shown.add(step)
            ctx.echo(f"{name}: {step[1] * 10}%")

    return progress


@plugin.cli_command(f"{NAME} status", "Show the installed models and the devices the engine can use")
def status(ctx: CliContext, args) -> CliResult:
    engine = _new_engine(ctx.services)
    if native_wheel() is None:
        return CliResult("There is no engine build for this computer.", 1)
    if not engine.store.has_engine:
        return CliResult(f"Not downloaded yet. The first dictation starts it, or run: hermes {NAME} setup", 1)
    try:
        devices = engine.devices()
    except EngineError as exc:
        return CliResult(str(exc), 1)
    kinds = {"gpu": "dedicated GPU", "igpu": "integrated GPU", "cpu": "CPU"}
    lines = ["Models: " + (", ".join(m for m in MODELS if engine.store.has_model(m)) or "none"), "Devices:"]
    lines += [f"  {d['device']} ({kinds.get(d['type'], d['type'])})" for d in devices]
    lines.append(f"Device setting: {ctx.services.settings.get('device') or 'auto'}")
    lines.append(f"Speech-to-text provider: {ctx.services.backends.selected('transcription') or 'chosen by Hermes'}")
    return CliResult("\n".join(lines))


@plugin.cli_command(f"{NAME} remove", "Delete the downloaded engine and models")
def remove(ctx: CliContext, args) -> CliResult:
    if ctx.services.backends.selected("transcription") == NAME:
        return CliResult(
            "Dictation still uses GPU Dictation and would download it again. Switch first, for example:\n"
            "  hermes config set stt.provider local",
            1,
        )
    store = Store(ctx.services.data_dir)
    if not store.root.exists():
        return CliResult("Nothing to remove.")
    try:
        store.remove()
    except OSError:
        return CliResult("Some files are in use. Quit Hermes and run this again.", 1)
    return CliResult("Removed the engine and models.")
