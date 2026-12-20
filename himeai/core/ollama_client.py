"""Minimal local Ollama HTTP client: model listing, pulling, and streaming chat."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import requests

from ..config import app_home, normalize_host


class OllamaError(Exception):
    """Base error for Ollama communication problems."""


class OllamaUnavailable(OllamaError):
    """Ollama server is not running or cannot be reached."""


class ModelMissing(OllamaError):
    """The selected model has not been pulled yet."""

    def __init__(self, model: str, server_error: str = "") -> None:
        self.model = model
        self.server_error = server_error
        super().__init__(
            f"Model '{model}' isn't installed yet. Pull it with:  ollama pull {model}"
            "  — or use /model to pick or download one."
        )


@dataclass
class ModelInfo:
    name: str
    size: int = 0
    parameter_size: str = ""
    family: str = ""
    quantization: str = ""
    modified_at: str = ""

    @property
    def size_label(self) -> str:
        if self.size <= 0:
            return "?"
        value = float(self.size)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if value < 1024 or unit == "TB":
                return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
            value /= 1024
        return f"{self.size} B"

    @property
    def params_billions(self) -> float | None:
        """Best-effort parameter count in billions from Ollama's metadata or the tag."""
        text = (self.parameter_size or "").strip()
        try:
            if text:
                if text.upper().endswith("B"):
                    return float(text[:-1])
                if text.upper().endswith("M"):
                    return float(text[:-1]) / 1000.0
            tag = self.name.rsplit(":", 1)[-1]
            if tag.lower().endswith("b"):
                return float(tag[:-1])
            if tag.lower().endswith("m"):
                return float(tag[:-1]) / 1000.0
        except ValueError:
            return None
        return None

    @property
    def is_small(self) -> bool:
        params = self.params_billions
        return params is None or params <= 2.05


def normalize_model_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return name
    last = name.rsplit("/", 1)[-1]
    if ":" not in last:
        return name + ":latest"
    return name


def model_matches(a: str, b: str) -> bool:
    return normalize_model_name(a).lower() == normalize_model_name(b).lower()


def find_ollama_binary() -> str | None:
    candidates = [
        shutil.which("ollama"),
        str(Path.home() / ".local" / "bin" / "ollama"),
        str(Path.home() / ".local" / "opt" / "ollama" / "bin" / "ollama"),
        "/usr/local/bin/ollama",
        "/usr/bin/ollama",
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


class OllamaClient:
    def __init__(self, host: str | None = None) -> None:
        self.host = normalize_host(host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434")
        self.session = requests.Session()
        self._server_process: subprocess.Popen[bytes] | None = None
        self._log_handle = None
        self._atexit_registered = False

    # ------------------------------------------------------------------ server
    def set_host(self, host: str) -> None:
        self.host = normalize_host(host)

    def _url(self, path: str) -> str:
        return f"{self.host}{path}"

    def is_local(self) -> bool:
        return any(h in self.host for h in ("127.0.0.1", "localhost", "0.0.0.0", "[::1]"))

    def is_running(self, timeout: float = 1.5) -> bool:
        try:
            resp = self.session.get(self._url("/api/tags"), timeout=timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def ensure_server(self, wait_seconds: float = 30.0) -> tuple[bool, str]:
        """Start a private local `ollama serve` if the API isn't reachable."""
        if self.is_running():
            return True, "Ollama is already running."
        if not self.is_local():
            return False, f"Can't reach Ollama at {self.host}. Make sure that server is running."
        binary = find_ollama_binary()
        if not binary:
            return (
                False,
                "Ollama isn't installed. Run ./install.sh, or install it from https://ollama.com/download "
                "and then restart HimeAI.",
            )
        env = os.environ.copy()
        bind = self.host.split("://", 1)[-1]
        env.setdefault("OLLAMA_HOST", bind)
        log_path = app_home() / "ollama.log"
        log_dir = log_path.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._log_handle = open(log_path, "ab", buffering=0)
            self._server_process = subprocess.Popen(
                [binary, "serve"],
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            return False, f"Couldn't start Ollama: {exc}"
        if not self._atexit_registered:
            atexit.register(self.stop_server)
            self._atexit_registered = True

        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self.is_running(timeout=1.0):
                return True, "Started local Ollama server."
            if self._server_process.poll() is not None:
                return (
                    False,
                    f"Ollama exited right after starting. Check {log_path} for details.",
                )
            time.sleep(0.3)
        return False, f"Ollama didn't become ready in time. Check {log_path}."

    def stop_server(self) -> None:
        proc = self._server_process
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._server_process = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    # ------------------------------------------------------------------- models
    def list_models(self) -> list[ModelInfo]:
        try:
            resp = self.session.get(self._url("/api/tags"), timeout=4)
        except requests.ConnectionError as exc:
            raise OllamaUnavailable(
                f"Can't reach Ollama at {self.host}. Is `ollama serve` running?"
            ) from exc
        except requests.RequestException as exc:
            raise OllamaUnavailable(f"Ollama request failed: {exc}") from exc
        if resp.status_code != 200:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code} while listing models.")
        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaError("Ollama sent an unexpected response while listing models.") from exc
        models: list[ModelInfo] = []
        for item in data.get("models") or []:
            details = item.get("details") or {}
            models.append(
                ModelInfo(
                    name=str(item.get("name") or item.get("model") or ""),
                    size=int(item.get("size") or 0),
                    parameter_size=str(details.get("parameter_size") or ""),
                    family=str(details.get("family") or ""),
                    quantization=str(details.get("quantization_level") or ""),
                    modified_at=str(item.get("modified_at") or ""),
                )
            )
        models = [m for m in models if m.name]
        models.sort(key=lambda m: m.name.lower())
        return models

    def has_model(self, model: str) -> bool:
        try:
            models = self.list_models()
        except OllamaError:
            return False
        return any(model_matches(m.name, model) for m in models)

    def preload_model(self, model: str, keep_alive: str = "30m") -> bool:
        """Best-effort: load a model into memory so the first reply is faster."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": keep_alive,
        }
        low = (model or "").lower()
        if low.startswith("qwen3") or "/qwen3" in low or "qwen3:" in low:
            payload["think"] = False
        try:
            resp = self.session.post(self._url("/api/generate"), json=payload, timeout=(3, 90))
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def _raise_for_error_response(self, resp: requests.Response, model: str) -> None:
        error_text = ""
        try:
            body = resp.json()
            if isinstance(body, dict):
                error_text = str(body.get("error") or "")
        except ValueError:
            error_text = (resp.text or "")[:300]
        low = error_text.lower()
        if resp.status_code == 404 or ("not found" in low and "model" in low):
            raise ModelMissing(model, error_text)
        raise OllamaError(error_text or f"Ollama returned HTTP {resp.status_code}.")

    def pull_stream(self, model: str) -> Iterator[dict[str, Any]]:
        """Yield Ollama pull progress objects until completion."""
        model = model.strip()
        if not model:
            raise OllamaError("Type a model name first, for example qwen3:1.7b")
        payload = {"model": model, "stream": True}
        try:
            resp = self.session.post(self._url("/api/pull"), json=payload, stream=True, timeout=(5, 3600))
        except requests.ConnectionError as exc:
            raise OllamaUnavailable(f"Can't reach Ollama at {self.host}.") from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Pull request failed: {exc}") from exc
        if resp.status_code != 200:
            self._raise_for_error_response(resp, model)
        try:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("error"):
                    raise OllamaError(str(obj["error"]))
                yield obj
        finally:
            resp.close()

    # --------------------------------------------------------------------- chat
    def _chat_payload(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        stream: bool,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
        fmt: Any = None,
        keep_alive: str | int | None = "10m",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": options or {},
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if think is not None:
            payload["think"] = think
        if fmt is not None:
            payload["format"] = fmt
        return payload

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = "10m",
    ) -> Iterator[str]:
        """Yield response text chunks from /api/chat."""
        payload = self._chat_payload(
            messages, model, stream=True, options=options, think=think, keep_alive=keep_alive
        )
        try:
            resp = self.session.post(
                self._url("/api/chat"), json=payload, stream=True, timeout=(5, 600)
            )
        except requests.ConnectionError as exc:
            raise OllamaUnavailable(
                "Ollama isn't running or can't be reached. Start it with `ollama serve` and try again."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Chat request failed: {exc}") from exc

        if resp.status_code != 200:
            self._raise_for_error_response(resp, model)

        saw_content = False
        try:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("error"):
                    text = str(obj["error"])
                    if "not found" in text.lower():
                        raise ModelMissing(model, text)
                    raise OllamaError(text)
                message = obj.get("message") or {}
                content = message.get("content")
                if content:
                    saw_content = True
                    yield str(content)
                if obj.get("done"):
                    break
        except requests.RequestException as exc:
            raise OllamaError(f"Lost connection to Ollama while replying: {exc}") from exc
        finally:
            resp.close()

        if not saw_content:
            # Empty reply with no error is unusual; callers decide how to present it.
            return

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
        fmt: Any = None,
        keep_alive: str | int | None = "10m",
    ) -> str:
        """Non-streaming chat call, used for memory extraction."""
        payload = self._chat_payload(
            messages, model, stream=False, options=options, think=think, fmt=fmt, keep_alive=keep_alive
        )
        try:
            resp = self.session.post(self._url("/api/chat"), json=payload, timeout=(5, 600))
        except requests.ConnectionError as exc:
            raise OllamaUnavailable("Ollama isn't running or can't be reached.") from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Chat request failed: {exc}") from exc
        if resp.status_code != 200:
            self._raise_for_error_response(resp, model)
        try:
            obj = resp.json()
        except ValueError as exc:
            raise OllamaError("Ollama sent an unexpected response.") from exc
        if obj.get("error"):
            raise OllamaError(str(obj["error"]))
        return str((obj.get("message") or {}).get("content") or "")
