"""Bounded Mandarin transcription with a local Vosk model (offline, private)."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import threading
import wave
from pathlib import Path

# Data lives inside the project folder, but Vosk on Windows needs an ASCII path.
# A directory junction C:\xiaoman-voice -> E:\机器\data\voice bridges the two.
DATA_DIR = next((parent / "data" / "voice" for parent in Path(__file__).resolve().parents
                   if (parent / "data" / "voice").is_dir()), None)
LINK = Path(r"C:\xiaoman-voice")


def _ensure_link():
    if LINK.exists() or DATA_DIR is None:
        return
    try:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(LINK), str(DATA_DIR)],
                       check=False, capture_output=True)
    except OSError:
        pass


def _model_candidates():
    _ensure_link()
    names = ("vosk-model-cn-0.22", "vosk-model-small-cn-0.22")
    for name in names:
        for base in (LINK, DATA_DIR):
            candidate = base / name
            if candidate.is_dir():
                yield candidate


MODEL_PATH = next(iter(_model_candidates()), None)
_lock = threading.Lock()
_model = None


def available():
    return MODEL_PATH is not None


def model_label():
    return MODEL_PATH.name if MODEL_PATH else "未安装"


def _check_audio(raw):
    try:
        with wave.open(io.BytesIO(raw), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("请使用 16 kHz 单声道录音。")
            if not 1600 <= audio.getnframes() <= 16000 * 30:
                raise ValueError("每段录音请控制在 0.1 至 30 秒。")
            frames = audio.readframes(audio.getnframes())
            if len(frames) != audio.getnframes() * 2:
                raise ValueError("录音不完整，请重试。")
            return frames
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取录音，请重试。") from exc


def transcribe(raw):
    global _model
    frames = _check_audio(raw)
    if not _lock.acquire(blocking=False):
        raise ValueError("正在识别另一段语音，请稍后重试。")
    try:
        try:
            from vosk import Model, KaldiRecognizer, SetLogLevel
        except ImportError as exc:
            raise ValueError("本机语音组件尚未安装。") from exc
        if MODEL_PATH is None:
            raise ValueError("本地中文语音模型尚未安装，可先使用浏览器识别。")
        if _model is None:
            SetLogLevel(-1)
            _model = Model(str(MODEL_PATH))
        recognizer = KaldiRecognizer(_model, 16000)
        recognizer.AcceptWaveform(frames)
        text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        # Vosk separates Chinese tokens with spaces.
        text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
        return {"text": text, "engine": "vosk-local", "model": MODEL_PATH.name}
    finally:
        _lock.release()
