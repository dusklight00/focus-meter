"""Speech-to-text detector wrapping SpeechRecognition with graceful failure handling."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class SpeechToTextDetector:
    """Transcribe speech from an audio file using Google's Web Speech API.

    Implements the ``SpeechTranscriber`` protocol. Network or recognition
    failures return ``None`` rather than crashing the audio pipeline.
    """

    def __init__(self, language: str | None = None, timeout: float = 10.0) -> None:
        # Lazy import keeps package import fast and allows unit tests to run
        # without SpeechRecognition installed.
        import speech_recognition as sr

        self._sr: Any = sr
        self._recognizer: Any = sr.Recognizer()
        self._recognizer.operation_timeout = timeout
        self._language = language

    def transcribe(self, audio_path: str | Path) -> str | None:
        """Return transcribed text for ``audio_path``, or ``None`` on failure."""
        path = Path(audio_path)
        if not path.is_file():
            logger.warning("Audio file not found for transcription: %s", path)
            return None

        try:
            with self._sr.AudioFile(str(path)) as source:
                audio = self._recognizer.record(source)
            if self._language is not None:
                text = self._recognizer.recognize_google(audio, language=self._language)
            else:
                text = self._recognizer.recognize_google(audio)
            return str(text)
        except self._sr.UnknownValueError:
            logger.warning("Speech could not be understood in %s", path)
            return None
        except self._sr.RequestError as exc:
            logger.warning("Speech recognition request failed for %s: %s", path, exc)
            return None
        except (OSError, ValueError, EOFError) as exc:
            logger.warning("Could not read audio file %s: %s", path, exc)
            return None
