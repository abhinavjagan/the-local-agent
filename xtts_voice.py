from __future__ import annotations

import os
import re
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"


class XTTSVoice:
    def __init__(
        self,
        speaker_wav: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        output_dir: str | None = None,
    ) -> None:
        self.speaker_wav = speaker_wav or os.getenv("XTTS_SPEAKER_WAV", "")
        self.speaker = speaker or os.getenv("XTTS_SPEAKER", "")
        if not self.speaker_wav and not self.speaker:
            raise ValueError(
                "XTTS needs a speaker voice. Pass --speaker-wav, --speaker, "
                "XTTS_SPEAKER_WAV, or XTTS_SPEAKER."
            )

        self.language = language or os.getenv("XTTS_LANGUAGE", "en")
        self.output_dir = Path(output_dir or os.getenv("XTTS_OUTPUT_DIR", ROOT / "audio")).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._tts = None

    def synthesize(self, text: str, name: str = "agent_reply", play: bool = True) -> Path:
        output_path = self.output_dir / f"{safe_name(name)}.wav"
        kwargs = {"text": text, "language": self.language, "file_path": str(output_path)}
        if self.speaker_wav:
            kwargs["speaker_wav"] = str(Path(self.speaker_wav).expanduser().resolve())
        else:
            kwargs["speaker"] = self.speaker
        self.model.tts_to_file(**kwargs)
        if play:
            play_wav(output_path)
        return output_path

    @property
    def model(self):
        if self._tts is None:
            try:
                import torch
                from TTS.api import TTS
            except ImportError as exc:
                raise RuntimeError("XTTS dependencies are missing. Install them with: python -m pip install -r requirements.txt") from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tts = TTS(DEFAULT_MODEL).to(device)
        return self._tts


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
    return cleaned[:80] or "audio"


def play_wav(path: Path) -> None:
    if os.name != "nt":
        return

    import winsound

    with wave.open(str(path), "rb"):
        pass
    winsound.PlaySound(str(path), winsound.SND_FILENAME)
