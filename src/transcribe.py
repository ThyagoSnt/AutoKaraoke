from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from faster_whisper import WhisperModel


PathLike = Union[str, Path]


@dataclass
class TranscriptionConfig:
    device: str = "cuda"
    compute_type: str = "float16"
    model_size: str = "small"
    language: Optional[str] = None
    vad_filter: bool = True
    vad_parameters: Optional[Dict[str, Any]] = None
    task: str = "transcribe"
    word_timestamps: bool = True


class WhisperSRTTranscriber:
    def __init__(self, config: Optional[TranscriptionConfig] = None) -> None:
        self.cfg = config or TranscriptionConfig()
        self._model: Optional[WhisperModel] = None

    def transcribe_to_srt(self, in_audio: PathLike, out_srt: PathLike) -> Tuple[Path, Path]:
        in_audio_path = str(Path(in_audio).resolve())
        out_srt_path = Path(out_srt)
        out_srt_path.parent.mkdir(parents=True, exist_ok=True)

        model = self._get_model()

        segments, _ = model.transcribe(
            in_audio_path,
            vad_filter=self.cfg.vad_filter,
            vad_parameters=self.cfg.vad_parameters or {"min_silence_duration_ms": 500},
            language=self.cfg.language,
            word_timestamps=self.cfg.word_timestamps,
            task=self.cfg.task,
        )

        words_payload: List[Dict[str, Any]] = []
        with out_srt_path.open("w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                start = float(seg.start)
                end = float(seg.end)
                text = (seg.text or "").strip()

                f.write(f"{i}\n{self._ts(start)} --> {self._ts(end)}\n{text}\n\n")

                words: List[Dict[str, Any]] = []
                seg_words = getattr(seg, "words", None)
                if seg_words:
                    for w in seg_words:
                        words.append(
                            {
                                "start": float(w.start),
                                "end": float(w.end),
                                "word": (w.word or "").strip(),
                            }
                        )

                words_payload.append(
                    {
                        "start": start,
                        "end": end,
                        "text": text,
                        "words": words,
                    }
                )

        out_words_json = out_srt_path.with_suffix(".words.json")
        with out_words_json.open("w", encoding="utf-8") as jf:
            json.dump(words_payload, jf, ensure_ascii=False, indent=2)

        return out_srt_path, out_words_json

    def _get_model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self.cfg.model_size,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
            )
        return self._model

    @staticmethod
    def _ts(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = int(t % 60)
        ms = int((t % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_to_srt(
    in_audio: PathLike,
    out_srt: PathLike,
    device: str = "cuda",
    compute_type: str = "float16",
    model_size: str = "small",
    language: Optional[str] = None,
) -> Tuple[Path, Path]:
    cfg = TranscriptionConfig(
        device=device,
        compute_type=compute_type,
        model_size=model_size,
        language=language,
    )
    return WhisperSRTTranscriber(cfg).transcribe_to_srt(in_audio, out_srt)
