from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.audio_separator import MusicSeparator
from src.transcribe import TranscriptionConfig, WhisperSRTTranscriber
from src.karaoke_generator import KaraokeConfig, KaraokeVideoGenerator


@dataclass
class PipelinePaths:
    input_file: Path
    out_dir: Path
    song_dir: Path
    vocal_wav: Path
    vocal_srt: Path
    instrumental_wav: Path
    output_video: Path


@dataclass
class PipelineConfig:
    separator_device: str = "auto"
    separator_model_name: Optional[str] = None
    separator_verbose: bool = True

    transcriber: TranscriptionConfig = field(
        default_factory=lambda: TranscriptionConfig(
            device="cuda",
            compute_type="float16",
            model_size="small",
            language="en",
        )
    )

    karaoke: KaraokeConfig = field(default_factory=KaraokeConfig)


class AudioKaraokePipeline:
    def __init__(self, paths: PipelinePaths, config: Optional[PipelineConfig] = None) -> None:
        self.paths = paths
        self.cfg = config or PipelineConfig()

        self.separator = MusicSeparator(
            device=self.cfg.separator_device,
            model_name=self.cfg.separator_model_name,
            verbose=self.cfg.separator_verbose,
        )
        self.transcriber = WhisperSRTTranscriber(self.cfg.transcriber)
        self.karaoke = KaraokeVideoGenerator(self.cfg.karaoke)

    def run(self) -> None:
        print("\n=== Starting audio pipeline ===")

        start_sep = time.time()
        self.separator.separate(input_file=self.paths.input_file, out_dir=self.paths.out_dir)
        end_sep = time.time()
        print(f"\n[Done] Separation completed in {end_sep - start_sep:.2f} seconds")

        start_trs = time.time()
        self.transcriber.transcribe_to_srt(self.paths.vocal_wav, self.paths.vocal_srt)
        end_trs = time.time()
        print(f"[Done] Transcription completed in {end_trs - start_trs:.2f} seconds")

        start_vid = time.time()
        self.karaoke.generate(self.paths.instrumental_wav, self.paths.vocal_srt, self.paths.output_video)
        end_vid = time.time()
        print(f"[Done] Karaoke video created in {end_vid - start_vid:.2f} seconds")

        total_time = end_vid - start_sep
        print("\n=== Pipeline Summary ===")
        print(f"Separation time   : {end_sep - start_sep:.2f} seconds")
        print(f"Transcription time: {end_trs - start_trs:.2f} seconds")
        print(f"Video generation  : {end_vid - start_vid:.2f} seconds")
        print(f"Total runtime     : {total_time:.2f} seconds")
        print("=========================\n")

        if self.paths.output_video.exists():
            print(f"Final karaoke video saved at:\n  {self.paths.output_video.resolve()}")
        else:
            print("Something went wrong: video file not found.")
