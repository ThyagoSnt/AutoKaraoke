from __future__ import annotations
from pathlib import Path

from src.pipeline import AudioKaraokePipeline, PipelineConfig, PipelinePaths

from src.transcribe import TranscriptionConfig
from src.karaoke_generator import KaraokeConfig

def build_paths(song_name: str) -> PipelinePaths:
    input_file = Path("./database") / f"{song_name}.mp3"
    out_dir = Path("./processed_output")
    song_dir = out_dir / song_name

    vocal_wav = song_dir / "vocal.wav"
    vocal_srt = song_dir / "vocal.srt"
    instrumental_wav = song_dir / "instrumental.wav"
    output_video = song_dir / "karaoke.mp4"

    return PipelinePaths(
        input_file=input_file,
        out_dir=out_dir,
        song_dir=song_dir,
        vocal_wav=vocal_wav,
        vocal_srt=vocal_srt,
        instrumental_wav=instrumental_wav,
        output_video=output_video,
    )


if __name__ == "__main__":
    SONG_NAME = "Frank Ocean - Ivy - Blonded (youtube)"

    paths = build_paths(SONG_NAME)

    cfg = PipelineConfig(
        separator_device="auto",
        separator_model_name=None,
        separator_verbose=True,
        transcriber=TranscriptionConfig(
            device="cuda",
            compute_type="float16",
            model_size="small",
            language="en",
        ),
        karaoke=KaraokeConfig(
            width=1280,
            height=720,
            fps=30,
            font_scale=1.5,
            max_text_width_ratio=0.9,
            enable_word_highlight=True,
            enable_spectrogram_bg=True,
            enable_text_box=True,
            box_color=(0, 0, 0),
            box_alpha=0.45,
            box_pad_x=28,
            box_pad_y=18,
        ),
    )

    AudioKaraokePipeline(paths, cfg).run()
