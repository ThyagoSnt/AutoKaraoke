from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from src.pipeline import AudioKaraokePipeline, PipelineConfig, PipelinePaths
from src.transcribe import TranscriptionConfig
from src.karaoke_generator import KaraokeConfig

app = FastAPI(title="Audio Karaoke API")


def build_paths(song_name: str, input_file: Path) -> PipelinePaths:
    out_dir = Path("./processed_output")
    song_dir = out_dir / song_name

    return PipelinePaths(
        input_file=input_file,
        out_dir=out_dir,
        song_dir=song_dir,
        vocal_wav=song_dir / "vocal.wav",
        vocal_srt=song_dir / "vocal.srt",
        instrumental_wav=song_dir / "instrumental.wav",
        output_video=song_dir / "karaoke.mp4",
    )


def build_pipeline_config() -> PipelineConfig:
    return PipelineConfig(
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


@app.post("/karaoke")
async def generate_karaoke(file: UploadFile = File(...)):
    if file.content_type not in ("audio/mpeg", "audio/mp3"):
        raise HTTPException(status_code=400, detail="Invalid audio type")

    song_id = uuid.uuid4().hex
    song_name = f"{Path(file.filename).stem}_{song_id}"

    input_dir = Path("./database")
    input_dir.mkdir(parents=True, exist_ok=True)

    input_path = input_dir / f"{song_name}.mp3"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    file.file.close()

    paths = build_paths(song_name, input_path)
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    paths.song_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_pipeline_config()

    try:
        AudioKaraokePipeline(paths, cfg).run()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse(
        {
            "status": "success",
            "song_name": song_name,
            "output_video": str(paths.output_video),
        }
    )


@app.get("/health")
def health():
    return {"status": "ok"}
