from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np
import srt
from moviepy import AudioFileClip, VideoFileClip
from pydub import AudioSegment
from tqdm import tqdm


@dataclass
class KaraokeConfig:
    width: int = 1280
    height: int = 720
    fps: int = 30
    font_scale: float = 1.5
    max_text_width_ratio: float = 0.9

    enable_word_highlight: bool = True
    enable_spectrogram_bg: bool = True

    enable_text_box: bool = True
    box_color: Tuple[int, int, int] = (0, 0, 0)
    box_alpha: float = 0.45
    box_pad_x: int = 28
    box_pad_y: int = 18

    outline_thickness: int = 3
    outline_extra: int = 3
    y_anchor: int = 150


class KaraokeVideoGenerator:
    def __init__(self, config: Optional[KaraokeConfig] = None) -> None:
        self.cfg = config or KaraokeConfig()
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.color_white = (255, 255, 255)
        self.color_grey = (180, 180, 180)
        self.color_yellow = (0, 255, 255)

    def generate(self, instrumental_path: str, srt_path: str, output_path: str) -> None:
        instrumental_path_p = Path(instrumental_path)
        srt_path_p = Path(srt_path)
        output_path_p = Path(output_path)
        output_path_p.parent.mkdir(parents=True, exist_ok=True)

        duration = self._audio_duration_seconds(instrumental_path_p)
        srt_segments = self._load_srt_segments(srt_path_p)
        words_segments = self._load_words_segments(srt_path_p)

        temp_video = output_path_p.parent / "_temp_video.mp4"

        self._render_video_frames(
            instrumental_path=instrumental_path_p,
            duration=duration,
            srt_segments=srt_segments,
            words_segments=words_segments,
            temp_video_path=temp_video,
        )

        self._mux_audio_into_video(
            temp_video_path=temp_video,
            instrumental_path=instrumental_path_p,
            output_path=output_path_p,
        )

        temp_video.unlink(missing_ok=True)

    def _audio_duration_seconds(self, instrumental_path: Path) -> float:
        audio = AudioSegment.from_file(instrumental_path)
        return len(audio) / 1000.0

    def _load_srt_segments(self, srt_path: Path) -> List[srt.Subtitle]:
        with srt_path.open("r", encoding="utf-8") as f:
            return list(srt.parse(f.read()))

    def _load_words_segments(self, srt_path: Path) -> Optional[List[Dict[str, Any]]]:
        if not self.cfg.enable_word_highlight:
            return None

        words_json_path = srt_path.with_suffix(".words.json")
        if not words_json_path.exists():
            return None

        return json.loads(words_json_path.read_text(encoding="utf-8"))

    def _build_spectrogram_background(self, wav_path: Path) -> np.ndarray:
        y, sr = librosa.load(str(wav_path), sr=None, mono=True)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        S_norm = cv2.normalize(S_db, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        spec = cv2.resize(
            S_norm,
            (max(self.cfg.width * 2, S_norm.shape[1]), self.cfg.height),
            interpolation=cv2.INTER_LINEAR,
        )
        return cv2.applyColorMap(spec, cv2.COLORMAP_TURBO)

    def _render_video_frames(
        self,
        instrumental_path: Path,
        duration: float,
        srt_segments: List[srt.Subtitle],
        words_segments: Optional[List[Dict[str, Any]]],
        temp_video_path: Path,
    ) -> None:
        cfg = self.cfg

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(temp_video_path), fourcc, cfg.fps, (cfg.width, cfg.height))

        if cfg.enable_spectrogram_bg:
            spec_img = self._build_spectrogram_background(instrumental_path)
            spec_w = spec_img.shape[1]
        else:
            spec_img, spec_w = None, None

        total_frames = int(duration * cfg.fps)

        for frame_idx in tqdm(range(total_frames), desc="Rendering frames", ncols=80):
            t = frame_idx / cfg.fps
            frame = self._make_background_frame(spec_img, spec_w, t, duration)

            if words_segments:
                self._draw_word_aware_captions(frame, t, duration, srt_segments, words_segments)
            else:
                self._draw_classic_srt_captions(frame, t, srt_segments)

            out.write(frame)

        out.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def _make_background_frame(
        self,
        spec_img: Optional[np.ndarray],
        spec_w: Optional[int],
        t: float,
        duration: float,
    ) -> np.ndarray:
        cfg = self.cfg

        if spec_img is None or spec_w is None:
            return np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

        x0 = int((t / max(duration, 1e-9)) * max(1, (spec_w - cfg.width)))
        bg = spec_img[:, x0 : x0 + cfg.width]

        if bg.shape[1] < cfg.width:
            pad = np.zeros((cfg.height, cfg.width - bg.shape[1], 3), dtype=np.uint8)
            bg = np.concatenate([bg, pad], axis=1)

        return cv2.convertScaleAbs(bg, alpha=0.90, beta=0)

    def _draw_word_aware_captions(
        self,
        frame: np.ndarray,
        t: float,
        duration: float,
        srt_segments: List[srt.Subtitle],
        words_segments: List[Dict[str, Any]],
    ) -> None:
        cfg = self.cfg

        seg = next((s for s in words_segments if s["start"] <= t <= s["end"]), None)
        if not seg:
            self._draw_fallback_active_srt(frame, t, srt_segments)
            return

        tokens, starts, ends = self._extract_words(seg)
        if not tokens:
            self._draw_fallback_active_srt(frame, t, srt_segments)
            return

        max_width = int(cfg.width * cfg.max_text_width_ratio)
        lines_tokens = self._wrap_words_to_lines(tokens, max_width)

        th_base, line_gap, total_text_height = self._measure_text_block(len(lines_tokens))
        y0 = cfg.height - cfg.y_anchor - total_text_height // 2

        idx = 0
        for li, line_tokens in enumerate(lines_tokens):
            line_text = " ".join(line_tokens)
            (tw, th), _ = cv2.getTextSize(line_text, self.font, cfg.font_scale, cfg.outline_thickness)
            x_start = (cfg.width - tw) // 2
            y = y0 + li * (th + line_gap)

            if cfg.enable_text_box:
                self._draw_translucent_rect(
                    frame,
                    x_start - cfg.box_pad_x,
                    y - th - cfg.box_pad_y,
                    tw + 2 * cfg.box_pad_x,
                    th + 2 * cfg.box_pad_y,
                    color=cfg.box_color,
                    alpha=cfg.box_alpha,
                )

            x_cursor = x_start
            for wi, tok in enumerate(line_tokens):
                if idx >= len(starts) or idx >= len(ends):
                    col = self.color_white
                else:
                    start_i = starts[idx]
                    end_i = ends[idx]
                    if end_i < t - 1e-3:
                        col = self.color_grey
                    elif start_i <= t <= end_i:
                        col = self.color_yellow
                    else:
                        col = self.color_white

                draw_tok = tok if wi == 0 else " " + tok
                (w_tok, _), _ = cv2.getTextSize(draw_tok, self.font, cfg.font_scale, cfg.outline_thickness)
                self._draw_text_with_outline(frame, draw_tok, (x_cursor, y), col)
                x_cursor += w_tok
                idx += 1

    def _draw_classic_srt_captions(self, frame: np.ndarray, t: float, srt_segments: List[srt.Subtitle]) -> None:
        cfg = self.cfg

        active = next(
            (sub for sub in srt_segments if sub.start.total_seconds() <= t <= sub.end.total_seconds()),
            None,
        )
        if not active:
            return

        text = active.content.strip().replace("\n", " ")
        max_width = int(cfg.width * cfg.max_text_width_ratio)
        lines = self._wrap_text_to_lines(text, max_width)

        th_base, line_gap, total_text_height = self._measure_text_block(len(lines))
        y0 = cfg.height - cfg.y_anchor - total_text_height // 2

        for i, line in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(line, self.font, cfg.font_scale, cfg.outline_thickness)
            x = (cfg.width - tw) // 2
            y = y0 + i * (th + line_gap)

            if cfg.enable_text_box:
                self._draw_translucent_rect(
                    frame,
                    x - cfg.box_pad_x,
                    y - th - cfg.box_pad_y,
                    tw + 2 * cfg.box_pad_x,
                    th + 2 * cfg.box_pad_y,
                    color=cfg.box_color,
                    alpha=cfg.box_alpha,
                )

            self._draw_text_with_outline(frame, line, (x, y), self.color_white)

    def _draw_fallback_active_srt(self, frame: np.ndarray, t: float, srt_segments: List[srt.Subtitle]) -> None:
        cfg = self.cfg

        active = next(
            (sub for sub in srt_segments if sub.start.total_seconds() <= t <= sub.end.total_seconds()),
            None,
        )
        if not active:
            return

        text = active.content.strip().replace("\n", " ")
        (tw, th), _ = cv2.getTextSize(text, self.font, cfg.font_scale, cfg.outline_thickness)
        x = (cfg.width - tw) // 2
        y = cfg.height - cfg.y_anchor

        if cfg.enable_text_box:
            self._draw_translucent_rect(
                frame,
                x - cfg.box_pad_x,
                y - th - cfg.box_pad_y,
                tw + 2 * cfg.box_pad_x,
                th + 2 * cfg.box_pad_y,
                color=cfg.box_color,
                alpha=cfg.box_alpha,
            )

        self._draw_text_with_outline(frame, text, (x, y), self.color_white)

    def _extract_words(self, seg: Dict[str, Any]) -> Tuple[List[str], List[float], List[float]]:
        words = [w for w in seg.get("words", []) if w.get("word")]
        tokens = [w["word"] for w in words]
        starts = [float(w["start"]) for w in words]
        ends = [float(w["end"]) for w in words]
        return tokens, starts, ends

    def _measure_text_block(self, lines_count: int) -> Tuple[int, int, int]:
        cfg = self.cfg
        (_, th_base), _ = cv2.getTextSize("Ag", self.font, cfg.font_scale, cfg.outline_thickness)
        line_gap = int(th_base * 0.6)
        total_text_height = lines_count * th_base + max(0, (lines_count - 1)) * line_gap
        return th_base, line_gap, total_text_height

    def _wrap_words_to_lines(self, words_list: List[str], max_width: int) -> List[List[str]]:
        cfg = self.cfg
        lines: List[List[str]] = []
        current_line: List[str] = []
        current_text = ""

        for w in words_list:
            test_text = (current_text + " " + w).strip() if current_text else w
            (tw, _), _ = cv2.getTextSize(test_text, self.font, cfg.font_scale, cfg.outline_thickness)
            if tw > max_width and current_line:
                lines.append(current_line)
                current_line, current_text = [w], w
            else:
                current_line.append(w)
                current_text = test_text

        if current_line:
            lines.append(current_line)
        return lines

    def _wrap_text_to_lines(self, text: str, max_width: int) -> List[str]:
        cfg = self.cfg
        words = text.split(" ")
        lines: List[str] = []
        current = ""

        for w in words:
            test = (current + " " + w).strip() if current else w
            (tw, _), _ = cv2.getTextSize(test, self.font, cfg.font_scale, cfg.outline_thickness)
            if tw > max_width and current:
                lines.append(current)
                current = w
            else:
                current = test

        if current:
            lines.append(current)
        return lines

    def _draw_text_with_outline(
        self,
        img: np.ndarray,
        text: str,
        org: Tuple[int, int],
        color: Tuple[int, int, int],
    ) -> None:
        cfg = self.cfg
        cv2.putText(
            img,
            text,
            org,
            self.font,
            cfg.font_scale,
            (0, 0, 0),
            cfg.outline_thickness + cfg.outline_extra,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            text,
            org,
            self.font,
            cfg.font_scale,
            color,
            cfg.outline_thickness,
            cv2.LINE_AA,
        )

    def _draw_translucent_rect(
        self,
        img: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        color: Tuple[int, int, int],
        alpha: float,
    ) -> None:
        x = max(0, x)
        y = max(0, y)
        x2 = min(img.shape[1], x + w)
        y2 = min(img.shape[0], y + h)
        if x2 <= x or y2 <= y:
            return

        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x2, y2), color, -1)
        cv2.addWeighted(overlay, float(alpha), img, 1.0 - float(alpha), 0, img)

    def _mux_audio_into_video(self, temp_video_path: Path, instrumental_path: Path, output_path: Path) -> None:
        video = VideoFileClip(str(temp_video_path))
        audio_clip = AudioFileClip(str(instrumental_path))
        final = video.with_audio(audio_clip)
        final.write_videofile(
            str(output_path),
            codec="libx264",
            audio_codec="aac",
        )

        try:
            final.close()
        except Exception:
            pass
        try:
            video.close()
        except Exception:
            pass
        try:
            audio_clip.close()
        except Exception:
            pass


def generate_karaoke_video(instrumental_path: str, srt_path: str, output_path: str, **kwargs: Any) -> None:
    cfg = KaraokeConfig(**kwargs)
    KaraokeVideoGenerator(cfg).generate(instrumental_path, srt_path, output_path)
