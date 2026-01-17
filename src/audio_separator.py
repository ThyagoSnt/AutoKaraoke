#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List


class MusicSeparator:
    def __init__(self, device: str = "auto", model_name: Optional[str] = None, verbose: bool = True) -> None:
        self.device = device
        self.model_name = model_name
        self.verbose = verbose

    def separate(self, input_file: Path, out_dir: Path, cleanup: bool = True) -> Tuple[Path, Optional[Path]]:
        self._check_paths(input_file, out_dir)

        env = self._build_env()
        cmd = self._build_cmd(input_file, out_dir)

        self._log(">> Executing: " + " ".join(self._quote(c) for c in cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            self._log(proc.stdout)
            self._log(proc.stderr, to_stderr=True)
            raise SystemExit(proc.returncode)

        stems_dir = self._locate_stems_dir(input_file, out_dir)
        if stems_dir is None:
            self._log("[ERROR] Could not find 'vocals.wav' in Demucs output.", to_stderr=True)
            self._log(f"Search root: {out_dir}", to_stderr=True)
            raise SystemExit(2)

        final_dir = out_dir / input_file.stem
        final_dir.mkdir(parents=True, exist_ok=True)

        src_vocals = stems_dir / "vocals.wav"
        src_no_vocals = stems_dir / "no_vocals.wav"

        if not src_vocals.exists():
            self._log(f"[ERROR] Expected file not found: {src_vocals}", to_stderr=True)
            raise SystemExit(3)

        dst_vocals = final_dir / "vocal.wav"
        dst_instr = final_dir / "instrumental.wav"

        shutil.copy2(src_vocals, dst_vocals)
        if src_no_vocals.exists():
            shutil.copy2(src_no_vocals, dst_instr)
        else:
            dst_instr = None

        if cleanup:
            try:
                shutil.rmtree(stems_dir, ignore_errors=True)
                htd_dir = stems_dir.parent
                if htd_dir.exists() and not any(htd_dir.iterdir()):
                    htd_dir.rmdir()
            except Exception as e:
                self._log(f"[WARN] Cleanup skipped: {e}", to_stderr=True)

        self._log("\n=== Done! ===")
        self._log(f"Folder: {final_dir}")
        self._log(f"- vocal.wav        -> {dst_vocals}")
        if dst_instr is not None:
            self._log(f"- instrumental.wav -> {dst_instr}")

        return dst_vocals, dst_instr

    def _check_paths(self, input_file: Path, out_dir: Path) -> None:
        if not input_file.exists():
            self._log(f"[ERROR] Input file not found:\n  {input_file}", to_stderr=True)
            raise SystemExit(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(out_dir, os.W_OK):
            self._log(f"[ERROR] No write permission on:\n  {out_dir}", to_stderr=True)
            raise SystemExit(1)

    def _build_env(self) -> dict:
        env = os.environ.copy()
        env["TORCHAUDIO_USE_SOUNDFILE"] = "1"
        env["TORCHAUDIO_AUDIO_BACKEND"] = "soundfile"
        return env

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        return "cpu"

    def _build_cmd(self, input_file: Path, out_dir: Path) -> List[str]:
        device_str = self._resolve_device()
        cmd = [
            sys.executable, "-m", "demucs",
            "-d", device_str,
            "--two-stems", "vocals",
            "-o", str(out_dir),
            str(input_file),
        ]
        if self.model_name:
            cmd[4:4] = ["-n", self.model_name]
        return cmd

    def _locate_stems_dir(self, input_file: Path, out_dir: Path) -> Optional[Path]:
        expected = out_dir / "htdemucs" / input_file.stem
        if (expected / "vocals.wav").exists():
            return expected

        candidates = list(out_dir.rglob("vocals.wav"))
        if not candidates:
            return None
        newest = max(candidates, key=lambda p: p.stat().st_mtime).parent
        return newest

    def _quote(self, s: str) -> str:
        return f"'{s}'" if " " in s else s

    def _log(self, msg: str, to_stderr: bool = False) -> None:
        if not self.verbose:
            return
        (sys.stderr if to_stderr else sys.stdout).write(str(msg) + "\n")
