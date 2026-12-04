#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LightCraft_Engine.py — LightCraft Engine v🜍🜔☿2.2
Status: release candidate
Hermetic alchemy: Sulfur 🜍, Salt 🜔, Mercury ☿.

Integrity & Protocol Enforcement update. Retains the MoviePy/Pillow resize shim.
Adds strict submode validation, unmetered middle, seven-second bookends,
preflight and encoded-media checks, SHA-256 manifest and verification.
External photosensitivity assessment remains separate; no safety certification.

PHOTOSENSITIVE SEIZURE WARNING: flashing lights and moving high-contrast
patterns can trigger seizures, even without a previous diagnosis. Hard strobe
is hazardous, opt-in, and requires an explicit terminal confirmation each run.
Safety mode rate-limits all visual targets to 2 per second with eased blends;
hard strobe alone bypasses this after confirmation. This is a conservative
WCAG 2.3.1-inspired mitigation, NOT a guarantee of safety or certification.
Analyze the encoded output with a flash/pattern analyzer before sharing.
Stop viewing if uncomfortable. Breath cues are optional artistic pacing:
never force an exhale or hold, and return to comfortable breathing if dizzy.
Gamma / entrain / metaphysical labels describe artistic intent, not proven
EEG entrainment, energy transduction, or medical treatment.

TIMELINE (all markers use source-audio seconds, NOT title-card seconds):
- A 7-second silent title precedes the audio; a 7-second end card follows.
- Opening: 10 REAL seconds exhale, 4 BPM beats hold, then EXACTLY FOUR
  stanzas of inhale 4 / hold 4 / exhale 4 / hold 4 BPM beats. No timing jitter.
- --way-open-end-time / --lyrics-start anchors the END of the fourth stanza.
  Omit it to begin the complete Opening at source time zero.
- --way-close-time / --lyrics-end anchors the START of the once-only 16-second
  closing (4s in, 4s hold, 6s out, 2s pause), never a repeating cycle.
- Before opening / between opening and closing / after closing: unmetered.
  No middle breathing cycle; opening and closing remain unchanged.
  Non-seven-second cards are permitted only with both ceremonies disabled.
- A short song/test gets a silent visual tail so breathing is NEVER truncated;
  --duration-limit bounds audio loading, not the cards or complete ceremony.
  Use --no-opening --no-closing for short technical render tests.
- BPM is a global detected tempo, with --bpm or an interactive override; this
  does not claim tempo-map / rubato tracking. Marks need not be on detected beats.
- Preview timestamps address the ceremony/source timeline, not the cards.

Examples:
    python3 'LightCraft_Engine.py' interactive
    python3 'LightCraft_Engine.py' render --audio song.wav --bpm 120 \
        --lyrics-start 90 --lyrics-end 260 --title 'LightCraft' --intention 'Opening The Way'
    python3 'LightCraft_Engine.py' render --duration-limit 2 \
        --no-opening --no-closing --card-duration 0 --resolution test

Lineage baked in:
- v6.0 stability:
  - validates SVGs at startup
  - excludes broken/incompatible SVGs instead of crashing
  - uses all compatible SVGs in ~/Projects/LightCraft/geometry
  - multi-layer SVG compositing
  - profiles
  - trance mode and sub-trance modes
  - structured CLI with diagnose / list / preview / render / interactive
- v6.1 GPU branch:
  - defaults to GPU video encoding when a suitable NVIDIA GPU + NVENC are present
  - checks NVIDIA GPU memory before choosing GPU encoding
  - NVIDIA FFmpeg/NVENC encoding with libx264 fallback
- Ascension Mode:
  - gamma burst at detected peaks in audio level
  - parallax tunnel front/back layers
  - pseudo-3D Voronoi sacred tiling tunnel
  - harmonic radial tilt from Tonnetz centroid
  - subharmonic frame skipping / EEG-style detail gating
- Added in this merge:
  - orbital glyph trails
  - radial breathing vignette
  - chromatic aberration shimmer
  - preview PNG mode
  - safer defaults: hard strobe is off unless explicitly enabled

Requires Python 3.10+; MoviePy 1.0.3 (not 2.x); system FFmpeg and FFprobe for render verification.

Install on Ubuntu/Kubuntu:
    sudo apt update
    sudo apt install -y python3 python3-venv python3-pip ffmpeg libcairo2 libpango-1.0-0 libpangocairo-1.0-0

Recommended project setup:
    mkdir -p ~/Projects/LightCraft/geometry ~/Projects/LightCraft/renders
    cd ~/Projects/LightCraft
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install numpy pillow cairosvg "moviepy==1.0.3" librosa soundfile

Optional, only if you want lyric/structure analysis later:
    pip install openai-whisper torch

First tests:
    python3 LightCraft_Engine.py diagnose
    python3 LightCraft_Engine.py preview --resolution test --output preview.png
    python3 LightCraft_Engine.py render --audio /path/to/song.wav --resolution test --duration-limit 20

Full render:
    python3 LightCraft_Engine.py render --audio /path/to/song.wav --output ~/Projects/LightCraft/renders/output.mp4 --resolution hd
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import tempfile
import uuid
from datetime import datetime, timezone
from fractions import Fraction
from dataclasses import asdict
import json
import math
import os
import re
from collections import OrderedDict
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import PIL.Image
if not hasattr(PIL.Image, "ANTIALIAS"):
    PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS

# --------------------------------------------------
# Dependency checks
# --------------------------------------------------

try:
    from moviepy.editor import AudioFileClip, VideoClip, CompositeAudioClip
    HAS_MOVIEPY = True
except Exception as e:
    HAS_MOVIEPY = False
    MOVIEPY_ERROR = e
    print(f"[WARN] MoviePy not available ({e})")

try:
    import librosa
    HAS_LIBROSA = True
except Exception as e:
    HAS_LIBROSA = False
    LIBROSA_ERROR = e
    print(f"[WARN] Librosa not available ({e})")

try:
    import cairosvg
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    HAS_SVG = True
except Exception as e:
    HAS_SVG = False
    SVG_ERROR = e
    print(f"[ERROR] SVG stack missing ({e})")

try:
    import whisper as _whisper
    if hasattr(_whisper, "load_model"):
        whisper = _whisper
        HAS_WHISPER = True
    else:
        raise ImportError("Installed 'whisper' is not openai-whisper; missing load_model.")
except Exception as e:
    HAS_WHISPER = False
    WHISPER_ERROR = e

try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False


# --------------------------------------------------
# Paths / constants
# --------------------------------------------------

APP_NAME = "LightCraft Engine"
APP_VERSION_NUMBER = "2.2"
APP_VERSION = f"🜍🜔☿{APP_VERSION_NUMBER}"
APP_STATUS = "release candidate"
CARD_DURATION_S = 7.0
MANIFEST_SCHEMA_VERSION = 1
ENGINE_RULESET = "LightCraft-engine-rules-2.2"
SEIZURE_WARNING = (
    "[SEIZURE WARNING] Flashing lights / high-contrast patterns can trigger seizures. "
    "Safety mode reduces temporal changes, but cannot guarantee safety. "
    "Hard strobe is especially hazardous. Stop viewing if uncomfortable."
)
SAFE_TARGET_HZ = 2.0  # strictly less than 3; all non-strobe visual changes share this clock


BASE_DIR = Path(os.path.expanduser("~/Projects/LightCraft"))
GEOMETRY_DIR = BASE_DIR / "geometry"
OUTPUT_DIR = BASE_DIR / "renders"

SACRED_NUMBER = 7
ASTRO_CYCLES = 12
RENDER_FPS = 30
MOCK_DURATION_S = 30.0

# This is the minimum GPU memory check for choosing NVENC automatically.
# Encoding alone does not require huge VRAM, but this keeps weak/broken cards from being chosen blindly.
DEFAULT_MIN_VRAM_MB = 2048

ZODIAC_ARCHETYPES: List[Dict[str, Any]] = [
    {"sign": "Aries",       "color": (200,  50,  50)},
    {"sign": "Taurus",      "color": ( 50, 150,  50)},
    {"sign": "Gemini",      "color": (150, 150, 200)},
    {"sign": "Cancer",      "color": (100, 150, 200)},
    {"sign": "Leo",         "color": (255, 160,   0)},
    {"sign": "Virgo",       "color": (100, 100, 100)},
    {"sign": "Libra",       "color": (200, 100, 200)},
    {"sign": "Scorpio",     "color": ( 80,   0, 120)},
    {"sign": "Sagittarius", "color": (180,  80,   0)},
    {"sign": "Capricorn",   "color": ( 50,  50,  80)},
    {"sign": "Aquarius",    "color": (  0, 150, 200)},
    {"sign": "Pisces",      "color": (100, 100, 255)},
]

RESOLUTIONS: Dict[str, Tuple[int, int, str]] = {
    "test":     (960, 540, "16:9 test"),
    "hd":       (1920, 1080, "16:9 HD"),
    "4k":       (3840, 2160, "16:9 4K"),
    "vertical": (1080, 1920, "9:16 vertical"),
    "square":   (1080, 1080, "1:1 square"),
}

PROFILE_SETTINGS: Dict[str, Dict[str, Any]] = {'soft': {'echo_alpha': 0.1,
          'spiral_strength': 0.2,
          'tunnel_strength': 0.18,
          'veil_strength': 0.08,
          'parallax_strength': 0.12,
          'voronoi_strength': 0.1,
          'chromatic_strength': 0.1,
          'orbital_strength': 0.18,
          'gamma_strength': 0.25,
          'geometry_layers': 2},
 'ritual': {'echo_alpha': 0.15,
            'spiral_strength': 0.45,
            'tunnel_strength': 0.35,
            'veil_strength': 0.14,
            'parallax_strength': 0.25,
            'voronoi_strength': 0.18,
            'chromatic_strength': 0.16,
            'orbital_strength': 0.38,
            'gamma_strength': 0.38,
            'geometry_layers': 3},
 'trance': {'echo_alpha': 0.2,
            'spiral_strength': 0.6,
            'tunnel_strength': 0.5,
            'veil_strength': 0.18,
            'parallax_strength': 0.38,
            'voronoi_strength': 0.24,
            'chromatic_strength': 0.25,
            'orbital_strength': 0.48,
            'gamma_strength': 0.5,
            'geometry_layers': 3},
 'deep_trance': {'echo_alpha': 0.26,
                 'spiral_strength': 0.78,
                 'tunnel_strength': 0.68,
                 'veil_strength': 0.22,
                 'parallax_strength': 0.5,
                 'voronoi_strength': 0.32,
                 'chromatic_strength': 0.36,
                 'orbital_strength': 0.58,
                 'gamma_strength': 0.7,
                 'geometry_layers': 4},
 'oracle': {'echo_alpha': 0.18,
            'spiral_strength': 0.35,
            'tunnel_strength': 0.25,
            'veil_strength': 0.28,
            'parallax_strength': 0.22,
            'voronoi_strength': 0.2,
            'chromatic_strength': 0.18,
            'orbital_strength': 0.7,
            'gamma_strength': 0.42,
            'geometry_layers': 3},
 'ascension': {'echo_alpha': 0.3,
               'spiral_strength': 0.88,
               'tunnel_strength': 0.8,
               'veil_strength': 0.24,
               'parallax_strength': 0.7,
               'voronoi_strength': 0.44,
               'chromatic_strength': 0.5,
               'orbital_strength': 0.82,
               'gamma_strength': 0.85,
               'geometry_layers': 5}}

PROFILES = ("ritual", "trance", "deep_trance", "oracle", "soft", "ascension")

SUBTRANCE_MODES = (
    "breath",
    "spiral",
    "tunnel",
    "veil",
    "echo",
    "gamma",
    "parallax",
    "voronoi3d",
    "harmonic_tilt",
    "subharmonic",
    "chromatic",
    "orbital",
)

ALL_SUBMODES = set(SUBTRANCE_MODES)


# --------------------------------------------------
# Compatibility helpers
# --------------------------------------------------

def _resample_lanczos() -> Any:
    return getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)

def _resample_bicubic() -> Any:
    return getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)

def _resample_bilinear() -> Any:
    return getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)


# --------------------------------------------------
# Dataclasses
# --------------------------------------------------

@dataclass
class TranceConfig:
    profile: str = "deep_trance"
    submodes: set[str] = field(default_factory=lambda: set(ALL_SUBMODES))

    echo_decay: float = 0.84
    echo_alpha: float = 0.22

    spiral_strength: float = 0.65
    tunnel_strength: float = 0.55
    veil_strength: float = 0.18
    parallax_strength: float = 0.45
    voronoi_strength: float = 0.25
    chromatic_strength: float = 0.35
    orbital_strength: float = 0.50
    gamma_strength: float = 0.65

    geometry_layers: int = 3
    hard_strobe: bool = False
    safety_limit: bool = True
    seed: int = 42

    @staticmethod
    def for_profile(profile: str, svg_count: int, submodes: set[str], seed: int = 42, hard_strobe: bool = False) -> "TranceConfig":
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        if set(submodes) - ALL_SUBMODES:
            raise ValueError("Unknown submode in profile configuration.")

        cfg = TranceConfig(profile=profile, submodes=set(submodes), seed=seed, hard_strobe=hard_strobe)
        safe_svg_count = max(1, svg_count)

        values = dict(PROFILE_SETTINGS[profile])
        values["geometry_layers"] = min(values["geometry_layers"], safe_svg_count)
        for key, value in values.items():
            setattr(cfg, key, value)

        return cfg


@dataclass
class AudioState:
    data: np.ndarray
    sample_rate: int
    duration_s: float
    source_path: Optional[Path]
    real_audio: bool


@dataclass
class FrameParams:
    time_s: float
    intensity: float
    pulse: float
    harmonic_stability: float
    harmonic_flux: float
    harmonic_tilt: float
    layers: int
    astro_phase: float
    section: str
    section_energy: float
    gamma: float


@dataclass
class RenderJob:
    audio_path: Optional[Path]
    output_path: Path
    geometry_dir: Path
    width: int
    height: int
    fps: int = RENDER_FPS
    profile: str = "deep_trance"
    submodes: set[str] = field(default_factory=lambda: set(ALL_SUBMODES))
    trance_mode: bool = True
    hard_strobe: bool = False
    seed: int = 42
    duration_limit: Optional[float] = None
    keep_audio: bool = True
    prefer_hevc: bool = False
    force_cpu_encode: bool = False
    force_gpu_encode: bool = False
    min_vram_mb: int = DEFAULT_MIN_VRAM_MB
    enable_lyrics: bool = False
    safety_limit: bool = True
    hard_strobe_confirmed: bool = False
    bpm: Optional[float] = None
    way_open_end_time: Optional[float] = None
    way_close_time: Optional[float] = None
    opening_enabled: bool = True
    closing_enabled: bool = True
    project_title: str = "LightCraft"
    intention: str = ""
    credit: str = ""
    card_duration: float = CARD_DURATION_S
    interactive_breath: bool = False
    profile_json: Optional[Path] = None


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def log(message: str) -> None:
    print(message, flush=True)


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expanduser(str(value))).resolve()


def ensure_graphics_stack() -> None:
    if not HAS_SVG:
        log(f"[ERROR] Required SVG graphics stack missing: {SVG_ERROR}")
        log("Install with:")
        log("  pip install pillow cairosvg")
        raise SystemExit(1)


def ensure_moviepy() -> None:
    if not HAS_MOVIEPY:
        log(f"[ERROR] MoviePy missing: {MOVIEPY_ERROR}")
        log("Install with:")
        log('  pip install "moviepy==1.0.3"')
        raise SystemExit(1)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ease_in_out_sine(x: float) -> float:
    x = clamp01(x)
    return (1.0 - math.cos(math.pi * x)) / 2.0


def interpolate_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], blend: float) -> Tuple[int, int, int]:
    blend = clamp01(blend)
    return (
        int(c1[0] + (c2[0] - c1[0]) * blend),
        int(c1[1] + (c2[1] - c1[1]) * blend),
        int(c1[2] + (c2[2] - c1[2]) * blend),
    )


def section_energy(section: str) -> float:
    return {
        "INTRO": 0.45,
        "VERSE": 0.65,
        "BODY": 0.72,
        "CHORUS": 1.0,
        "PEAK": 1.0,
        "OUTRO": 0.35,
        "NONE": 0.55,
    }.get(section, 0.55)


def parse_submodes(raw: Optional[str]) -> set[str]:
    """Default all only when omitted; an explicit invalid selection never expands."""
    if raw is None:
        return set(ALL_SUBMODES)
    keys = [item.strip().lower().replace("-", "_").replace(" ", "_")
            for item in raw.split(",")]
    if keys in (["all"], ["*"]):
        return set(ALL_SUBMODES)
    if keys == ["none"]:
        return set()
    invalid = [key or "(empty)" for key in keys if key not in ALL_SUBMODES]
    if invalid:
        raise ValueError(f"Invalid submode selection: {', '.join(invalid)}. "
                         "Use 'all', 'none', or a comma-separated list of known modes.")
    return set(keys)


def zodiac_color(astro_phase: float, t: float, trance_mode: bool) -> Tuple[int, int, int]:
    if trance_mode:
        macro_shift = math.sin(t * 0.005) * 0.50
        astro_phase = (astro_phase + macro_shift) % ASTRO_CYCLES

    i1 = int(astro_phase) % ASTRO_CYCLES
    i2 = (i1 + 1) % ASTRO_CYCLES
    c1 = ZODIAC_ARCHETYPES[i1]["color"]
    c2 = ZODIAC_ARCHETYPES[i2]["color"]
    return interpolate_color(c1, c2, astro_phase - int(astro_phase))


# --------------------------------------------------
# FFmpeg / GPU / NVENC helpers
# --------------------------------------------------

def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def ffmpeg_supports_encoder(encoder_name: str) -> bool:
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        return False

    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return encoder_name in text
    except Exception:
        return False


def nvidia_gpu_report() -> List[Dict[str, Any]]:
    """
    Returns a list of NVIDIA GPUs reported by nvidia-smi.
    Empty list means no usable report.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []

    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return []

        rows = []
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            name = parts[0]
            try:
                mem = int(float(parts[1]))
            except ValueError:
                mem = 0
            rows.append({"name": name, "memory_total_mb": mem})
        return rows
    except Exception:
        return []


def choose_encoder(
    prefer_hevc: bool = False,
    force_cpu: bool = False,
    force_gpu: bool = False,
    min_vram_mb: int = DEFAULT_MIN_VRAM_MB,
) -> Tuple[str, List[str], str]:
    """
    Returns: codec, ffmpeg_params, human-readable label.

    GPU here means FFmpeg/NVENC video encoding, not GPU frame compositing.
    """
    if force_cpu:
        return "libx264", ["-pix_fmt", "yuv420p"], "CPU libx264 (forced)"

    report = nvidia_gpu_report()
    best_gpu = max((g.get("memory_total_mb", 0) for g in report), default=0)
    gpu_ok = best_gpu >= int(min_vram_mb)

    if force_gpu:
        gpu_ok = True

    if gpu_ok and prefer_hevc and ffmpeg_supports_encoder("hevc_nvenc"):
        return (
            "hevc_nvenc",
            ["-preset", "p5", "-rc", "vbr", "-cq", "23", "-pix_fmt", "yuv420p"],
            "GPU HEVC/H.265 NVENC",
        )

    if gpu_ok and ffmpeg_supports_encoder("h264_nvenc"):
        return (
            "h264_nvenc",
            ["-preset", "p5", "-rc", "vbr", "-cq", "19", "-pix_fmt", "yuv420p"],
            "GPU H.264 NVENC",
        )

    if report and not gpu_ok:
        log(f"[Encoder] NVIDIA GPU found, but VRAM check failed: best={best_gpu} MB, required={min_vram_mb} MB.")
    elif not report:
        log("[Encoder] No NVIDIA GPU report from nvidia-smi. Falling back to CPU encoding unless --force-gpu-encode is used.")

    return "libx264", ["-pix_fmt", "yuv420p"], "CPU libx264 fallback"


# --------------------------------------------------
# Geometry library
# --------------------------------------------------

class GeometryLibrary:
    def __init__(self, geometry_dir: Path):
        self.geometry_dir = geometry_dir
        self.paths: List[Path] = []

    def scan(self) -> List[Path]:
        ensure_graphics_stack()

        if not self.geometry_dir.is_dir():
            raise FileNotFoundError(f"Missing geometry folder: {self.geometry_dir}")

        raw_paths = sorted(
            p for p in self.geometry_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".svg"
        )
        if not raw_paths:
            raise FileNotFoundError(f"No SVG files found in: {self.geometry_dir}")

        log(f"[Geometry] Found {len(raw_paths)} SVG file(s). Validating...")
        valid: List[Path] = []
        for path in raw_paths:
            if self.validate_svg(path):
                valid.append(path)

        if not valid:
            raise RuntimeError("No compatible SVG files survived validation.")

        self.paths = valid
        log(f"[Geometry] Compatible SVGs: {len(valid)} / {len(raw_paths)}")
        return valid

    @staticmethod
    def validate_svg(path: Path, probe_w: int = 256, probe_h: int = 256) -> bool:
        try:
            png = cairosvg.svg2png(url=str(path), output_width=probe_w, output_height=probe_h)
            img = Image.open(BytesIO(png)).convert("RGBA")
            arr = np.array(img)
            if arr.size == 0:
                raise ValueError("SVG rendered to an empty image.")
            return True
        except Exception as exc:
            log(f"[Geometry] Excluding incompatible SVG: {path.name}")
            log(f"           Reason: {exc}")
            return False


# --------------------------------------------------
# Sacred analyzer
# --------------------------------------------------

@dataclass(frozen=True)
class BreathState:
    phase: str
    progress: float
    camera_push: float
    background_effect: float
    level: float
    section: str
    stanza: int = 0


class BreathDirector:
    """Pure, seekable ceremony timeline. Structural counts never vary.

    Camera amplitude and background strength vary deterministically by stanza;
    no stanza is duplicated, skipped, or stretched. The middle is unmetered.
    The final opening hold and prologue hold are both separate 4-beat phases.
    """
    def __init__(self, bpm: float, duration: float,
                 way_open_end_time: Optional[float] = None,
                 way_close_time: Optional[float] = None,
                 opening: bool = True, closing: bool = True, seed: int = 42):
        if not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("BPM must be a finite positive number.")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Audio/ceremony duration must be positive.")
        self.bpm = bpm
        self.beat_seconds = 60.0 / bpm
        self.opening_enabled, self.closing_enabled = opening, closing
        opening_duration = 10.0 + 68.0 * self.beat_seconds
        self.open_end = (opening_duration if way_open_end_time is None else way_open_end_time) if opening else 0.0
        self.open_start = self.open_end - opening_duration if opening else 0.0
        if not math.isfinite(self.open_end) or self.open_start < -1e-8:
            raise ValueError(f"Opening needs {opening_duration:.3f}s at {bpm:.3f} BPM. "
                             "Choose a later lyrics-start / way-open-end-time; it cannot be truncated.")
        self.open_start = max(0.0, self.open_start)
        self.close_start = (max(self.open_end, duration - 16.0)
                            if way_close_time is None else way_close_time) if closing else math.inf
        if closing and (not math.isfinite(self.close_start) or self.close_start < self.open_end):
            raise ValueError("Closing START must be at or after Opening finishes (and nonnegative).")
        self.duration = max(duration, self.open_end, self.close_start + 16 if closing else 0)
        # Start, end, phase, section, stanza. This immutable schedule is exact.
        schedule = []
        cursor = self.open_start
        if opening:
            schedule.append((cursor, cursor + 10, "prologue_exhale", "opening", 0))
            cursor += 10
            schedule.append((cursor, cursor + 4 * self.beat_seconds, "hold", "opening", 0))
            cursor += 4 * self.beat_seconds
            for stanza in range(1, 5):
                for phase in ("inhale", "hold", "exhale", "hold"):
                    end = cursor + 4 * self.beat_seconds
                    schedule.append((cursor, end, phase, "opening", stanza))
                    cursor = end
        if closing:
            cursor = self.close_start
            for phase, seconds in zip(("inhale", "hold", "exhale", "pause"), (4, 4, 6, 2)):
                schedule.append((cursor, cursor + seconds, phase, "closing", 0))
                cursor += seconds
        self.schedule = tuple(schedule)
        self.starts = np.array([x[0] for x in schedule])
        self._variations = tuple(np.random.default_rng(seed).uniform(0.82, 1.12, 4))

    def _state(self, phase: str, progress: float, section: str,
               stanza: int, held_high: bool = False) -> BreathState:
        progress = clamp01(progress)
        if phase == "inhale":
            level = ease_in_out_sine(progress)
        elif phase in ("exhale", "prologue_exhale"):
            level = 1 - ease_in_out_sine(progress)
        elif phase == "hold":
            level = float(held_high)
        else:
            level = 0.0
        # Each stanza has the same exact timing, distinct performance amplitude.
        variation = self._variations[stanza - 1] if stanza else 1.0
        # Smooth variation envelope returns to zero at low-breath boundaries.
        camera = 1.0 + 0.10 * level * variation
        background = 0.16 * level * variation
        return BreathState(phase, progress, camera, background, level, section, stanza)

    def at(self, t: float) -> BreathState:
        idx = int(np.searchsorted(self.starts, t, side="right")) - 1
        if idx >= 0:
            start, end, phase, section, stanza = self.schedule[idx]
            if start <= t < end:
                previous = self.schedule[idx - 1][2] if idx else ""
                return self._state(phase, (t - start) / (end - start), section, stanza,
                                   held_high=previous == "inhale")
        return BreathState("unmetered", 0.0, 1.0, 0.0, 0.0, "unmetered")


def confirm_hard_strobe(requested: bool) -> bool:
    if not requested:
        return False
    log(SEIZURE_WARNING)
    log("HARD STROBE bypasses the flash-rate limit for black-frame hits only.")
    if not sys.stdin.isatty():
        raise ValueError("Hard strobe requires a live interactive terminal; cannot confirm via flags or a pipe.")
    if input("Type ENABLE HARD STROBE to accept this risk (anything else cancels): ").strip() != "ENABLE HARD STROBE":
        raise ValueError("Hard strobe declined; no render started.")
    return True


class SacredAnalyzer:
    def __init__(
        self,
        audio_state: AudioState,
        audio_path: Optional[Path] = None,
        enable_lyrics: bool = False,
        enable_structure: bool = True,
    ):
        self.audio_state = audio_state
        self.audio_data = audio_state.data
        self.sample_rate = audio_state.sample_rate
        self.duration_s = audio_state.duration_s
        self.audio_path = audio_path

        self.beat_times: np.ndarray = np.array([])
        self.rms_values: np.ndarray = np.array([])
        self.rms_times: np.ndarray = np.array([])
        self.tonnetz: np.ndarray = np.array([])
        self.tonnetz_times: np.ndarray = np.array([])
        self.dynamic_peaks: np.ndarray = np.array([])

        self.bpm = 120.0
        self.tempo_detected = False
        self.rms_p95 = 1.0
        self.gamma_boundaries: np.ndarray = np.array([])

        self.lyrics_text: str = ""
        self.lyric_segments: List[Dict[str, Any]] = []
        self.sections: List[Dict[str, Any]] = []
        self.global_sentiment: float = 0.0
        self.theme_tags: List[str] = []

        if HAS_LIBROSA and self.audio_data.size > 0:
            self._pre_analyze_audio()
        elif not HAS_LIBROSA:
            log("[Analyzer] Librosa missing; using synthetic visual motion.")

        if enable_lyrics and HAS_WHISPER and self.audio_path and self.audio_path.exists():
            self._analyze_lyrics()

        if enable_structure:
            self._structure_and_semantics()

    @staticmethod
    def load_audio(audio_path: Optional[Path], duration_limit: Optional[float] = None) -> AudioState:
        if audio_path and audio_path.exists() and HAS_LIBROSA:
            log(f"[Audio] Loading: {audio_path}")
            y, sr = librosa.load(str(audio_path), sr=44100, mono=True,
                                 duration=duration_limit if duration_limit and duration_limit > 0 else None)
            duration_s = float(librosa.get_duration(y=y, sr=sr))
            log(f"[Audio] Duration: {duration_s:.2f}s @ {sr} Hz")
            return AudioState(
                data=y.astype(np.float32),
                sample_rate=int(sr),
                duration_s=duration_s,
                source_path=audio_path,
                real_audio=True,
            )

        if audio_path:
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio not found: {audio_path}")
            raise RuntimeError("Librosa is required for supplied audio; synthetic fallback refused.")
        log("[Audio] No audio supplied. Using synthetic motion.")

        sr = 44100
        duration_s = float(duration_limit or MOCK_DURATION_S)
        rng = np.random.default_rng(42)
        t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)

        carrier = 0.25 * np.sin(2 * np.pi * 110.0 * t)
        breath = 0.20 * np.sin(2 * np.pi * (1.0 / 8.0) * t)
        pulse = 0.18 * np.sin(2 * np.pi * 2.0 * t)
        noise = 0.06 * rng.uniform(-1.0, 1.0, len(t))
        y = (carrier + breath + pulse + noise).astype(np.float32)

        return AudioState(data=y, sample_rate=sr, duration_s=duration_s, source_path=None, real_audio=False)

    def _pre_analyze_audio(self) -> None:
        y = self.audio_data
        sr = self.sample_rate

        try:
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
            tempo_value = float(np.asarray(tempo).reshape(-1)[0])
            if math.isfinite(tempo_value) and tempo_value > 0:
                self.bpm = tempo_value
                self.tempo_detected = True
            self.beat_times = np.array(beats, dtype=np.float32)
            log(f"[Analyzer] Beats detected: {len(self.beat_times)}")
        except Exception as exc:
            log(f"[Analyzer] Beat detection skipped: {exc}")

        try:
            rms = librosa.feature.rms(y=y)[0]
            self.rms_values = rms.astype(np.float32)
            self.rms_p95 = float(np.percentile(self.rms_values, 95)) + 1e-8
            self.rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)

            med = float(np.median(rms))
            frames = librosa.util.peak_pick(
                rms,
                pre_max=172,
                post_max=172,
                pre_avg=172,
                post_avg=172,
                delta=max(1e-8, med * 0.25),
                wait=172,
            )
            self.dynamic_peaks = np.sort(librosa.frames_to_time(frames, sr=sr))
            accepted = []
            for peak_t in self.dynamic_peaks:
                if not accepted or peak_t - accepted[-1] >= 0.5:
                    accepted.append(float(peak_t))
            self.gamma_boundaries = np.asarray(accepted)
            log(f"[Analyzer] Dynamic peaks: {len(self.dynamic_peaks)}")
        except Exception as exc:
            log(f"[Analyzer] RMS / dynamic peak analysis skipped: {exc}")

        try:
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            self.tonnetz = librosa.feature.tonnetz(chroma=chroma).astype(np.float32)
            self.tonnetz_times = librosa.frames_to_time(np.arange(self.tonnetz.shape[1]), sr=sr)
        except Exception as exc:
            log(f"[Analyzer] Tonnetz analysis skipped: {exc}")

    def _analyze_lyrics(self) -> None:
        if not HAS_WHISPER:
            return

        log("[Analyzer] Running Whisper transcription on CPU for compatibility...")
        try:
            model = whisper.load_model("base", device="cpu")
            result = model.transcribe(str(self.audio_path), fp16=False)
        except Exception as exc:
            log(f"[Analyzer] Whisper failed: {exc}")
            return

        self.lyrics_text = (result.get("text") or "").strip()
        for seg in result.get("segments") or []:
            try:
                start = float(seg.get("start", 0.0))
                end = float(seg.get("end", start + 0.5))
                text = (seg.get("text") or "").strip()
                if text:
                    self.lyric_segments.append({"start": start, "end": end, "text": text})
            except Exception:
                continue
        log(f"[Analyzer] Lyric segments: {len(self.lyric_segments)}")

    def _normalize(self, text: str) -> str:
        t = text.lower()
        t = re.sub(r"[^a-z0-9\s']", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def _sentiment(self, text: str) -> float:
        pos = {"love", "light", "hope", "peace", "rise", "safe", "pure", "alive", "home"}
        neg = {"death", "die", "kill", "fear", "alone", "pain", "hurt", "funeral", "ash"}
        tokens = re.findall(r"[a-z']+", text.lower())
        p = sum(1 for token in tokens if token in pos)
        n = sum(1 for token in tokens if token in neg)
        denom = (p + n) or 1
        return max(-1.0, min(1.0, (p - n) / denom))

    def _themes(self, text: str) -> List[str]:
        out: List[str] = []
        t = text.lower()
        if any(w in t for w in ("fire", "burn", "flame", "ash", "ember")):
            out.append("fire")
        if any(w in t for w in ("water", "rain", "sea", "ocean", "tide", "river")):
            out.append("water")
        if any(w in t for w in ("wind", "breath", "air", "storm")):
            out.append("air")
        if any(w in t for w in ("earth", "stone", "soil", "root")):
            out.append("earth")
        if any(w in t for w in ("death", "grave", "funeral", "dead")):
            out.append("death")
        if any(w in t for w in ("love", "heart", "beloved", "darling")):
            out.append("love")
        if any(w in t for w in ("war", "fight", "battle", "enemy")):
            out.append("conflict")
        return sorted(set(out))

    def _structure_and_semantics(self) -> None:
        self.global_sentiment = self._sentiment(self.lyrics_text)
        self.theme_tags = self._themes(self.lyrics_text)

        if self.lyric_segments:
            first = min(seg["start"] for seg in self.lyric_segments)
            last = max(seg["end"] for seg in self.lyric_segments)
            if first > 1.0:
                self.sections.append({"label": "INTRO", "start": 0.0, "end": first})
            self.sections.append({"label": "BODY", "start": first, "end": last})
            if self.duration_s - last > 2.0:
                self.sections.append({"label": "OUTRO", "start": last, "end": self.duration_s})
            return

        # Fallback structure.
        d = max(0.001, self.duration_s)
        self.sections = [
            {"label": "INTRO", "start": 0.0, "end": d * 0.10},
            {"label": "BODY", "start": d * 0.10, "end": d * 0.58},
            {"label": "PEAK", "start": d * 0.58, "end": d * 0.82},
            {"label": "OUTRO", "start": d * 0.82, "end": d},
        ]

    def section_at(self, t: float) -> str:
        for sec in self.sections:
            if sec["start"] <= t <= sec["end"]:
                return str(sec["label"])
        return "NONE"

    def params_at(self, t: float, fps: int) -> FrameParams:
        # Stateless cycle and rate-limited gamma: identical for seeks and render order.
        cycle_count = int(np.searchsorted(self.dynamic_peaks, t, side="right"))
        cycle = (cycle_count % SACRED_NUMBER) + 1
        gamma_idx = int(np.searchsorted(self.gamma_boundaries, t, side="right")) - 1
        gamma = 0.0
        if gamma_idx >= 0:
            dt = t - float(self.gamma_boundaries[gamma_idx])
            # Smooth attack/release, no threshold-triggered full-screen jump.
            if 0 <= dt < 0.5:
                gamma = math.sin(math.pi * dt / 0.5) ** 2

        intensity = self._intensity_at(t)
        pulse = self._pulse_at(t)
        harmonic_stability, harmonic_flux, harmonic_tilt = self._harmony_at(t)
        astro_phase = ((t / max(0.001, self.duration_s)) * ASTRO_CYCLES) % ASTRO_CYCLES
        section = self.section_at(t)

        return FrameParams(
            time_s=t,
            intensity=intensity,
            pulse=pulse,
            harmonic_stability=harmonic_stability,
            harmonic_flux=harmonic_flux,
            harmonic_tilt=harmonic_tilt,
            layers=max(1, cycle),
            astro_phase=astro_phase,
            section=section,
            section_energy=section_energy(section),
            gamma=gamma,
        )

    def _intensity_at(self, t: float) -> float:
        if self.rms_values.size > 0 and self.rms_times.size > 0:
            idx = int(np.searchsorted(self.rms_times, t, side="left"))
            idx = min(max(0, idx), len(self.rms_values) - 1)
            value = float(self.rms_values[idx])
            denom = self.rms_p95
            return clamp01(value / denom)

        return 0.5 + 0.5 * math.sin(t * 0.8) ** 2

    def _pulse_at(self, t: float) -> float:
        if self.beat_times.size > 0:
            nearest = int(np.argmin(np.abs(self.beat_times - t)))
            dt = abs(float(self.beat_times[nearest] - t))
            if dt < 0.12:
                return clamp01(1.0 - dt / 0.12)
            return 0.0

        return 0.5 + 0.5 * math.sin(t * 2.0)

    def _harmony_at(self, t: float) -> Tuple[float, float, float]:
        if self.tonnetz.size > 0 and self.tonnetz_times.size > 0:
            idx = int(np.searchsorted(self.tonnetz_times, t, side="left"))
            idx = min(max(0, idx), self.tonnetz.shape[1] - 1)

            now = self.tonnetz[:, idx]
            prev = self.tonnetz[:, max(0, idx - 1)]
            change = float(np.linalg.norm(now - prev))
            harmonic_flux = clamp01(change / 0.8)

            # Ascension Mode: transposition-invariant Tonnetz circle-radius norm.
            circle_radii = np.hypot(now[0::2], now[1::2])
            harmonic_tilt = clamp01(float(np.mean(circle_radii)) * 2.5)
            return 1.0 - harmonic_flux, harmonic_flux, harmonic_tilt

        harmonic_flux = 0.5 + 0.5 * math.sin(t * 0.37)
        harmonic_tilt = 0.5 + 0.5 * math.sin(t * 0.19)
        return 1.0 - harmonic_flux, harmonic_flux, harmonic_tilt


# --------------------------------------------------
# Visual engine
# --------------------------------------------------

class SVGVisualGenerator:
    def __init__(self, width: int, height: int, paths: Sequence[Path], trance_mode: bool,
                 cfg: TranceConfig, fps: int = RENDER_FPS, breath_director: Optional[BreathDirector] = None):
        ensure_graphics_stack()
        self.width = width
        self.height = height
        self.paths = list(paths)
        self.trance_mode = trance_mode
        self.cfg = cfg
        self.fps = fps
        self.breath_director = breath_director or BreathDirector(
            120, MOCK_DURATION_S)
        scale = max(1.0, min(width, height) / 2.0)
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        xs = (np.arange(width, dtype=np.float32) - cx) / scale
        ys = (np.arange(height, dtype=np.float32) - cy) / scale
        self.yy, self.xx = np.meshgrid(ys, xs, indexing="ij")
        self.r = np.sqrt(self.xx * self.xx + self.yy * self.yy) + 1e-6
        self.angle = np.arctan2(self.yy, self.xx)
        self.radius = np.clip(self.r, 0, 1)
        self._scaled_cache: OrderedDict = OrderedDict()

        self.cache: Dict[Path, Image.Image] = {}
        self.prev_frame: Optional[np.ndarray] = None

        small_seed = self._make_voronoi_seed(160, 90)
        self.voronoi_seed = np.asarray(Image.fromarray((small_seed * 255).astype(np.uint8)).resize(
            (width, height), _resample_bilinear()), dtype=np.float32) / 255.0

    def _make_voronoi_seed(self, w: int, h: int) -> np.ndarray:
        rng = np.random.default_rng(self.cfg.seed)
        points_x = rng.random(32)
        points_y = rng.random(32)

        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        fields = []
        for i in range(len(points_x)):
            abs_dx = np.abs(xx - points_x[i])
            abs_dy = np.abs(yy - points_y[i])
            dx = np.minimum(abs_dx, 1.0 - abs_dx)
            dy = np.minimum(abs_dy, 1.0 - abs_dy)
            fields.append(dx * dx + dy * dy)
        stack = np.stack(fields, axis=2)
        d = np.sqrt(np.min(stack, axis=2))
        d = (d - d.min()) / (d.max() - d.min() + 1e-9)
        return (1.0 - d).astype(np.float32)

    def load_svg(self, path: Path) -> Image.Image:
        if path in self.cache:
            return self.cache[path]

        png = cairosvg.svg2png(url=str(path), output_width=self.width, output_height=self.height)
        img = Image.open(BytesIO(png)).convert("RGBA")
        self.cache[path] = img
        return img

    def pick_layers(self, p: FrameParams) -> List[Path]:
        if not self.paths:
            return []

        n = len(self.paths)
        count = min(max(1, self.cfg.geometry_layers), n)
        base = (p.layers - 1 + int(p.astro_phase)) % n
        step = max(1, n // count)

        picks: List[Path] = []
        used: set[int] = set()
        for i in range(count):
            idx = (base + i * step) % n
            while idx in used and len(used) < n:
                idx = (idx + 1) % n
            used.add(idx)
            picks.append(self.paths[idx])
        return picks

    def polar_harmonic_field(self, t: float, tilt: float) -> np.ndarray:
        r, a = self.r, self.angle

        z = 0.5 + 0.5 * math.sin(t * 0.18 + tilt * 3.0)
        v = (
            np.sin(3.0 * a + z * 4.0)
            + np.sin(5.0 * a - z * 5.0)
            + np.sin(7.0 * r + tilt * 6.0)
        )
        return ((v - np.min(v)) / (np.max(v) - np.min(v) + 1e-9)).astype(np.float32)

    def spiral_field(self, t: float, p: FrameParams) -> np.ndarray:
        r, ang = self.r, self.angle
        breath = self.breath_director.at(t).level
        phase = (t * 1.2) + (p.astro_phase * 0.35) + breath * 2.0

        spiral = 0.5 + 0.5 * np.sin(14.0 * ang - 24.0 * r + phase * 3.0)
        tunnel = 0.5 + 0.5 * np.sin(40.0 * r - phase * 4.0)

        field = (
            spiral * self.cfg.spiral_strength * (0.4 + 0.6 * p.harmonic_stability)
            + tunnel * self.cfg.tunnel_strength * (0.4 + 0.6 * p.pulse)
        )
        center = np.clip(1.2 - r, 0, 1)
        return np.clip(field * center, 0, 1).astype(np.float32)

    def apply_chromatic_shift(self, arr: np.ndarray, p: FrameParams) -> np.ndarray:
        if "chromatic" not in self.cfg.submodes:
            return arr

        # True radial chromatic aberration from canvas center (no edge wraparound).
        eps = 0.004 + 0.016 * p.harmonic_tilt * self.cfg.chromatic_strength
        h, w = arr.shape[:2]
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        ys = np.arange(h, dtype=np.float32)[:, None] - cy
        xs = np.arange(w, dtype=np.float32)[None, :] - cx

        rx = np.clip(np.rint(cx + xs / (1.0 + eps)).astype(np.int32), 0, w - 1)
        ry = np.clip(np.rint(cy + ys / (1.0 + eps)).astype(np.int32), 0, h - 1)
        bx = np.clip(np.rint(cx + xs * (1.0 + eps)).astype(np.int32), 0, w - 1)
        by = np.clip(np.rint(cy + ys * (1.0 + eps)).astype(np.int32), 0, h - 1)

        r = arr[ry, rx, 0]
        g = arr[..., 1]
        b = arr[by, bx, 2]
        shifted = np.stack([r, g, b], axis=-1).astype(np.float32)
        blend = clamp01(0.20 + 0.45 * p.harmonic_flux * self.cfg.chromatic_strength)
        return np.clip(arr.astype(np.float32) * (1.0 - blend) + shifted * blend, 0, 255)

    def draw_orbital_glyphs(self, canvas: Image.Image, t: float, p: FrameParams, breath: float) -> None:
        if "orbital" not in self.cfg.submodes:
            return

        draw = ImageDraw.Draw(canvas, "RGBA")
        cx, cy = self.width // 2, self.height // 2
        min_dim = min(self.width, self.height)

        base_color = zodiac_color(p.astro_phase, t, self.trance_mode)
        strength = self.cfg.orbital_strength * (0.4 + 0.6 * p.section_energy)

        for orbit in range(3):
            radius = int(min_dim * (0.18 + orbit * 0.11 + 0.02 * breath))
            alpha = int((45 + 45 * p.pulse + 40 * p.gamma) * strength)
            alpha = max(0, min(255, alpha))
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                outline=(base_color[0], base_color[1], base_color[2], alpha),
                width=max(1, int(1 + orbit)),
            )

            points = 7 + orbit * 5
            for i in range(points):
                angle = (2 * math.pi * i / points) + t * (0.10 + orbit * 0.04) + p.harmonic_tilt * 0.8
                x = cx + int(math.cos(angle) * radius)
                y = cy + int(math.sin(angle) * radius)
                rr = int(3 + 5 * p.pulse + orbit)
                draw.ellipse(
                    (x - rr, y - rr, x + rr, y + rr),
                    fill=(255, 255, 255, max(0, min(255, alpha + 20))),
                )

    def make_frame(self, t: float, p: FrameParams) -> np.ndarray:
        low = p.intensity
        mid = p.pulse
        high = p.harmonic_flux
        tilt = p.harmonic_tilt
        gamma = p.gamma
        sec_energy = p.section_energy

        breath_state = self.breath_director.at(t)
        breath = breath_state.level if "breath" in self.cfg.submodes else 0.0
        background_effect = breath_state.background_effect if "breath" in self.cfg.submodes else 0.0
        tf = 1.0

        if self.trance_mode:
            entrain = math.sin(t * 2.0) * 0.5 + math.sin(t * 0.28) * 0.5
            tf = 0.5 + 0.5 * entrain

        bg_color = zodiac_color(p.astro_phase, t, self.trance_mode)
        bg = np.full((self.height, self.width, 3), bg_color, dtype=np.uint8)

        # Ascension: parallax tunnel back layer.
        if self.trance_mode and "parallax" in self.cfg.submodes:
            back = self.polar_harmonic_field(t, tilt)
            add = back[..., None] * (35 + 50 * low) * self.cfg.parallax_strength * (1 + background_effect)
            bg = np.clip(bg.astype(np.float32) + add, 0, 255).astype(np.uint8)

        # Stable v6 canvas/layering.
        canvas = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        cx, cy = self.width // 2, self.height // 2

        layer_paths = self.pick_layers(p)
        for layer_index, path in enumerate(layer_paths):
            svg = self.load_svg(path)
            layer_dir = -1 if layer_index % 2 else 1

            scale = (
                0.78
                + layer_index * 0.12
                + 0.10 * low
                        # Breath primarily drives the camera, not geometry density/scale.
                + 0.05 * sec_energy
            )
            scale += 0.04 * gamma if "gamma" in self.cfg.submodes else 0.0
            scale = max(0.1, scale)

            rotation_speed = 6.0 + layer_index * 4.0
            if "harmonic_tilt" in self.cfg.submodes:
                rotation_speed += 30.0 * tilt
            rotation = (t * rotation_speed * layer_dir) + math.sin(t * 0.20 + layer_index) * 18.0

            alpha_boost = 0.55 + 0.18 * layer_index + 0.20 * mid + 0.12 * sec_energy
            if "gamma" in self.cfg.submodes:
                alpha_boost += 0.25 * gamma

            sw = max(1, int(svg.size[0] * scale))
            sh = max(1, int(svg.size[1] * scale))
            # Cache only fixed-size layers: animated resize/rotation must stay dynamic.
            # Bounded LRU avoids unbounded 4K memory use from continuous scales.
            key = (path, sw, sh)
            layer = self._scaled_cache.get(key)
            if layer is None:
                layer = svg.resize((sw, sh), _resample_lanczos())
                self._scaled_cache[key] = layer
                while len(self._scaled_cache) > 4:
                    self._scaled_cache.popitem(last=False)
            else:
                self._scaled_cache.move_to_end(key)
            layer = layer.rotate(rotation % 360, expand=True, resample=_resample_bicubic())

            if layer.mode != "RGBA":
                layer = layer.convert("RGBA")

            arr = np.array(layer).astype(np.float32)
            arr[..., 3] *= alpha_boost
            arr[..., 3] = np.clip(arr[..., 3], 0, 255)
            layer = Image.fromarray(arr.astype(np.uint8), "RGBA")

            x = cx - layer.size[0] // 2
            y = cy - layer.size[1] // 2
            sx0, sy0 = max(0, -x), max(0, -y)
            dx0, dy0 = max(0, x), max(0, y)
            if dx0 < canvas.width and dy0 < canvas.height and sx0 < layer.width and sy0 < layer.height:
                canvas.alpha_composite(layer, dest=(dx0, dy0), source=(sx0, sy0))

        draw = ImageDraw.Draw(canvas, "RGBA")

        # Rings / radial rays.
        rb = int(min(self.width, self.height) * (0.18 + 0.03 * breath))
        for i in range(6):
            r = rb + int(i * min(self.width, self.height) * 0.05)
            alpha = int((70 + 40 * math.sin(t + i * 0.7)) * (1 + 0.8 * gamma) * (0.8 + 0.5 * breath))
            alpha = max(0, min(255, alpha))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255, alpha), width=2)

        for i in range(12):
            base_ang = (i * math.pi / 6) + t * (0.1 + high * 0.2 + 0.08 * sec_energy)
            jitter = 0.0
            if self.trance_mode and "harmonic_tilt" in self.cfg.submodes:
                jitter = math.sin(t * (0.7 + i * 0.05) + i) * (0.06 + 0.18 * p.harmonic_stability)
            ang = base_ang + jitter
            x2 = cx + int(math.cos(ang) * self.width)
            y2 = cy + int(math.sin(ang) * self.height)
            alpha = int((60 + 120 * mid) * (1 + 0.5 * gamma))
            alpha = max(0, min(255, alpha))
            draw.line((cx, cy, x2, y2), fill=(255, 255, 255, alpha), width=1)

        # Center orb.
        orb_radius = int(40 + 60 * low + (20 * breath if "breath" in self.cfg.submodes else 0))
        orb = Image.new("RGBA", (orb_radius * 2, orb_radius * 2), (0, 0, 0, 0))
        od = ImageDraw.Draw(orb, "RGBA")
        zc = zodiac_color(p.astro_phase, t, self.trance_mode)
        oc = ((zc[0] + 255) // 2, (zc[1] + 255) // 2, (zc[2] + 255) // 2)
        oa = int((150 + 80 * p.harmonic_stability) * (1 + 0.8 * gamma) * (0.8 + 0.4 * breath))
        od.ellipse((0, 0, orb_radius * 2, orb_radius * 2), fill=(oc[0], oc[1], oc[2], max(0, min(255, oa))))
        ox, oy = cx - orb_radius, cy - orb_radius
        osx0, osy0 = max(0, -ox), max(0, -oy)
        odx0, ody0 = max(0, ox), max(0, oy)
        if odx0 < canvas.width and ody0 < canvas.height and osx0 < orb.width and osy0 < orb.height:
            canvas.alpha_composite(orb, dest=(odx0, ody0), source=(osx0, osy0))

        self.draw_orbital_glyphs(canvas, t, p, breath)

        # Ascension: gamma burst veil.
        if self.trance_mode and "gamma" in self.cfg.submodes and gamma > 0:
            burst_alpha = int((40 + 60 * mid) * self.cfg.gamma_strength * gamma)
            burst_alpha = max(0, min(180, burst_alpha))
            burst = Image.new("RGBA", (self.width, self.height), (255, 255, 255, burst_alpha))
            canvas = Image.alpha_composite(canvas, burst)

        # Glow / blur composite.
        blur_radius = 8 + (4 * tf if self.trance_mode else 0) + (3 * breath if "breath" in self.cfg.submodes else 0)
        blur = canvas.filter(ImageFilter.GaussianBlur(blur_radius))
        blur_np = np.array(blur).astype(np.float32)
        sharp_np = np.array(canvas).astype(np.float32)

        brightness_factor = 1 + 0.5 * mid + 0.6 * low + 0.5 * gamma + 0.25 * sec_energy
        if self.trance_mode:
            brightness_factor *= 0.7 + 0.9 * tf

        sharp_alpha = sharp_np[..., 3:4] / 255.0
        out = bg.astype(np.float32) * (1.0 - sharp_alpha) + sharp_np[..., :3] * sharp_alpha

        blur_alpha = blur_np[..., 3:4] / 255.0
        blur_rgb = np.power(np.clip(blur_np[..., :3] / 255.0, 0, 1), 0.85) * 255.0
        out = out + blur_rgb * blur_alpha * brightness_factor
        out = np.minimum(out, 230.0 if self.cfg.safety_limit else 255.0)

        # Stable v6 spectral field.
        radius = self.radius

        light_strength = 0.18 * (0.5 + 0.5 * low) * (1 + background_effect)
        if self.trance_mode:
            light_strength *= 0.5 + 1.0 * tf

        spectral = np.zeros_like(out)
        spectral[..., 0] = (np.sin(t * 2.1 + radius * 3 + p.astro_phase) + 1) * 0.5 * 255
        spectral[..., 1] = (np.sin(t * 1.7 + radius * 2.5 + p.layers) + 1) * 0.5 * 255
        spectral[..., 2] = (np.sin(t * 2.9 + radius * 4 + p.harmonic_stability * 5) + 1) * 0.5 * 255
        out = np.clip(out + spectral * light_strength * (1 - radius[..., None]), 0, 255)

        # Stable v6 tunnel field.
        if self.trance_mode and "tunnel" in self.cfg.submodes:
            tp = ease_in_out_sine((t * 0.12) % 1)
            depth = 0.35 + 0.35 * low + 0.15 * breath
            tunnel = np.clip(1 - radius * (2 + depth * 2), 0, 1)
            tunnel = tunnel ** (1.5 - 0.5 * tp)
            tunnel_strength = 0.30 * (0.5 + 0.5 * low) * (0.5 + 0.5 * mid)
            tunnel_strength *= 0.6 + 0.8 * tf
            tunnel_strength *= self.cfg.tunnel_strength
            tw = np.clip(tunnel[..., None] * tunnel_strength * 0.30, 0.0, 1.0)
            out = np.clip(out + (255.0 - out) * tw, 0, 255)

        # Stable v6 seeded Voronoi field.
        if self.trance_mode and "voronoi3d" in self.cfg.submodes:
            vx = int(t * 8 * self.width / 160)
            vy = int(t * 4 * self.height / 90)
            v = np.roll(self.voronoi_seed, (vy, vx), axis=(0, 1))
            vcol = np.array(zodiac_color(p.astro_phase, t, self.trance_mode), dtype=np.float32)[None, None, :]
            strength = self.cfg.voronoi_strength * (0.4 + 0.6 * high) * (0.2 + 0.8 * low) * (0.6 + 0.4 * gamma)
            strength *= 0.5 + tf
            out = np.clip(out * (1 - v[..., None] * strength) + v[..., None] * vcol * strength, 0, 255)

        # Ascension: front parallax / trig lattice layer.
        if self.trance_mode and "parallax" in self.cfg.submodes:
            front = self.polar_harmonic_field(t * 0.60, tilt * 0.70)
            front_strength = self.cfg.parallax_strength * (0.06 + 0.18 * low + 0.12 * gamma)
            out[..., 0] = np.clip(out[..., 0] + front * 120 * front_strength, 0, 255)
            out[..., 1] = np.clip(out[..., 1] + front * 70 * front_strength, 0, 255)

        # Spiral overlay.
        if self.trance_mode and "spiral" in self.cfg.submodes:
            spiral = self.spiral_field(t, p)
            spiral_rgb = np.zeros_like(out, dtype=np.float32)
            zc_arr = np.array(zodiac_color(p.astro_phase, t, self.trance_mode), dtype=np.float32)
            spiral_rgb[..., 0] = zc_arr[0]
            spiral_rgb[..., 1] = zc_arr[1]
            spiral_rgb[..., 2] = zc_arr[2]
            mix = 0.08 + 0.24 * spiral * (0.5 + 0.5 * p.intensity + 0.4 * sec_energy)
            out = np.clip(out * (1 - mix[..., None]) + spiral_rgb * mix[..., None], 0, 255)

        # Added: radial breathing vignette / occult lens.
        if self.trance_mode and "breath" in self.cfg.submodes:
            vignette = np.clip(1.08 - radius * (0.45 + 0.20 * breath), 0.60, 1.10)
            out = np.clip(out * vignette[..., None], 0, 255)

        # Ascension: harmonic chromatic shimmer.
        out = self.apply_chromatic_shift(out, p)

        # Camera zoom / parallax crop.
        camera_scale = 1.0
        if self.trance_mode and "breath" in self.cfg.submodes:
            camera_scale = breath_state.camera_push
        pan_x = 0
        pan_y = 0

        if self.trance_mode and "parallax" in self.cfg.submodes:
            camera_scale *= 1.02 + math.sin(t * 0.04) * 0.015
            pan_x = int(math.sin(t * 0.01 + tilt) * 6 * self.cfg.parallax_strength)
            pan_y = int(math.cos(t * 0.013 + tilt) * 6 * self.cfg.parallax_strength)
            punch_phase = (t % 8.0) / 0.8
            if punch_phase < 1.0:
                camera_scale *= 1.0 + 0.015 * math.sin(math.pi * punch_phase) ** 2

        out = np.minimum(out, 235.0 if self.cfg.safety_limit else 255.0)
        frame = Image.fromarray(out.astype(np.uint8))

        if abs(camera_scale - 1.0) > 0.001 or pan_x or pan_y:
            nw = max(1, int(self.width * camera_scale))
            nh = max(1, int(self.height * camera_scale))
            zoomed = frame.resize((nw, nh), _resample_bicubic())
            x0 = (nw - self.width) // 2 + pan_x
            y0 = (nh - self.height) // 2 + pan_y
            x0 = max(0, min(x0, max(0, nw - self.width)))
            y0 = max(0, min(y0, max(0, nh - self.height)))
            frame = zoomed.crop((x0, y0, x0 + self.width, y0 + self.height))

        out_np = np.array(frame, dtype=np.uint8)

        # Smooth, coordinated soft gates use one 2 Hz clock in safety mode.
        # Hard strobe is applied AFTER the renderer's temporal safety interpolation.
        if self.trance_mode:
            sub_gate = 0.0
            veil_gate = 0.0
            if "subharmonic" in self.cfg.submodes:
                hz = (0.5 * SAFE_TARGET_HZ) if self.cfg.safety_limit else (self.fps / 8.0)
                sub_gate = (0.5 + 0.5 * math.cos(2 * math.pi * hz * t)) ** 4
            if "veil" in self.cfg.submodes:
                hz = (0.25 * SAFE_TARGET_HZ) if self.cfg.safety_limit else (1.0 / 1.7)
                veil_gate = (0.5 + 0.5 * math.cos(2 * math.pi * hz * t)) ** 4
            soft_gate = clamp01(0.6 * sub_gate + 0.4 * veil_gate)
            veil = 0.12 * soft_gate * self.cfg.veil_strength
            out_np = np.clip(out_np.astype(np.float32) * (1 - veil), 0, 255).astype(np.uint8)

        # Recursive echo / afterimage.
        if self.trance_mode and "echo" in self.cfg.submodes and self.prev_frame is not None:
            prev = self.prev_frame.astype(np.float32)
            cur = out_np.astype(np.float32)
            echo_weight = clamp01(self.cfg.echo_alpha * self.cfg.echo_decay)
            out_np = np.clip(
                cur * (1.0 - echo_weight) + prev * echo_weight,
                0,
                255,
            ).astype(np.uint8)

        self.prev_frame = out_np.copy()
        return out_np


# --------------------------------------------------
# Renderer
# --------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(output: Path) -> Path:
    return output.with_name(output.name + '.manifest.json')


def checksum_path(output: Path) -> Path:
    return output.with_name(output.name + '.sha256')


class ProtocolEnforcement:
    """Engine-level invariants only; not a claim of full external protocol compliance."""
    @staticmethod
    def validate_job(job: RenderJob, paths: Sequence[Path]) -> None:
        if job.fps <= 0 or job.width <= 0 or job.height <= 0:
            raise ValueError('FPS and dimensions must be positive.')
        if job.width % 2 or job.height % 2:
            raise ValueError('Dimensions must be even for the configured video encoding.')
        if job.profile not in PROFILES or set(job.submodes) - ALL_SUBMODES:
            raise ValueError('Unknown profile or submode.')
        for label, value in (('duration-limit', job.duration_limit), ('bpm', job.bpm)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{label} must be finite and positive.')
        if not math.isfinite(job.card_duration) or job.card_duration < 0:
            raise ValueError('Card duration must be finite and nonnegative.')
        if (job.opening_enabled or job.closing_enabled) and job.card_duration != CARD_DURATION_S:
            raise ValueError('Ceremonial renders require seven-second title and end cards; disable both ceremonies for technical card overrides.')
        for enabled, marker, name in ((job.opening_enabled, job.way_open_end_time, 'opening'),
                                       (job.closing_enabled, job.way_close_time, 'closing')):
            if marker is not None and (not enabled or not math.isfinite(marker) or marker < 0):
                raise ValueError(f'Invalid {name} marker or marker combined with disabled ceremony.')
        if job.force_cpu_encode and job.force_gpu_encode:
            raise ValueError('CPU and GPU forcing options conflict.')
        if not paths or any(not p.is_file() for p in paths):
            raise ValueError('At least one validated SVG asset is required.')
        inputs = [Path(__file__), *paths]
        if job.audio_path is not None:
            inputs.append(job.audio_path)
        if job.profile_json is not None:
            inputs.append(job.profile_json)
        for p in inputs:
            if not p.is_file():
                raise FileNotFoundError(f'Required input does not exist: {p}')
        destinations = (job.output_path, manifest_path(job.output_path), checksum_path(job.output_path))
        for dest in destinations:
            if '\n' in dest.name or '\r' in dest.name or '\\' in dest.name:
                raise ValueError('Output filename cannot contain newline or backslash characters.')
            if any(dest.resolve() == p.resolve() or (dest.exists() and dest.samefile(p)) for p in inputs):
                raise ValueError('Output or sidecar would overwrite an input.')

    @staticmethod
    def snapshot_inputs(job: RenderJob, paths: Sequence[Path]) -> list[dict]:
        def item(role, p):
            p = p.resolve()
            return {'role': role, 'path': str(p), 'sha256': sha256_file(p)}
        records = [item('engine', Path(__file__))]
        if job.audio_path is not None:
            records.append(item('audio', job.audio_path))
        records.extend(item('geometry', p) for p in paths)
        if job.profile_json is not None:
            records.append(item('profile_overrides', job.profile_json))
        return records

    @staticmethod
    def assert_inputs_unchanged(records: list[dict]) -> None:
        for record in records:
            p = Path(record['path'])
            if not p.is_file() or sha256_file(p) != record['sha256']:
                raise RuntimeError(f'Input changed during production: {p}')

    @staticmethod
    def validate_timeline(job: RenderJob, director: BreathDirector, audio_duration: float) -> dict:
        def require(condition, message):
            if not condition:
                raise ValueError(f'Protocol timeline: {message}')
        def same(a, b):
            return math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
        expected = []
        if job.opening_enabled:
            cursor = director.open_start
            sequence = [('prologue_exhale', 10., 0), ('hold', 4 * director.beat_seconds, 0)]
            sequence += [(phase, 4 * director.beat_seconds, n) for n in range(1, 5)
                         for phase in ('inhale', 'hold', 'exhale', 'hold')]
            for phase, duration, stanza in sequence:
                expected.append((cursor, cursor + duration, phase, 'opening', stanza))
                cursor += duration
            require(same(cursor, director.open_end), 'incorrect opening end.')
            require(same(director.open_end, job.way_open_end_time if job.way_open_end_time is not None else 10 + 68 * director.beat_seconds), 'opening anchor mismatch.')
        if job.closing_enabled:
            require(director.close_start >= director.open_end, 'opening and closing overlap.')
            require(same(director.close_start, job.way_close_time if job.way_close_time is not None else max(director.open_end, audio_duration - 16)), 'closing anchor mismatch.')
            cursor = director.close_start
            for phase, duration in zip(('inhale', 'hold', 'exhale', 'pause'), (4., 4., 6., 2.)):
                expected.append((cursor, cursor + duration, phase, 'closing', 0))
                cursor += duration
        require(len(director.schedule) == len(expected), 'unexpected phase count.')
        for actual, target in zip(director.schedule, expected):
            require(same(actual[0], target[0]) and same(actual[1], target[1]) and actual[2:] == target[2:], 'phase timing or structure changed.')
        require(same(director.duration, max(audio_duration, director.open_end, director.close_start + 16 if job.closing_enabled else 0)), 'ceremony truncated or duration changed.')
        require(all(phase[3] != 'middle' for phase in director.schedule), 'middle cycle is prohibited.')
        if director.close_start > director.open_end and director.duration > director.open_end:
            middle = (director.open_end + min(director.close_start, director.duration)) / 2
            require(director.at(middle).phase == 'unmetered', 'middle not unmetered.')
        return {'status': 'pass', 'opening_enabled': job.opening_enabled,
                'closing_enabled': job.closing_enabled, 'middle': 'unmetered',
                'card_seconds_each': job.card_duration,
                'scope': 'engine schedule and configuration; not rendered breath-motion measurement'}

    @staticmethod
    def verify_media(path: Path, job: RenderJob, expected_duration: float, expected_audio: bool) -> dict:
        probe = shutil.which('ffprobe')
        ffmpeg = find_ffmpeg()
        if not probe or not ffmpeg:
            raise RuntimeError('FFprobe and FFmpeg required.')
        result = subprocess.run([probe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)
        video = [s for s in info['streams'] if s['codec_type'] == 'video']
        audio = [s for s in info['streams'] if s['codec_type'] == 'audio']
        if len(video) != 1 or len(audio) != int(expected_audio):
            raise RuntimeError('Encoded stream count differs from render plan.')
        v = video[0]
        if (v['width'], v['height']) != (job.width, job.height) or Fraction(v['avg_frame_rate']) != job.fps:
            raise RuntimeError('Encoded dimensions or frame rate differ from render plan.')
        actual = float(info['format']['duration'])
        video_duration = float(v.get('duration', actual))
        tolerance = max(2 / job.fps, 0.05)
        if not all(math.isfinite(x) and abs(x - expected_duration) <= tolerance for x in (actual, video_duration)):
            raise RuntimeError(f'Encoded duration differs from plan: {actual}s vs {expected_duration}s.')
        if audio:
            audio_duration = float(audio[0].get('duration', actual))
            if not math.isfinite(audio_duration) or abs(audio_duration - expected_duration) > max(tolerance, .12):
                raise RuntimeError('Encoded audio duration differs from the planned timeline.')
        # Full decode without displaying any frames; this is a media integrity check.
        subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-xerror', '-i', str(path), '-map', '0:v:0', '-map', '0:a?', '-f', 'null', '-'],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return {'status': 'pass', 'full_decode': 'pass', 'width': v['width'], 'height': v['height'],
                'fps': str(v['avg_frame_rate']), 'duration_s': actual, 'expected_duration_s': expected_duration,
                'video_codec': v['codec_name'], 'audio_present': bool(audio),
                'audio_codec': audio[0]['codec_name'] if audio else None,
                'scope': 'stream properties and decoding; not audiovisual sync or photosensitivity certification'}


def build_production_manifest(renderer, output: Path, media: dict, codec: str) -> dict:
    job = renderer.job
    d = renderer.breath_director
    config = asdict(job)
    for k, value in config.items():
        if isinstance(value, Path):
            config[k] = str(value)
        elif isinstance(value, set):
            config[k] = sorted(value)
    visual = asdict(renderer.cfg)
    visual['submodes'] = sorted(visual['submodes'])
    versions = {}
    for package in ('numpy', 'Pillow', 'CairoSVG', 'moviepy', 'librosa', 'soundfile', 'openai-whisper', 'torch'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {'schema_version': MANIFEST_SCHEMA_VERSION, 'production_id': str(uuid.uuid4()),
            'created_utc': datetime.now(timezone.utc).isoformat(), 'engine_version': APP_VERSION,
            'engine_status': APP_STATUS, 'engine_ruleset': ENGINE_RULESET,
            'external_protocol_version': None, 'external_protocol_review': 'not_verified',
            'steward_authorization': 'not_recorded', 'title': job.project_title,
            'statement_of_intent': job.intention, 'credit': job.credit,
            'inputs': renderer.input_snapshot, 'configuration': config, 'visual_configuration': visual,
            'requested_submodes': sorted(job.submodes), 'configured_submodes': sorted(renderer.cfg.submodes),
            'suppressed_submodes': renderer.suppressed_submodes,
            'timeline': {'units': 'source_audio_seconds', 'bpm': d.bpm,
                         'bpm_origin': 'override' if job.bpm is not None else ('detected' if renderer.analyzer.tempo_detected else 'fallback'),
                         'source_duration_s': renderer.audio_state.duration_s, 'synthetic_source': not renderer.audio_state.real_audio,
                         'opening_start_s': d.open_start if job.opening_enabled else None,
                         'opening_end_s': d.open_end if job.opening_enabled else None,
                         'middle': 'unmetered', 'closing_start_s': d.close_start if job.closing_enabled else None,
                         'content_duration_s': d.duration, 'card_duration_s_each': job.card_duration,
                         'video_duration_s_planned': d.duration + 2 * job.card_duration,
                         'phases': [{'start_s': a, 'end_s': b, 'phase': p, 'section': sec, 'stanza': n} for a,b,p,sec,n in d.schedule]},
            'validation': {'engine_timeline': renderer.timeline_checks, 'encoded_media': media,
                           'photosensitivity': {'status': 'not_assessed', 'safety_mode_enabled': job.safety_limit,
                                                'hard_strobe_requested': job.hard_strobe, 'external_review_required_before_sharing': True},
                           'release_status': 'technical_checks_passed_external_review_pending'},
            'environment': {'python': sys.version.split()[0], 'packages': versions, 'encoder': codec},
            'output': {'filename': output.name, 'size_bytes': output.stat().st_size, 'sha256': sha256_file(output)},
            'integrity_scope': 'unsigned SHA-256 digests detect changes relative to trusted checksums; no authenticity or safety guarantee'}


def verify_production(output: Path) -> dict:
    manifest_file = manifest_path(output)
    sums_file = checksum_path(output)
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != MANIFEST_SCHEMA_VERSION:
        raise ValueError('Unknown production manifest schema.')
    expected = {output.name: sha256_file(output), manifest_file.name: sha256_file(manifest_file)}
    lines = sums_file.read_text(encoding='utf-8').splitlines()
    if len(lines) != 2 or set(lines) != {f'{digest}  {name}' for name, digest in expected.items()}:
        raise ValueError('SHA-256 checksum mismatch: video or manifest altered or checksum missing.')
    record = manifest['output']
    if record['filename'] != output.name or record['sha256'] != expected[output.name] or record['size_bytes'] != output.stat().st_size:
        raise ValueError('Manifest does not match the video.')
    return manifest


def command_verify(args: argparse.Namespace) -> None:
    manifest = verify_production(expand_path(args.output))
    log('[Verify] Video and manifest SHA-256 integrity: PASS against local checksums.')
    log(f"[Verify] Production ID: {manifest['production_id']}")
    log('[Verify] This does not authenticate the producer or certify visual safety.')


class LightCraftRenderer:
    def __init__(self, paths: Sequence[Path], job: RenderJob):
        self.paths = list(paths)
        self.job = job
        self._validate_job()
        self.input_snapshot = ProtocolEnforcement.snapshot_inputs(job, self.paths)
        if job.hard_strobe and not job.hard_strobe_confirmed:
            job.hard_strobe_confirmed = confirm_hard_strobe(True)

        cfg = TranceConfig.for_profile(
            job.profile,
            len(self.paths),
            job.submodes,
            seed=job.seed,
            hard_strobe=job.hard_strobe,
        )
        cfg.safety_limit = job.safety_limit
        self.suppressed_submodes = {}
        if "echo" in cfg.submodes and job.safety_limit:
            cfg.submodes.remove("echo")
            self.suppressed_submodes["echo"] = "recursive echo disabled in safety mode for seek-independent targets"
            log("[Safety] Recursive echo requested but disabled in safety mode; recorded in manifest.")
        if job.profile_json:
            with job.profile_json.open(encoding="utf-8") as handle:
                overrides = json.load(handle)
            allowed = set(PROFILE_SETTINGS[job.profile])
            if not isinstance(overrides, dict) or set(overrides) - allowed:
                raise ValueError("Profile JSON must contain only visual profile keys.")
            for key, value in overrides.items():
                if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid profile value: {key}")
                if key == "geometry_layers":
                    value = min(max(1, int(value)), max(1, len(self.paths)))
                setattr(cfg, key, value)
        self.cfg = cfg

        self.audio_state = SacredAnalyzer.load_audio(job.audio_path, job.duration_limit)
        self.analyzer = SacredAnalyzer(
            self.audio_state,
            audio_path=job.audio_path,
            enable_lyrics=job.enable_lyrics,
            enable_structure=True,
        )
        detected = f"{self.analyzer.bpm:.3f}" if self.analyzer.tempo_detected else "120 (fallback; no reliable detection)"
        log(f"[Breath] Detected BPM: {detected}")
        if job.interactive_breath:
            bpm_raw = ask("BPM override, blank uses detected tempo", "")
            job.bpm = float(bpm_raw) if bpm_raw else job.bpm
            bpm = job.bpm if job.bpm is not None else self.analyzer.bpm
            needed = 10 + 68 * 60 / bpm if bpm > 0 else float("inf")
            log(f"[Breath] Full Opening needs {needed:.3f}s; default begins at 0. Closing cue marks its START.")
            if job.opening_enabled:
                raw = ask("Way-open END / lyrics start in source seconds, blank starts Opening at zero", "")
                job.way_open_end_time = float(raw) if raw else None
            if job.closing_enabled:
                raw = ask("Way-close / lyrics END in source seconds, blank near audio end", "")
                job.way_close_time = float(raw) if raw else None
            self._validate_job()
        self.breath_director = BreathDirector(
            job.bpm if job.bpm is not None else self.analyzer.bpm,
            self.audio_state.duration_s, job.way_open_end_time, job.way_close_time,
            opening=job.opening_enabled, closing=job.closing_enabled, seed=job.seed)
        self.content_duration = self.breath_director.duration
        self.timeline_checks = ProtocolEnforcement.validate_timeline(job, self.breath_director, self.audio_state.duration_s)
        if self.content_duration > self.audio_state.duration_s + 0.001:
            log(f"[Breath] Adding {self.content_duration - self.audio_state.duration_s:.3f}s of silent visuals "
                "to finish the full ceremony; no stanza or closing is clipped.")
        log(f"[Breath] Opening {self.breath_director.open_start:.3f}–{self.breath_director.open_end:.3f}s; "
            f"closing cue {self.breath_director.close_start:.3f}s (disabled markers may show inf).")
        self.generator = SVGVisualGenerator(job.width, job.height, self.paths, job.trance_mode, cfg,
                                            fps=job.fps, breath_director=self.breath_director)
        self._safe_cache: OrderedDict = OrderedDict()
        self._card_cache: Dict[bool, np.ndarray] = {}

    def _validate_job(self) -> None:
        ProtocolEnforcement.validate_job(self.job, self.paths)

    def _raw_frame(self, t: float) -> np.ndarray:
        params = self.analyzer.params_at(t, self.job.fps)
        return self.generator.make_frame(t, params)

    def make_frame(self, t: float) -> np.ndarray:
        """Source-relative ceremony frame; safety applies to ALL combined effects.

        Two target images per second, eased interpolation, no unsynchronized
        independent flashes. Safety mode deliberately disables recursive echo
        so target images and random-access previews are deterministic.
        Not a substitute for evaluating flash area, red flashes, or patterns.
        """
        t = max(0.0, min(float(t), self.content_duration))
        if self.job.safety_limit:
            tick = int(math.floor(t * SAFE_TARGET_HZ))
            for index in (tick, tick + 1):
                if index not in self._safe_cache:
                    self.generator.prev_frame = None
                    self._safe_cache[index] = self._raw_frame(min(index / SAFE_TARGET_HZ, self.content_duration))
                self._safe_cache.move_to_end(index)
            while len(self._safe_cache) > 3:
                self._safe_cache.popitem(last=False)
            blend = ease_in_out_sine(t * SAFE_TARGET_HZ - tick)
            frame = np.clip(self._safe_cache[tick].astype(np.float32) * (1 - blend)
                            + self._safe_cache[tick + 1].astype(np.float32) * blend, 0, 235).astype(np.uint8)
        else:
            frame = self._raw_frame(t)
        if self.job.hard_strobe and self.job.hard_strobe_confirmed and self.job.trance_mode:
            # The only safety bypass: explicitly confirmed black-frame strobe.
            hit = ("subharmonic" in self.job.submodes and int(t * self.job.fps + 1e-6) % 8 == 0)
            hit |= ("veil" in self.job.submodes and t % 1.7 < 1 / self.job.fps)
            if hit:
                frame = np.zeros_like(frame)
        return frame

    def _font(self, size: int) -> Any:
        for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def _draw_alchemical_brand(self, draw: Any, w: int, h: int) -> None:
        """Vector sigils avoid missing-glyph boxes on systems without alchemy fonts."""
        size = max(8, int(min(w, h) * 0.023))
        font = self._font(size)
        left, right = f"{APP_NAME} v", APP_VERSION_NUMBER
        lb, rb = draw.textbbox((0, 0), left, font=font), draw.textbbox((0, 0), right, font=font)
        lw, rw = lb[2] - lb[0], rb[2] - rb[0]
        unit = max(5, size)
        x = (w - lw - rw - 4 * unit) / 2
        y = h * 0.85
        color = (108, 106, 130)
        draw.text((x - lb[0], y - lb[1]), left, fill=color, font=font)
        start = x + lw + unit * 0.5
        stroke = max(1, size // 11)
        for index in range(3):
            cx, cy = start + index * unit * 1.15 + unit * 0.35, y + unit * 0.35
            r = unit * 0.27
            if index == 0:  # 🜍 Sulfur: triangle over cross.
                draw.line([(cx, cy-r), (cx-r, cy+r*.4), (cx+r, cy+r*.4), (cx, cy-r)], fill=color, width=stroke)
                draw.line((cx, cy+r*.4, cx, cy+r*1.6), fill=color, width=stroke)
                draw.line((cx-r*.5, cy+r, cx+r*.5, cy+r), fill=color, width=stroke)
            elif index == 1:  # 🜔 Salt: bisected circle.
                draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=color, width=stroke)
                draw.line((cx-r, cy, cx+r, cy), fill=color, width=stroke)
            else:  # ☿ Mercury: horns, circle, cross.
                draw.ellipse((cx-r, cy-r*.7, cx+r, cy+r*1.3), outline=color, width=stroke)
                draw.arc((cx-r, cy-r*1.8, cx+r, cy-r*.1), 0, 180, fill=color, width=stroke)
                draw.line((cx, cy+r*1.3, cx, cy+r*2.3), fill=color, width=stroke)
                draw.line((cx-r*.5, cy+r*1.8, cx+r*.5, cy+r*1.8), fill=color, width=stroke)
        draw.text((start + 3.5 * unit - rb[0], y - rb[1]), right, fill=color, font=font)

    def _card(self, t: float, ending: bool = False) -> np.ndarray:
        if ending not in self._card_cache:
            w, h = self.job.width, self.job.height
            image = Image.new("RGB", (w, h), (5, 7, 14))
            draw = ImageDraw.Draw(image)
            radius = int(min(w, h) * 0.33)
            for offset in (0, 8, 24):
                r = radius + offset
                draw.ellipse((w // 2-r, h // 2-r, w // 2+r, h // 2+r), outline=(44, 40, 60), width=1)
            lines = [(self.job.project_title, 0.42, 0.075, (225, 211, 175)),
                     ("The Way Returns" if ending else self.job.intention, 0.55, 0.035, (164, 167, 185)),
                     (self.job.credit, 0.68, 0.028, (130, 132, 151))]
            if ending:
                lines.append(("Sulfur / Salt / Mercury", 0.91, 0.023, (108, 106, 130)))
                self._draw_alchemical_brand(draw, w, h)
            for text, y, scale, color in lines:
                if not text:
                    continue
                size = max(8, int(min(w, h) * scale))
                font = self._font(size)
                # Fit long title/intention/credit rather than letting it clip.
                while draw.textbbox((0, 0), text, font=font)[2] > w * 0.90 and size > 8:
                    size -= 1
                    font = self._font(size)
                box = draw.textbbox((0, 0), text, font=font)
                draw.text(((w - (box[2] - box[0])) / 2 - box[0], h * y - box[1]), text, fill=color, font=font)
            self._card_cache[ending] = np.asarray(image)
        duration = self.job.card_duration
        fade = min(1.5, duration / 2)
        opacity = ease_in_out_sine(min(t / max(fade, 1e-9), (duration - t) / max(fade, 1e-9), 1))
        return (self._card_cache[ending].astype(np.float32) * opacity).astype(np.uint8)

    def _video_frame(self, t: float) -> np.ndarray:
        card = self.job.card_duration
        if t < card:
            return self._card(t)
        local = t - card
        if local >= self.content_duration:
            return self._card(local - self.content_duration, ending=True)
        frame = self.make_frame(local)
        # Fade content across black card boundaries to avoid cut flashes.
        if card > 0:
            fade = min(1.0, self.content_duration / 2)
            opacity = ease_in_out_sine(min(local / fade, (self.content_duration - local) / fade, 1))
            frame = (frame.astype(np.float32) * opacity).astype(np.uint8)
        return frame

    def save_preview(self, output_path: Path, preview_time: Optional[float] = None) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if preview_time is None:
            preview_time = min(8.0, max(0.0, self.audio_state.duration_s * 0.33))

        self.generator.prev_frame = None
        self._safe_cache.clear()
        frame = self.make_frame(float(preview_time))
        Image.fromarray(frame).save(output_path)
        log(f"[Preview] Saved: {output_path}")

    def render_video(self) -> None:
        ensure_moviepy()
        ProtocolEnforcement.validate_job(self.job, self.paths)
        ProtocolEnforcement.validate_timeline(self.job, self.breath_director, self.audio_state.duration_s)
        ProtocolEnforcement.assert_inputs_unchanged(self.input_snapshot)
        if not find_ffmpeg() or not shutil.which("ffprobe"):
            raise RuntimeError("System ffmpeg and ffprobe are required for encoded-media verification.")
        log(SEIZURE_WARNING)
        log(f"[Safety] {'ON: limited visual targets' if self.job.safety_limit else 'OFF: unrestricted effects'}; external review not performed.")
        log(f"[Render] Requested submodes: {', '.join(sorted(self.job.submodes)) or 'none'}")
        log(f"[Render] Configured submodes after safety policy: {', '.join(sorted(self.cfg.submodes)) or 'none'}")
        self.generator.prev_frame = None
        self._safe_cache.clear()
        output = self.job.output_path
        output.parent.mkdir(parents=True, exist_ok=True)
        total_duration = self.content_duration + 2 * self.job.card_duration
        video = None
        source_audio = None
        actual_codec = None
        attach_audio = bool(self.job.keep_audio and self.audio_state.real_audio)
        with tempfile.TemporaryDirectory(prefix=".lightcraft-", dir=output.parent) as stage:
            staged_video = Path(stage) / output.name
            try:
                video = VideoClip(self._video_frame, duration=total_duration)
                self.generator.prev_frame = None
                self._safe_cache.clear()
                if attach_audio:
                    source_audio = AudioFileClip(str(self.audio_state.source_path))
                    audio_clip = source_audio.subclip(0, min(self.audio_state.duration_s, float(source_audio.duration)))
                    audio_clip = audio_clip.set_start(self.job.card_duration)
                    video = video.set_audio(CompositeAudioClip([audio_clip]).set_duration(total_duration))
                codec, ffmpeg_params, encoder_label = choose_encoder(
                    prefer_hevc=self.job.prefer_hevc, force_cpu=self.job.force_cpu_encode,
                    force_gpu=self.job.force_gpu_encode, min_vram_mb=self.job.min_vram_mb)
                bitrate = "12000k" if max(self.job.width, self.job.height) < 3000 else "24000k"
                log(f"[Encoder] Selected: {encoder_label}")
                kwargs = {"fps": self.job.fps, "codec": codec, "bitrate": bitrate,
                          "preset": "medium", "threads": 4, "ffmpeg_params": ffmpeg_params, "logger": "bar"}
                if codec != "libx264":
                    kwargs.pop("bitrate", None)
                    kwargs.pop("preset", None)
                if attach_audio:
                    kwargs["audio_codec"] = "aac"
                    kwargs["temp_audiofile"] = str(Path(stage) / "audio-temp.m4a")
                else:
                    kwargs["audio"] = False
                try:
                    video.write_videofile(str(staged_video), **kwargs)
                    actual_codec = codec
                except Exception as exc:
                    if codec == "libx264":
                        raise
                    log(f"[Encoder] GPU encode failed: {exc}; falling back to CPU libx264.")
                    self.generator.prev_frame = None
                    self._safe_cache.clear()
                    kwargs.update(codec="libx264", bitrate=bitrate, preset="medium", ffmpeg_params=["-pix_fmt", "yuv420p"])
                    video.write_videofile(str(staged_video), **kwargs)
                    actual_codec = "libx264"
            finally:
                if video is not None:
                    video.close()
                if source_audio is not None:
                    source_audio.close()
            log("[Verify] Checking encoded media (not flash/pattern safety)...")
            media = ProtocolEnforcement.verify_media(staged_video, self.job, total_duration, attach_audio)
            ProtocolEnforcement.assert_inputs_unchanged(self.input_snapshot)
            manifest = build_production_manifest(self, staged_video, media, actual_codec)
            staged_manifest = manifest_path(staged_video)
            staged_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            staged_checksums = checksum_path(staged_video)
            staged_checksums.write_text(f"{manifest['output']['sha256']}  {output.name}\n{sha256_file(staged_manifest)}  {manifest_path(output).name}\n", encoding="utf-8")
            # Each rename is atomic; the three-file set is not a transaction.
            # Verification detects mismatched or incomplete sets after interruption.
            os.replace(staged_video, output)
            os.replace(staged_manifest, manifest_path(output))
            os.replace(staged_checksums, checksum_path(output))
        verify_production(output)
        log(f"[Done] Technical verification passed: {output}")
        log(f"[Manifest] {manifest_path(output)}")
        log(f"[SHA-256] {checksum_path(output)}")
        log("[Safety] External flash/pattern assessment NOT PERFORMED. Review encoded output before sharing.")


# --------------------------------------------------
# CLI builders
# --------------------------------------------------

def resolution_from_key(key: str) -> Tuple[int, int, str]:
    if key not in RESOLUTIONS:
        raise ValueError(f"Unknown resolution '{key}'. Options: {', '.join(RESOLUTIONS)}")
    return RESOLUTIONS[key]


def build_job_from_args(args: argparse.Namespace, preview: bool = False) -> Tuple[List[Path], RenderJob]:
    geometry_dir = expand_path(args.geometry_dir) if getattr(args, "geometry_dir", None) else GEOMETRY_DIR
    geometry = GeometryLibrary(geometry_dir)
    paths = geometry.scan()

    width, height, label = resolution_from_key(args.resolution)
    log(f"[Resolution] {label}: {width}x{height}")

    audio_path = expand_path(args.audio) if getattr(args, "audio", None) else None

    output_raw = getattr(args, "output", None)
    if output_raw:
        output_path = expand_path(output_raw)
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / ("LightCraft_preview.png" if preview else "LightCraft_render.mp4")

    if preview and output_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        output_path = output_path.with_suffix(".png")
    if not preview and output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")

    submodes = parse_submodes(getattr(args, "submodes", "all"))

    job = RenderJob(
        audio_path=audio_path,
        output_path=output_path,
        geometry_dir=geometry_dir,
        width=width,
        height=height,
        fps=int(getattr(args, "fps", RENDER_FPS)),
        profile=getattr(args, "profile", "deep_trance"),
        submodes=submodes,
        trance_mode=not bool(getattr(args, "no_trance", False)),
        hard_strobe=bool(getattr(args, "hard_strobe", False)),
        seed=int(getattr(args, "seed", 42)),
        duration_limit=float(args.duration_limit) if getattr(args, "duration_limit", None) is not None else None,
        keep_audio=not bool(getattr(args, "no_audio", False)),
        prefer_hevc=bool(getattr(args, "prefer_hevc", False)),
        force_cpu_encode=bool(getattr(args, "cpu_encode", False)),
        force_gpu_encode=bool(getattr(args, "force_gpu_encode", False)),
        min_vram_mb=int(getattr(args, "min_vram_mb", DEFAULT_MIN_VRAM_MB) or DEFAULT_MIN_VRAM_MB),
        enable_lyrics=bool(getattr(args, "lyrics", False)),
        safety_limit=args.safety,
        bpm=args.bpm,
        way_open_end_time=args.way_open_end_time,
        way_close_time=args.way_close_time,
        opening_enabled=not args.no_opening,
        closing_enabled=not args.no_closing,
        project_title=args.title,
        intention=args.intention,
        credit=args.credit,
        card_duration=args.card_duration,
        profile_json=expand_path(args.profile_json) if args.profile_json else None,
    )

    return paths, job


def command_diagnose(args: argparse.Namespace) -> None:
    geometry_dir = expand_path(args.geometry_dir) if getattr(args, "geometry_dir", None) else GEOMETRY_DIR

    log(f"{APP_NAME} v{APP_VERSION}")
    log("")
    log("[Python]")
    log(f"  Version: {sys.version.split()[0]}")
    log(f"  Path:    {sys.executable}")
    log("")
    log("[Paths]")
    log(f"  Base:     {BASE_DIR}")
    log(f"  Geometry: {geometry_dir} {'[OK]' if geometry_dir.is_dir() else '[MISSING]'}")
    log(f"  Output:   {OUTPUT_DIR}")
    log("")
    log("[Dependencies]")
    log(f"  Pillow/CairoSVG stack: {'OK' if HAS_SVG else 'MISSING'}")
    log(f"  MoviePy:             {'OK' if HAS_MOVIEPY else 'MISSING'}")
    log(f"  Librosa:             {'OK' if HAS_LIBROSA else 'MISSING / optional'}")
    log(f"  Whisper:             {'OK' if HAS_WHISPER else 'MISSING / optional'}")
    log(f"  Torch:               {'OK' if HAS_TORCH else 'MISSING / optional'}")
    log(f"  FFmpeg:              {find_ffmpeg() or 'MISSING'}")
    log(f"  FFprobe:             {shutil.which('ffprobe') or 'MISSING'}")
    log("")
    log("[GPU / Encoder]")
    report = nvidia_gpu_report()
    if report:
        for gpu in report:
            log(f"  NVIDIA: {gpu['name']} | {gpu['memory_total_mb']} MB")
    else:
        log("  NVIDIA: no nvidia-smi report")
    log(f"  h264_nvenc: {'YES' if ffmpeg_supports_encoder('h264_nvenc') else 'NO'}")
    log(f"  hevc_nvenc: {'YES' if ffmpeg_supports_encoder('hevc_nvenc') else 'NO'}")
    codec, _, label = choose_encoder(
        prefer_hevc=bool(getattr(args, "prefer_hevc", False)),
        force_cpu=False,
        force_gpu=False,
        min_vram_mb=int(getattr(args, "min_vram_mb", DEFAULT_MIN_VRAM_MB) or DEFAULT_MIN_VRAM_MB),
    )
    log(f"  Auto encoder choice: {label} ({codec})")
    log("")
    log("[Profiles]")
    log(f"  {', '.join(PROFILES)}")
    log("[Sub-trance modes]")
    log(f"  {', '.join(SUBTRANCE_MODES)}")
    log("")

    if geometry_dir.is_dir():
        try:
            paths = GeometryLibrary(geometry_dir).scan()
            log("[Geometry files]")
            for path in paths:
                log(f"  - {path.name}")
        except Exception as exc:
            log(f"[Geometry] Problem: {exc}")


def command_list(args: argparse.Namespace) -> None:
    geometry_dir = expand_path(args.geometry_dir) if getattr(args, "geometry_dir", None) else GEOMETRY_DIR
    paths = GeometryLibrary(geometry_dir).scan()
    log(f"[Geometry] Folder: {geometry_dir}")
    for idx, path in enumerate(paths, 1):
        log(f"[{idx:02d}] {path.name}")


def command_preview(args: argparse.Namespace) -> None:
    paths, job = build_job_from_args(args, preview=True)
    job.hard_strobe_confirmed = confirm_hard_strobe(job.hard_strobe)
    renderer = LightCraftRenderer(paths, job)
    renderer.save_preview(job.output_path, preview_time=float(args.preview_time) if args.preview_time is not None else None)


def command_render(args: argparse.Namespace) -> None:
    paths, job = build_job_from_args(args, preview=False)
    job.hard_strobe_confirmed = confirm_hard_strobe(job.hard_strobe)
    renderer = LightCraftRenderer(paths, job)
    renderer.render_video()


def ask(prompt: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    return raw if raw else (default or "")


def command_interactive(args: argparse.Namespace) -> None:
    log(f"=== {APP_NAME} v{APP_VERSION} ===")
    log("Interactive mode. Blank answers use sane defaults.")
    log("")

    geometry_dir = expand_path(getattr(args, "geometry_dir", "") or GEOMETRY_DIR)
    paths = GeometryLibrary(geometry_dir).scan()

    audio_raw = ask("Audio file path, blank for synthetic motion", "")
    audio_path = expand_path(audio_raw) if audio_raw else None

    log("")
    log("Resolution options:")
    keys = list(RESOLUTIONS.keys())
    for i, key in enumerate(keys, 1):
        w, h, label = RESOLUTIONS[key]
        log(f"  [{i}] {key} — {w}x{h} {label}")
    while True:
        res_choice = ask("Resolution number or key", str(keys.index("hd") + 1))
        if res_choice in keys:
            resolution_key = res_choice
            break
        if res_choice.isdigit() and 1 <= int(res_choice) <= len(keys):
            resolution_key = keys[int(res_choice) - 1]
            break
        log("Choose a listed resolution number or name.")
    width, height, _label = RESOLUTIONS[resolution_key]
    fps = int(ask("Frames per second", str(RENDER_FPS)))
    title = ask("Project title", "LightCraft")
    intention = ask("Subtitle / intention (optional)", "")
    credit = ask("Credit line (optional)", "")
    card_duration = CARD_DURATION_S
    log("Title and end cards: 7 seconds each. Middle: unmetered.")
    opening_enabled = ask("Include complete Opening The Way? Y/n", "Y").lower() not in ("n", "no")
    closing_enabled = ask("Include once-only closing? Y/n", "Y").lower() not in ("n", "no")
    safety = ask("Safety mode (all other visual targets below 3 Hz)? Y/n", "Y").lower() not in ("n", "no")
    log("Breathing is optional: never strain, force full exhalation, or hold if uncomfortable.")

    out_default = str(OUTPUT_DIR / "LightCraft_render.mp4")
    output_raw = ask("Output mp4", out_default)
    output_path = expand_path(output_raw)
    if output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")

    log("")
    log("Profiles:")
    for i, profile in enumerate(PROFILES, 1):
        log(f"  [{i}] {profile}")
    profile_choice = ask("Profile number", str(PROFILES.index("deep_trance") + 1))
    try:
        profile = PROFILES[int(profile_choice) - 1]
    except Exception:
        profile = "deep_trance"

    trance_raw = ask("Trance mode? Y/n", "Y").lower()
    trance_mode = trance_raw not in ("n", "no", "0", "false")

    while True:
        try:
            submodes = parse_submodes(ask("Submodes comma list, 'all', or 'none'", "all"))
            break
        except ValueError as exc:
            log(f"[Input] {exc}")

    strobe_raw = ask("Hard strobe mode? y/N", "N").lower()
    hard_strobe = strobe_raw in ("y", "yes", "1", "true")
    strobe_confirmed = confirm_hard_strobe(hard_strobe)

    hevc_raw = ask("Prefer HEVC/H.265 NVENC if available? y/N", "N").lower()
    prefer_hevc = hevc_raw in ("y", "yes", "1", "true")

    cpu_raw = ask("Force CPU encode? y/N", "N").lower()
    force_cpu = cpu_raw in ("y", "yes", "1", "true")

    min_vram_raw = ask("Minimum VRAM MB for automatic GPU encoding", str(DEFAULT_MIN_VRAM_MB))
    try:
        min_vram = int(min_vram_raw)
    except Exception:
        min_vram = DEFAULT_MIN_VRAM_MB

    limit_raw = ask("Duration limit seconds for test render, blank for full", "")
    try:
        duration_limit = float(limit_raw) if limit_raw else None
    except Exception:
        duration_limit = None

    job = RenderJob(
        audio_path=audio_path,
        output_path=output_path,
        geometry_dir=geometry_dir,
        width=width,
        height=height,
        fps=fps,
        profile=profile,
        submodes=submodes,
        trance_mode=trance_mode,
        hard_strobe=hard_strobe,
        seed=42,
        duration_limit=duration_limit,
        keep_audio=True,
        prefer_hevc=prefer_hevc,
        force_cpu_encode=force_cpu,
        force_gpu_encode=False,
        min_vram_mb=min_vram,
        enable_lyrics=False,
        safety_limit=safety,
        hard_strobe_confirmed=strobe_confirmed,
        project_title=title,
        intention=intention,
        credit=credit,
        card_duration=card_duration,
        opening_enabled=opening_enabled,
        closing_enabled=closing_enabled,
        interactive_breath=True,
    )

    renderer = LightCraftRenderer(paths, job)
    renderer.render_video()


def add_shared_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--safety", action=argparse.BooleanOptionalAction, default=True,
                        help="Rate-limit all non-strobe visual targets below 3 Hz (default on).")
    parser.add_argument("--bpm", type=float, help="Global BPM override (otherwise detected from audio).")
    parser.add_argument("--way-open-end-time", "--lyrics-start", dest="way_open_end_time", type=float,
                        help="Source seconds when the fourth Opening stanza ENDS.")
    parser.add_argument("--way-close-time", "--lyrics-end", dest="way_close_time", type=float,
                        help="Source seconds when the once-only 16-second closing STARTS.")
    parser.add_argument("--no-opening", action="store_true", help="Omit Opening; useful for short tests.")
    parser.add_argument("--no-closing", action="store_true", help="Omit the fixed closing cycle.")
    parser.add_argument("--title", default="LightCraft", help="Project title on both cards.")
    parser.add_argument("--intention", "--subtitle", default="", help="Optional title subtitle / intention.")
    parser.add_argument("--credit", default="", help="Optional credit line on both cards.")
    parser.add_argument("--card-duration", type=float, default=CARD_DURATION_S, help="7 seconds per bookend; overrides only with --no-opening --no-closing.")
    parser.add_argument("--profile-json", help="Optional JSON visual profile overrides (no safety overrides).")
    parser.add_argument("--audio", help="Audio file path. Omit for synthetic visual motion.")
    parser.add_argument("--output", help="Output file path.")
    parser.add_argument("--geometry-dir", default=str(GEOMETRY_DIR), help="Folder containing SVG geometry assets.")
    parser.add_argument("--resolution", choices=sorted(RESOLUTIONS.keys()), default="hd", help="Render resolution.")
    parser.add_argument("--fps", type=int, default=RENDER_FPS, help="Frames per second.")
    parser.add_argument("--profile", choices=PROFILES, default="deep_trance", help="Visual/trance profile.")
    parser.add_argument("--submodes", default="all", help="Comma list of submodes, or 'all' / 'none'. Unknown names are errors.")
    parser.add_argument("--no-trance", action="store_true", help="Disable trance/ascension behaviors.")
    parser.add_argument("--hard-strobe", action="store_true", help="Request hazardous black-frame strobe; requires a live terminal confirmation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic fields.")
    parser.add_argument("--duration-limit", type=float, help="Load at most this many source seconds; cards and complete breathing may extend output.")
    parser.add_argument("--no-audio", action="store_true", help="Do not attach source audio to video.")
    parser.add_argument("--prefer-hevc", action="store_true", help="Prefer HEVC/H.265 NVENC over H.264 NVENC when available.")
    parser.add_argument("--cpu-encode", action="store_true", help="Force CPU libx264 encoding.")
    parser.add_argument("--force-gpu-encode", action="store_true", help="Try GPU encoder even if nvidia-smi/VRAM check fails.")
    parser.add_argument("--min-vram-mb", type=int, default=DEFAULT_MIN_VRAM_MB, help="Minimum VRAM for automatic GPU encoding.")
    parser.add_argument("--lyrics", action="store_true", help="Enable optional Whisper lyric/structure analysis.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} v{APP_VERSION} — Sulfur / Salt / Mercury"
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} v{APP_VERSION} ({APP_STATUS})")
    parser.add_argument("--debug", action="store_true", help="Re-raise errors with full traceback.")
    sub = parser.add_subparsers(dest="command")

    p_diag = sub.add_parser("diagnose", help="Check dependencies, folders, SVGs, GPU, and encoder path.")
    p_diag.add_argument("--geometry-dir", default=str(GEOMETRY_DIR))
    p_diag.add_argument("--prefer-hevc", action="store_true")
    p_diag.add_argument("--min-vram-mb", type=int, default=DEFAULT_MIN_VRAM_MB)
    p_diag.set_defaults(func=command_diagnose)

    p_list = sub.add_parser("list", help="List compatible SVG files.")
    p_list.add_argument("--geometry-dir", default=str(GEOMETRY_DIR))
    p_list.set_defaults(func=command_list)

    p_preview = sub.add_parser("preview", help="Render one still preview PNG.")
    add_shared_render_args(p_preview)
    p_preview.add_argument("--preview-time", type=float, default=None, help="Preview timestamp in seconds.")
    p_preview.set_defaults(func=command_preview)

    p_render = sub.add_parser("render", help="Render an MP4.")
    add_shared_render_args(p_render)
    p_render.set_defaults(func=command_render)

    p_verify = sub.add_parser("verify", help="Verify video and manifest SHA-256 integrity (not safety).")
    p_verify.add_argument("--output", required=True, help="Existing MP4 with adjacent manifest and checksum files.")
    p_verify.set_defaults(func=command_verify)

    p_interactive = sub.add_parser("interactive", help="Guided terminal prompts.")
    p_interactive.add_argument("--geometry-dir", default=str(GEOMETRY_DIR))
    p_interactive.set_defaults(func=command_interactive)

    for command_parser in (p_diag, p_list, p_preview, p_render, p_verify, p_interactive):
        command_parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                                    help="Re-raise errors with full traceback.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    log(SEIZURE_WARNING)

    if not hasattr(args, "func"):
        # Default to interactive mode when no command is given.
        args.command = "interactive"
        args.geometry_dir = str(GEOMETRY_DIR)
        try:
            command_interactive(args)
            return 0
        except KeyboardInterrupt:
            log("\n[Stopped] Interrupted by user.")
            return 130
        except Exception as exc:
            if args.debug:
                raise
            log(f"[ERROR] {exc}")
            return 1

    try:
        args.func(args)
        return 0
    except KeyboardInterrupt:
        log("\n[Stopped] Interrupted by user.")
        return 130
    except Exception as exc:
        if args.debug:
            raise
        log(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
