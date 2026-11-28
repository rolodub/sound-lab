"""Browser proxies (decision 0016): which files need one, which profile, and how it is made.

A proxy is a DERIVED asset: content-addressed like any asset, recorded with its lineage
(`derivations`: child = proxy, parent = original, operation "proxy", the profile and the ffmpeg
version) and a `derived` event. Stored on the tower's NVMe (rebuildable), one per content: two
copies of the same sound share one proxy. The original is only read.

Decision (from the library, 2026-11-28): PCM WAV/BWF with 1–2 channels plays in every browser
as it is (≈ 132,700 files): no proxy. Everything else gets one: Pyramix, AIFF (Chrome and
Firefox do not play it), Sound Designer II data forks, multichannel (downmixed to stereo), other
codecs. Profile: AAC-LC 192 kb/s in MP4 (.m4a, faststart), the source's rate up to 48 kHz.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .checksum import digest

DIRECT_EXT = {".wav", ".bwf"}
PROFILE = {"name": "aac192-v1", "codec": "aac", "bitrate": "192k", "max_rate": 48000, "container": "m4a"}


def ffmpeg_version() -> str:
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10).stdout
        return out.split("\n", 1)[0].split(" ")[2]
    except (OSError, IndexError, subprocess.SubprocessError):
        return "unknown"


def needs_proxy(asset: dict) -> str | None:
    """Why a proxy is needed (a short reason), or None when the browser plays the original."""
    if asset.get("media") != "audio":
        return None                      # video proxies: a later profile (NVENC, behind the GPU lease)
    ext, codec, ch = (asset.get("ext") or "").lower(), (asset.get("codec") or "").lower(), asset.get("channels") or 0
    if ext in DIRECT_EXT and codec.startswith("pcm") and 1 <= ch <= 2 and asset.get("container") != "sd2":
        return None
    if asset.get("container") == "pmf" or ext == ".pmf":
        return "pyramix"
    if asset.get("container") == "sd2":
        return "sd2"
    if ch > 2:
        return "multichannel"
    if ext in (".aif", ".aiff", ".aifc") or codec == "sowt":
        return "aiff"
    return "format"


def proxy_path(root: str | Path, asset_id: str) -> Path:
    return Path(root) / asset_id[:2] / f"{asset_id}.{PROFILE['container']}"


def _input_args(asset: dict, src: str, tmp: str) -> tuple[list[str], str | None]:
    """ffmpeg input arguments for the original; a temporary WAV for Pyramix."""
    reason = needs_proxy(asset)
    if reason == "pyramix":
        from .pyramix import to_wav
        wav = os.path.join(tmp, "pmf.wav")
        to_wav(src, wav)
        return ["-i", wav], wav
    if reason == "sd2":                  # raw big-endian PCM described by the resource fork
        fmt = {16: "s16be", 24: "s24be", 8: "s8", 32: "s32be"}.get(asset.get("bits") or 16, "s16be")
        return ["-f", fmt, "-ar", str(asset.get("sample_rate") or 44100), "-ac", str(asset.get("channels") or 1),
                "-i", src], None
    return ["-i", src], None


def make(asset: dict, src: str, out_root: str, timeout: int = 1800) -> dict:
    """Transcode one original into its proxy; verify it; return the proxy's facts."""
    dst = proxy_path(out_root, asset["id"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    rate = min(int(asset.get("sample_rate") or 48000), PROFILE["max_rate"])
    with tempfile.TemporaryDirectory(dir=out_root) as tmp:
        inp, _ = _input_args(asset, src, tmp)
        part = os.path.join(tmp, "proxy.m4a")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *inp, "-vn",
               "-ac", "2" if (asset.get("channels") or 1) >= 2 else "1", "-ar", str(rate),
               "-c:a", PROFILE["codec"], "-b:a", PROFILE["bitrate"], "-movflags", "+faststart", part]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg: {(p.stderr.strip().splitlines() or ['failed'])[-1][:300]}")
        probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=channels",
                                           "-of", "json", part], capture_output=True, text=True, timeout=60).stdout)
        dur = float(probe["format"]["duration"])
        want = asset.get("duration_s")
        if want and abs(dur - want) > max(0.2, want * 0.002):      # AAC adds a few ms of priming
            raise RuntimeError(f"proxy length {dur:.2f} s, original {want:.2f} s")
        h = digest(part)
        shutil.move(part, dst)
    return {"path": str(dst), "blake2b": h, "size": dst.stat().st_size, "duration_s": round(dur, 3),
            "channels": probe["streams"][0].get("channels"), "seconds": round(time.time() - t0, 2),
            "profile": PROFILE["name"], "ffmpeg": ffmpeg_version()}
