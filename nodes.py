from __future__ import annotations

import os
import tempfile
import subprocess
import threading

import numpy as np
import torch
import torchaudio
import imageio_ffmpeg
from fractions import Fraction


# Chunk size for piping raw frames to ffmpeg — keeps peak RAM low
_ENCODE_CHUNK = 32


class SnapsConcatenateVideos:
    """
    Snaps Concatenate Videos (optimised)
    =====================================
    • All 10 video inputs are optional — connect whichever you need.
    • Videos are joined in order 1 → 10.
    • Audio from each clip is preserved and concatenated sample-by-sample.
    • Uses ffmpeg stream-copy concat: no re-encoding, near-zero CPU for the
      join step, and each clip is only in memory long enough to write its
      temp file — all clips are never in RAM at the same time.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {f"video_{i}": ("VIDEO",) for i in range(1, 11)},
        }

    RETURN_TYPES = ("VIDEO", "INT", "FLOAT")
    RETURN_NAMES = ("video", "clip_count", "total_duration")
    FUNCTION = "concatenate"
    CATEGORY = "Snaps/Video"

    # ─────────────────────────────────────────────────────────────────────────

    def concatenate(self, **kwargs):
        from comfy_api.latest import InputImpl, Types

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        # ── 1. Collect connected clips ────────────────────────────────────────
        videos = []
        for i in range(1, 11):
            v = kwargs.get(f"video_{i}", None)
            if v is not None:
                videos.append(v)

        if not videos:
            raise ValueError(
                "[SnapsConcatenateVideos] At least one video input must be connected."
            )

        clip_count = len(videos)
        print(f"[SnapsConcatenateVideos] Concatenating {clip_count} clip(s)…")

        # ── 2. Write each clip to a temp MP4 (one at a time → low peak RAM) ──
        tmp_files: list[str] = []
        first_fps: float | None = None
        first_w: int | None = None
        first_h: int | None = None

        # Audio state
        first_sr: int | None = None
        all_audio_waveforms: list[torch.Tensor | None] = []
        total_frames_expected: int = 0   # track here to pre-allocate later

        try:
            for idx, vid in enumerate(videos):
                comp = vid.get_components()
                frames: torch.Tensor = comp.images   # [N, H, W, C] float32
                clip_fps = float(comp.frame_rate)
                N, H, W, C = frames.shape

                if first_fps is None:
                    first_fps = clip_fps
                    first_h, first_w = H, W
                else:
                    if abs(clip_fps - first_fps) > 0.01:
                        print(
                            f"[SnapsConcatenateVideos] Warning: clip {idx+1} fps={clip_fps:.3f} "
                            f"differs — using first clip fps={first_fps:.3f}."
                        )

                print(
                    f"[SnapsConcatenateVideos]  Clip {idx+1}: "
                    f"{N} frames @ {clip_fps:.3f} fps  ({W}x{H})"
                )

                # ── encode clip → temp file ───────────────────────────────────
                tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                tmp.close()
                tmp_path = tmp.name
                tmp_files.append(tmp_path)

                # Scale to first clip's resolution if needed
                vf = f"scale={first_w}:{first_h}" if (W != first_w or H != first_h) else None

                encode_cmd = [
                    ffmpeg_exe, "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-s", f"{W}x{H}",
                    "-pix_fmt", "rgb24",
                    "-r", str(first_fps),
                    "-i", "pipe:0",
                    "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-preset", "veryfast",
                    "-crf", "18",          # near-lossless
                ]
                if vf:
                    encode_cmd += ["-vf", vf]
                encode_cmd += ["-an", tmp_path]   # -an: no audio in clip files

                proc = subprocess.Popen(
                    encode_cmd,
                    stdin=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )

                # Write frames in chunks to limit peak RAM
                try:
                    for start in range(0, N, _ENCODE_CHUNK):
                        chunk = frames[start: start + _ENCODE_CHUNK]
                        raw = (chunk.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                        proc.stdin.write(raw.tobytes())
                        del chunk, raw          # free immediately
                except Exception as e:
                    print(f"[SnapsConcatenateVideos] Frame write error clip {idx+1}: {e}")
                finally:
                    proc.stdin.close()

                stderr_bytes = proc.stderr.read()
                proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"[SnapsConcatenateVideos] ffmpeg encode error (clip {idx+1}): "
                        f"{stderr_bytes.decode('utf-8', errors='replace')}"
                    )

                # Free the frame tensor as soon as the clip file is written
                total_frames_expected += N
                del frames
                print(f"[SnapsConcatenateVideos]  Clip {idx+1}: written to temp file")

                # ── collect audio (keep in RAM — audio is tiny vs frames) ─────
                audio = comp.audio
                if audio is not None:
                    wf: torch.Tensor = audio["waveform"]
                    sr: int = int(audio["sample_rate"])

                    if wf.dim() == 3:
                        wf = wf.squeeze(0)
                    if wf.dim() == 1:
                        wf = wf.unsqueeze(0)

                    if first_sr is None:
                        first_sr = sr
                    elif sr != first_sr:
                        import torchaudio.transforms as T
                        wf = T.Resample(orig_freq=sr, new_freq=first_sr)(wf)

                    all_audio_waveforms.append(wf)
                    print(
                        f"[SnapsConcatenateVideos]  Clip {idx+1}: "
                        f"audio {wf.shape[-1]} samples @ {sr} Hz"
                    )
                else:
                    # Insert silence for this clip's duration
                    dur = N / first_fps
                    if first_sr is not None:
                        ch = all_audio_waveforms[0].shape[0] if all_audio_waveforms and all_audio_waveforms[0] is not None else 1
                        silence = torch.zeros(ch, int(dur * first_sr))
                        all_audio_waveforms.append(silence)
                    else:
                        all_audio_waveforms.append(None)

            # ── 3. Concat temp files with ffmpeg stream-copy (no re-encode) ───
            concat_list = tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            )
            for p in tmp_files:
                concat_list.write(f"file '{p}'\n")
            concat_list.close()
            concat_list_path = concat_list.name

            final_tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            final_tmp.close()
            final_path = final_tmp.name

            concat_cmd = [
                ffmpeg_exe, "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", concat_list_path,
                "-c", "copy",           # ← stream copy: no re-encode!
                final_path,
            ]
            result = subprocess.run(
                concat_cmd, capture_output=True
            )
            os.unlink(concat_list_path)

            if result.returncode != 0:
                raise RuntimeError(
                    "[SnapsConcatenateVideos] ffmpeg concat error: "
                    + result.stderr.decode("utf-8", errors="replace")
                )
            print("[SnapsConcatenateVideos] Stream-copy concat done.")

            # ── 4. Stream-read final file back frame-by-frame (low RAM) ─────
            #
            # OLD: communicate() → one giant bytes object in RAM (crashes)
            # NEW: pre-allocate output tensor, fill it _ENCODE_CHUNK frames
            #      at a time — peak RAM = tensor + one small chunk buffer
            read_cmd = [
                ffmpeg_exe,
                "-i", final_path,
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "pipe:1",
            ]
            proc_r = subprocess.Popen(
                read_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )

            frame_size = first_h * first_w * 3
            n_frames = total_frames_expected           # known ahead of time
            combined_frames = torch.empty(
                n_frames, first_h, first_w, 3, dtype=torch.float32
            )
            frame_idx = 0

            try:
                while frame_idx < n_frames:
                    to_read = min(_ENCODE_CHUNK, n_frames - frame_idx)
                    data = proc_r.stdout.read(to_read * frame_size)
                    if not data:
                        break
                    got = len(data) // frame_size
                    if got == 0:
                        break
                    chunk_arr = (
                        np.frombuffer(data[:got * frame_size], dtype=np.uint8)
                        .reshape(got, first_h, first_w, 3)
                        .astype(np.float32)
                        / 255.0
                    )
                    combined_frames[frame_idx: frame_idx + got] = torch.from_numpy(chunk_arr)
                    frame_idx += got
                    del data, chunk_arr
            finally:
                proc_r.stdout.close()
                proc_r.wait()
                os.unlink(final_path)

            # Trim if ffmpeg gave fewer frames than expected
            if frame_idx < n_frames:
                combined_frames = combined_frames[:frame_idx]
                n_frames = frame_idx

            total_duration = n_frames / first_fps
            print(
                f"[SnapsConcatenateVideos] Output: {n_frames} frames "
                f"@ {first_fps:.3f} fps = {total_duration:.3f}s"
            )

            # ── 5. Build concatenated audio ───────────────────────────────────
            combined_audio = None
            if first_sr is not None:
                valid = [w for w in all_audio_waveforms if w is not None]
                if valid:
                    max_ch = max(w.shape[0] for w in valid)
                    normalised = [
                        w.expand(max_ch, -1) if w.shape[0] < max_ch else w
                        for w in valid
                    ]
                    combined_wf = torch.cat(normalised, dim=1)  # [C, total_S]
                    combined_audio = {
                        "waveform": combined_wf.unsqueeze(0),
                        "sample_rate": first_sr,
                    }
                    audio_dur = combined_wf.shape[-1] / first_sr
                    print(
                        f"[SnapsConcatenateVideos] Combined audio: "
                        f"{combined_wf.shape[-1]} samples @ {first_sr} Hz = {audio_dur:.3f}s"
                    )

            # ── 6. Build ComfyUI VIDEO output ─────────────────────────────────
            output_video = InputImpl.VideoFromComponents(
                Types.VideoComponents(
                    images=combined_frames,
                    audio=combined_audio,
                    frame_rate=Fraction(first_fps).limit_denominator(10000),
                )
            )

            return (output_video, int(clip_count), float(total_duration))

        finally:
            # Always clean up temp clip files
            for p in tmp_files:
                try:
                    os.unlink(p)
                except OSError:
                    pass


# ── Node registrations ─────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "SnapsConcatenateVideos": SnapsConcatenateVideos,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SnapsConcatenateVideos": "🎬 SNAPS Concatenate Videos",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
