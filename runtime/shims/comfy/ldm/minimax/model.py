"""``comfy.ldm.minimax.model`` surface for ComfyUI packs, built on SpaghUI's native H3 geometry.

Positions come from SpaghUI's own H3 code: ``target_positions`` for the text and
target streams and ``reference_layout`` for image/video/audio references. The
bridge only adds keyframe conditions, placed after the text at any pixel frame
of the target timeline, so they can coexist with references. The layout takes
no ``frame_count`` argument: ComfyUI packs read that as "interior anchors are
supported natively" and install no patch.
"""
import torch

from diffusion.minimax_h3.guides import VISUAL_GUIDE_TIME
from diffusion.minimax_h3.media_references import LatentReference, reference_layout
from diffusion.minimax_h3.model import target_positions

# Facts of the H3 latent format, exposed under the names packs import.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)       # pixel frames covered by successive latent frames
FRAME_RESCALE = 40.0 / 24.0             # one pixel frame in 40 Hz audio-latent time units
VISUAL_COND_TIMESTEP = VISUAL_GUIDE_TIME
AUDIO_COND_TIMESTEP = 1.0


def pixel_offset(latent_index):
    """First pixel frame of a latent frame: 0, 1, 5, 9, 13, 17, 18, 22 ..."""
    cycle, phase = divmod(int(latent_index), 5)
    return 17 * cycle + (4 * phase - 3 if phase else 0)


def _video_t_spans(n):
    """Time span of each of ``n`` latent frames, in audio-latent units."""
    return [(pixel_offset(k + 1) - pixel_offset(k)) * FRAME_RESCALE for k in range(n)]


def _to_base(sigma, shift):
    return sigma / (shift - (shift - 1.0) * sigma)


def _from_base(value, shift):
    return shift * value / (1.0 + (shift - 1.0) * value)


def time_shift_sigma(sigma, from_shift, to_shift):
    """Express a sigma of a flow schedule shifted by ``from_shift`` in one shifted by ``to_shift``."""
    return _from_base(_to_base(sigma, from_shift), to_shift)


def _reference(block):
    """ComfyUI ``minimax_refs`` entry -> native reference with placeholder rows (geometry only)."""
    kind = block["kind"]
    audio_t = int(block.get("ref_audio_t", 0) or 0)
    audio_rows = torch.zeros(2 * audio_t, 32) if audio_t > 0 and kind != "image" else None
    if kind == "image":
        shape = (1, 24, 1, int(block["latent_h"]), int(block["latent_w"]))
        native = "image"
    elif kind in ("video", "video_audio"):
        shape = (1, 24, int(block["latent_t"]), int(block["latent_h"]), int(block["latent_w"]))
        native = "video"
    elif kind == "audio":
        return (LatentReference("audio", None, None, audio_rows) if audio_rows is not None else None), kind
    else:
        raise ValueError(f"Unknown MiniMax H3 reference kind {kind!r}.")
    rows = torch.zeros(shape[2] * shape[3] * shape[4] // 4, 96)
    return LatentReference(native, shape, rows, audio_rows), kind


class PackedLayout:
    """Packed H3 sequence: segments ``(start, stop, kind)``, positions ``[S, 3]`` (t, h, w).

    Order: text, keyframe conditions (``cond`` / ``cond_audio``), references
    (``ref_audio`` / ``ref_img``), target ``audio``, target ``video``.
    """

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        video_shape = (1, 24, int(latent_t), int(latent_h), int(latent_w))
        frame_rows = (int(latent_h) // 2) * (int(latent_w) // 2)
        target = target_positions(int(text_len), video_shape, int(audio_t)).double()
        native_refs, ref_segments = [], []
        for index, block in enumerate(refs or ()):
            native, kind = _reference(block)
            if native is None:
                continue
            native_refs.append(native)
            if native.audio_rows is not None:
                ref_segments.append(("ref_audio", len(native.audio_rows), ("ref", index)))
            if native.video_rows is not None:
                ref_segments.append(("ref_img", len(native.video_rows), ("ref", index)))
        if native_refs:
            positions, _ = reference_layout(target, int(text_len), tuple(native_refs))
            positions = positions.double()
        else:
            positions = target
        text_part = positions[:text_len]
        rest = positions[text_len:]
        video_part = positions[-latent_t * frame_rows:]
        audio_part = positions[-latent_t * frame_rows - 2 * audio_t:-latent_t * frame_rows]
        origin = float(video_part[0, 0])
        frame_grid = video_part[:frame_rows, 1:]
        audio_x = (float(audio_part[0, 2]), float(audio_part[audio_t, 2]))
        inserted, key_segments = [], []
        for index, keyframe in enumerate(keyframes or ()):
            start = origin + FRAME_RESCALE * float(keyframe["resolved_frame_index"])
            latent = keyframe.get("latent")
            if latent is not None:
                count = int(latent.shape[2])
                times = torch.tensor([start + FRAME_RESCALE * pixel_offset(k) for k in range(count)],
                                     dtype=torch.float64)
                grid = torch.empty(count, frame_rows, 3, dtype=torch.float64)
                grid[:, :, 0] = times[:, None]
                grid[:, :, 1:] = frame_grid
                inserted.append(grid.reshape(-1, 3))
                key_segments.append(("cond", count * frame_rows, ("keyframe", index)))
            audio = keyframe.get("audio_latent")
            if audio is not None:
                length = int(audio.shape[-1])
                grid = torch.zeros(2, length, 3, dtype=torch.float64)
                grid[:, :, 0] = start + torch.arange(length, dtype=torch.float64)
                grid[0, :, 2], grid[1, :, 2] = audio_x
                inserted.append(grid.reshape(-1, 3))
                key_segments.append(("cond_audio", 2 * length, ("keyframe", index)))
        self.position_ids = torch.cat((text_part, *inserted, rest))
        self.seq_len = int(self.position_ids.shape[0])
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        table = [("text", text_len, None), *key_segments, *ref_segments,
                 ("audio", 2 * audio_t, None), ("video", latent_t * frame_rows, None)]
        self.segments, self.sources, offset = [], [], 0
        for kind, count, source in table:
            self.segments.append((offset, offset + count, kind))
            self.sources.append(source)
            offset += count
        if offset != self.seq_len:
            raise ValueError("Inconsistent MiniMax H3 packed layout.")
