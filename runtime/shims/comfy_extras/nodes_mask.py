"""Mask helpers used by packs (written for the bridge)."""
import torch


def composite(destination, source, x, y, mask=None, multiplier=8, resize_source=False):
    """Paste ``source`` onto ``destination`` (both B,C,H,W) at (x, y), blended by an optional mask."""
    source = source.to(destination.device)
    if resize_source:
        source = torch.nn.functional.interpolate(source, size=destination.shape[-2:], mode="bilinear")
    if source.shape[0] != destination.shape[0]:
        repeats = -(-destination.shape[0] // source.shape[0])
        source = source.repeat(repeats, 1, 1, 1)[:destination.shape[0]]
    x = max(-source.shape[3] * multiplier, min(x, destination.shape[3] * multiplier))
    y = max(-source.shape[2] * multiplier, min(y, destination.shape[2] * multiplier))
    left, top = x // multiplier, y // multiplier
    right, bottom = left + source.shape[3], top + source.shape[2]
    if mask is None:
        mask = torch.ones_like(source)
    else:
        mask = mask.to(destination.device, copy=True)
        mask = torch.nn.functional.interpolate(mask.reshape(-1, 1, mask.shape[-2], mask.shape[-1]),
                                               size=source.shape[-2:], mode="bilinear")
        if mask.shape[0] != source.shape[0]:
            repeats = -(-source.shape[0] // mask.shape[0])
            mask = mask.repeat(repeats, 1, 1, 1)[:source.shape[0]]
    # Part of the source that falls inside the destination.
    visible_x0, visible_y0 = max(0, -left), max(0, -top)
    visible_x1 = source.shape[3] - max(0, right - destination.shape[3])
    visible_y1 = source.shape[2] - max(0, bottom - destination.shape[2])
    if visible_x1 <= visible_x0 or visible_y1 <= visible_y0:
        return destination
    mask = mask[:, :, visible_y0:visible_y1, visible_x0:visible_x1]
    portion = source[:, :, visible_y0:visible_y1, visible_x0:visible_x1]
    dx0, dy0 = left + visible_x0, top + visible_y0
    dx1, dy1 = dx0 + portion.shape[3], dy0 + portion.shape[2]
    region = destination[:, :, dy0:dy1, dx0:dx1]
    destination[:, :, dy0:dy1, dx0:dx1] = mask * portion + (1 - mask) * region
    return destination
