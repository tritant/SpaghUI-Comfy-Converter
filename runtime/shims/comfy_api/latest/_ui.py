"""ComfyUI V3 UI outputs (``comfy_api.latest.ui``): files saved for the node's preview."""
from __future__ import annotations

import json
import os
import secrets
import uuid

import numpy as np

from ._io import FolderType, _UIOutput


def _folder(folder_type):
    from ... import folder_paths
    kind = FolderType(folder_type)
    if kind == FolderType.input:
        return folder_paths.get_input_directory()
    if kind == FolderType.output:
        return folder_paths.get_output_directory()
    return folder_paths.get_temp_directory()


def _temp_prefix():
    return "ComfyUI_temp_" + secrets.token_hex(3)


class SavedResult(dict):
    def __init__(self, filename, subfolder, type):
        super().__init__(filename=filename, subfolder=subfolder, type=FolderType(type).value)

    @property
    def filename(self):
        return self["filename"]

    @property
    def subfolder(self):
        return self["subfolder"]

    @property
    def type(self):
        return FolderType(self["type"])


class SavedImages(_UIOutput):
    def __init__(self, results, is_animated=False):
        self.results, self.is_animated = list(results), bool(is_animated)

    def as_dict(self):
        return {"images": self.results, **({"animated": (True,)} if self.is_animated else {})}


class SavedAudios(_UIOutput):
    def __init__(self, results):
        self.results = list(results)

    def as_dict(self):
        return {"audio": self.results}


def _pil(image):
    from PIL import Image
    array = image.detach().float().cpu().numpy() if hasattr(image, "detach") else np.asarray(image, dtype=np.float32)
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return Image.fromarray(array)


def _png_info(cls):
    from PIL.PngImagePlugin import PngInfo
    hidden = getattr(cls, "hidden", None) if cls is not None else None
    if hidden is None:
        return None
    info = PngInfo()
    if hidden.prompt:
        info.add_text("prompt", json.dumps(hidden.prompt))
    for key, value in (hidden.extra_pnginfo or {}).items():
        info.add_text(key, json.dumps(value))
    return info


def _target(filename_prefix, folder_type, width=0, height=0):
    from ... import folder_paths
    return folder_paths.get_save_image_path(filename_prefix, _folder(folder_type), width, height)


def _webp_exif(image, cls):
    """EXIF for WebP / animated WebP: prompt and workflow as text tags (ComfyUI's layout)."""
    exif = image.getexif()
    hidden = getattr(cls, "hidden", None) if cls is not None else None
    if hidden is None:
        return exif
    if hidden.prompt:
        exif[0x0110] = "prompt:" + json.dumps(hidden.prompt)
    tag = 0x010F
    for key, value in (hidden.extra_pnginfo or {}).items():
        exif[tag] = f"{key}:{json.dumps(value)}"
        tag -= 1
    return exif


class ImageSaveHelper:
    _convert_tensor_to_pil = staticmethod(_pil)
    _create_png_metadata = staticmethod(_png_info)
    _create_webp_metadata = staticmethod(_webp_exif)

    @staticmethod
    def save_images(images, filename_prefix, folder_type, cls, compress_level=4):
        folder, name, counter, subfolder, _ = _target(filename_prefix, folder_type, images[0].shape[1],
                                                      images[0].shape[0])
        info = _png_info(cls)
        results = []
        for index, image in enumerate(images):
            filename = f"{name.replace('%batch_num%', str(index))}_{counter:05}_.png"
            _pil(image).save(os.path.join(folder, filename), pnginfo=info, compress_level=compress_level)
            results.append(SavedResult(filename, subfolder, folder_type))
            counter += 1
        return results

    @staticmethod
    def get_save_images_ui(images, filename_prefix, cls, compress_level=4):
        return SavedImages(ImageSaveHelper.save_images(images, filename_prefix, FolderType.output, cls,
                                                       compress_level))

    @staticmethod
    def save_animated_png(images, filename_prefix, folder_type, cls, fps, compress_level):
        folder, name, counter, subfolder, _ = _target(filename_prefix, folder_type, images[0].shape[1],
                                                      images[0].shape[0])
        frames = [_pil(image) for image in images]
        filename = f"{name}_{counter:05}_.png"
        frames[0].save(os.path.join(folder, filename), save_all=True, append_images=frames[1:],
                       duration=int(1000.0 / max(float(fps), 1e-3)), loop=0, compress_level=compress_level)
        return SavedResult(filename, subfolder, folder_type)

    @staticmethod
    def get_save_animated_png_ui(images, filename_prefix, cls, fps, compress_level):
        result = ImageSaveHelper.save_animated_png(images, filename_prefix, FolderType.output, cls, fps,
                                                   compress_level)
        return SavedImages([result], is_animated=len(images) > 1)

    @staticmethod
    def save_animated_webp(images, filename_prefix, folder_type, cls, fps, lossless, quality, method):
        folder, name, counter, subfolder, _ = _target(filename_prefix, folder_type, images[0].shape[1],
                                                      images[0].shape[0])
        frames = [_pil(image) for image in images]
        filename = f"{name}_{counter:05}_.webp"
        frames[0].save(os.path.join(folder, filename), save_all=True, append_images=frames[1:],
                       duration=int(1000.0 / max(float(fps), 1e-3)), lossless=lossless, quality=quality,
                       method=method)
        return SavedResult(filename, subfolder, folder_type)

    @staticmethod
    def get_save_animated_webp_ui(images, filename_prefix, cls, fps, lossless, quality, method):
        result = ImageSaveHelper.save_animated_webp(images, filename_prefix, FolderType.output, cls, fps, lossless,
                                                    quality, method)
        return SavedImages([result], is_animated=len(images) > 1)


class AudioSaveHelper:
    @staticmethod
    def save_audio(audio, filename_prefix, folder_type, cls, format="flac", quality="128k"):
        try:
            import torchaudio
        except ImportError:
            from ... import torchaudio
        folder, name, counter, subfolder, _ = _target(filename_prefix, folder_type)
        extension = {"opus": "opus", "mp3": "mp3"}.get(str(format), "flac")
        results = []
        for index, waveform in enumerate(audio["waveform"]):
            filename = f"{name.replace('%batch_num%', str(index))}_{counter:05}_.{extension}"
            torchaudio.save(os.path.join(folder, filename), waveform.detach().float().cpu(),
                            int(audio["sample_rate"]), format=extension)
            results.append(SavedResult(filename, subfolder, folder_type))
            counter += 1
        return results

    @staticmethod
    def get_save_audio_ui(audio, filename_prefix, cls, format="flac", quality="128k"):
        return SavedAudios(AudioSaveHelper.save_audio(audio, filename_prefix, FolderType.output, cls, format,
                                                      quality))


class PreviewImage(_UIOutput):
    def __init__(self, image, animated=False, cls=None, **_ignored):
        self.values = ImageSaveHelper.save_images(image, _temp_prefix(), FolderType.temp, cls, compress_level=1)
        self.animated = bool(animated)

    def as_dict(self):
        return {"images": self.values, "animated": (self.animated,)}


class PreviewMask(PreviewImage):
    def __init__(self, mask, animated=False, cls=None, **kwargs):
        preview = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])).movedim(1, -1).expand(-1, -1, -1, 3)
        super().__init__(preview, animated, cls, **kwargs)


class PreviewAudio(_UIOutput):
    def __init__(self, audio, cls=None, **_ignored):
        self.values = AudioSaveHelper.save_audio(audio, _temp_prefix(), FolderType.temp, cls)

    def as_dict(self):
        return {"audio": self.values}


class PreviewVideo(_UIOutput):
    def __init__(self, values, **_ignored):
        self.values = list(values)

    def as_dict(self):
        return {"images": self.values, "animated": (True,)}


class PreviewText(_UIOutput):
    def __init__(self, value, **_ignored):
        self.value = value

    def as_dict(self):
        return {"text": (self.value,)}


class PreviewUI3D(_UIOutput):
    def __init__(self, model_file, camera_info, **kwargs):
        self.model_file, self.camera_info, self.background = model_file, camera_info, None
        image = kwargs.get("bg_image")
        if image is not None:
            filename = f"bg_{uuid.uuid4().hex}.png"
            _pil(image[0]).save(os.path.join(_folder(FolderType.temp), filename), compress_level=1)
            self.background = f"temp/{filename}"

    def as_dict(self):
        return {"result": [self.model_file, self.camera_info, self.background]}


class Saved3DModels(_UIOutput):
    def __init__(self, results, camera_info=None, model_3d_info=None):
        self.results, self.camera_info = list(results), camera_info
        self.model_3d_info = list(model_3d_info or [])

    def as_dict(self):
        return {"3d": self.results, "camera_info": [self.camera_info], "model_3d_info": self.model_3d_info}


class PreviewUI3DAdvanced(Saved3DModels):
    def __init__(self, model_file, camera_info, model_3d_info, folder_type=None):
        subfolder, _, filename = str(model_file).replace("\\", "/").rpartition("/")
        super().__init__([SavedResult(filename, subfolder, folder_type or FolderType.output)], camera_info,
                         model_3d_info)
