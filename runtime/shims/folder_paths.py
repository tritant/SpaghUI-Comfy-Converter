"""ComfyUI ``folder_paths`` mapped onto SpaghUI's data and model directories."""
import os
from pathlib import Path
import re
import time

from app_paths import PROJECT_ROOT

try:
    from diffusion.values import MODEL_ROOT
except Exception:  # pragma: no cover - older hosts
    MODEL_ROOT = PROJECT_ROOT / "models"

base_path = str(PROJECT_ROOT)
models_dir = str(MODEL_ROOT)
output_directory = str(PROJECT_ROOT / "data" / "outputs")
input_directory = str(PROJECT_ROOT / "data" / "comfy_input")
temp_directory = str(PROJECT_ROOT / "tmp" / "comfy_bridge")
user_directory = str(PROJECT_ROOT / "data" / "comfy_user")

supported_pt_extensions = {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft", ".gguf"}

# ComfyUI folder name -> SpaghUI model sub-folder(s). Native names come first.
_ALIASES = {
    "checkpoints": ["checkpoints"],
    "configs": ["configs"],
    "loras": ["loras"],
    "vae": ["vae"],
    "text_encoders": ["text_encoders", "clip"],
    "clip": ["text_encoders", "clip"],
    "diffusion_models": ["diffusion_models", "unet"],
    "unet": ["diffusion_models", "unet"],
    "clip_vision": ["clip_vision"],
    "style_models": ["style_models"],
    "embeddings": ["embeddings"],
    "diffusers": ["diffusers"],
    "vae_approx": ["vae_approx"],
    "controlnet": ["controlnet", "t2i_adapter"],
    "gligen": ["gligen"],
    "upscale_models": ["upscale_models"],
    "latent_upscale_models": ["latent_upscale_models"],
    "custom_nodes": [],
    "hypernetworks": ["hypernetworks"],
    "photomaker": ["photomaker"],
    "classifiers": ["classifiers"],
    "model_patches": ["model_patches"],
    "audio_encoders": ["audio_encoders"],
}

folder_names_and_paths = {
    name: ([str(MODEL_ROOT / folder) for folder in folders], set(supported_pt_extensions))
    for name, folders in _ALIASES.items()
}
filename_list_cache = {}


def _canonical(folder_name):
    return {"unet": "diffusion_models", "clip": "text_encoders"}.get(folder_name, folder_name)


def get_output_directory():
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    return output_directory


def get_temp_directory():
    Path(temp_directory).mkdir(parents=True, exist_ok=True)
    return temp_directory


def get_input_directory():
    Path(input_directory).mkdir(parents=True, exist_ok=True)
    return input_directory


def get_user_directory():
    Path(user_directory).mkdir(parents=True, exist_ok=True)
    return user_directory


def get_directory_by_type(type_name):
    return {"output": get_output_directory, "temp": get_temp_directory,
            "input": get_input_directory}.get(type_name, lambda: None)()


def set_output_directory(path):
    global output_directory
    output_directory = str(path)


def set_temp_directory(path):
    global temp_directory
    temp_directory = str(path)


def set_input_directory(path):
    global input_directory
    input_directory = str(path)


def annotated_filepath(name):
    for suffix, directory in ((" [output]", get_output_directory), (" [input]", get_input_directory),
                              (" [temp]", get_temp_directory)):
        if name.endswith(suffix):
            return name[:-len(suffix)], directory()
    return name, None


def get_annotated_filepath(name, default_dir=None):
    name, base = annotated_filepath(name)
    if base is None:
        base = default_dir if default_dir is not None else get_input_directory()
    return os.path.join(base, name)


def exists_annotated_filepath(name):
    return os.path.exists(get_annotated_filepath(name))


def add_model_folder_path(folder_name, full_folder_path, is_default=False):
    folder_name = _canonical(folder_name)
    # A folder name ComfyUI does not know yet accepts every extension (fonts, presets ...).
    entry = folder_names_and_paths.setdefault(folder_name, ([], set()))
    others = [path for path in entry[0] if path != str(full_folder_path)]
    entry[0][:] = [str(full_folder_path), *others] if is_default else [*others, str(full_folder_path)]
    filename_list_cache.pop(folder_name, None)


def get_folder_paths(folder_name):
    return list(folder_names_and_paths.get(_canonical(folder_name), ([], set()))[0])


def map_legacy(folder_name):
    return _canonical(folder_name)


def filter_files_extensions(files, extensions):
    wanted = {item.lower() for item in extensions}
    return sorted(item for item in files if not wanted or os.path.splitext(item)[1].lower() in wanted)


def recursive_search(directory, excluded_dir_names=None):
    """Relative file paths below ``directory`` and the modification time of each visited folder."""
    skip = set(excluded_dir_names or ())
    base = Path(directory)
    files, folders = [], {}
    if base.is_dir():
        ancestry = {}
        for current, children, names in os.walk(base, followlinks=True):
            try:
                resolved = os.path.normcase(os.path.realpath(current))
                ancestors = ancestry.pop(current, frozenset())
                if resolved in ancestors:
                    children[:] = []
                    continue
                stamp = os.path.getmtime(current)
            except OSError:
                children[:] = []
                continue
            branch = ancestors | {resolved}
            children[:] = [child for child in children if child not in skip and not child.startswith(".")]
            for child in children:
                ancestry[os.path.join(current, child)] = branch
            folders[current] = stamp
            files.extend(Path(current, name).relative_to(base).as_posix() for name in names)
    return files, folders


def get_filename_list(folder_name):
    folder_name = _canonical(folder_name)
    if folder_name not in folder_names_and_paths:
        return []
    paths, extensions = folder_names_and_paths[folder_name]
    found = set()
    for directory in paths:
        files, _ = recursive_search(directory, excluded_dir_names=[".git"])
        found.update(filter_files_extensions(files, extensions))
    return sorted(found)


def _safe_relative(name):
    raw = str(name).replace("\\", "/")
    if raw.startswith("/") or ":" in raw or "\x00" in raw:
        return None
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        return None
    return Path(*parts) if parts else None


def get_full_path(folder_name, filename):
    folder_name = _canonical(folder_name)
    relative = _safe_relative(filename)
    if folder_name not in folder_names_and_paths or relative is None:
        return None
    for directory in folder_names_and_paths[folder_name][0]:
        candidate = Path(directory) / relative
        if candidate.is_file():
            return str(candidate)
    return None


def get_full_path_or_raise(folder_name, filename):
    path = get_full_path(folder_name, filename)
    if path is None:
        raise FileNotFoundError(f"{filename} was not found in the '{folder_name}' model folders.")
    return path


_TOKENS = {"%year%": "%Y", "%month%": "%m", "%day%": "%d", "%hour%": "%H", "%minute%": "%M", "%second%": "%S"}


def get_save_image_path(filename_prefix, output_dir, image_width=0, image_height=0):
    """Resolve a save prefix (may contain a sub-folder and %date% tokens) and the next free counter.

    Returns (folder, file prefix, counter, sub-folder, expanded prefix).
    """
    expanded = str(filename_prefix).replace("%width%", str(image_width)).replace("%height%", str(image_height))
    stamp = time.localtime()
    for token, code in _TOKENS.items():
        expanded = expanded.replace(token, time.strftime(code, stamp))
    root = Path(output_dir).resolve()
    relative = Path(os.path.normpath(expanded))
    folder = (root / relative.parent).resolve()
    if folder != root and root not in folder.parents:
        raise ValueError("Saving outside the output folder is not allowed.")
    folder.mkdir(parents=True, exist_ok=True)
    stem = relative.name
    taken = re.compile(re.escape(stem) + r"_(\d+)_")
    numbers = [int(found[1]) for item in os.listdir(folder) if (found := taken.match(item))]
    subfolder = "" if relative.parent == Path(".") else relative.parent.as_posix()
    return str(folder), stem, max(numbers, default=0) + 1, subfolder, expanded


def get_input_subfolders():
    root = get_input_directory()
    return sorted(os.path.relpath(path, root).replace(os.sep, "/")
                  for path, _, _ in os.walk(root) if path != root)


def filter_files_content_types(files, content_types):
    """Files whose MIME type is one of ``content_types`` ("image", "video", "audio", "model")."""
    import mimetypes
    wanted = set(content_types)
    extra = {".webm": "video", ".mkv": "video", ".flac": "audio", ".opus": "audio", ".gltf": "model",
             ".glb": "model", ".obj": "model", ".fbx": "model", ".stl": "model"}
    result = []
    for name in files:
        kind = extra.get(os.path.splitext(name)[1].lower())
        if kind is None:
            guessed = mimetypes.guess_type(name, strict=False)[0]
            kind = guessed.split("/", 1)[0] if guessed else None
        if kind in wanted:
            result.append(name)
    return result
