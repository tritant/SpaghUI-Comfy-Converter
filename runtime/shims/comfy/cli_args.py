"""``comfy.cli_args`` subset: ComfyUI's command-line options with SpaghUI-neutral defaults."""
import enum
from pathlib import Path


class PerformanceFeature(enum.Enum):
    Fp16Accumulation = "fp16_accumulation"
    Fp8MatrixMultiplication = "fp8_matrix_mult"
    CublasOps = "cublas_ops"
    AutoTune = "autotune"


class LatentPreviewMethod(enum.Enum):
    NoPreviews = "none"
    Auto = "auto"
    Latent2RGB = "latent2rgb"
    TAESD = "taesd"


class _Args:
    """Options a pack may read; anything not listed is unset (None), as for an omitted flag."""

    def __init__(self):
        from .. import folder_paths
        self.base_directory = str(Path(folder_paths.get_output_directory()).parent)
        self.output_directory = None
        self.input_directory = None
        self.temp_directory = None
        self.user_directory = None
        self.fast = set()
        self.disable_metadata = False
        self.preview_method = LatentPreviewMethod.NoPreviews
        self.cpu = False
        self.lowvram = self.highvram = self.novram = self.gpu_only = False
        self.listen = "127.0.0.1"
        self.port = 8188
        self.verbose = "INFO"
        self.multi_user = False

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


args = _Args()
