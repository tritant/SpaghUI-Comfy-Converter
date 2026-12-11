"""SDXL text encoding: SpaghUI has no SDXL text encoder, so callers get a clear error."""


class CLIPTextEncodeSDXL:
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "advanced/conditioning"

    def encode(self, clip, *_, **__):
        raise RuntimeError("CLIPTextEncodeSDXL is not available in SpaghUI (no SDXL text encoder).")
