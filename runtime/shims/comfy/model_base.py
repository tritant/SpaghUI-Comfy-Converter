"""``comfy.model_base`` names referenced by custom nodes."""


class BaseModel:
    """Placeholder base type. Native SpaghUI models are not ``BaseModel`` subclasses."""


class ModelType:
    EPS = 1
    V_PREDICTION = 2
    V_PREDICTION_EDM = 3
    STABLE_CASCADE = 4
    EDM = 5
    FLOW = 6
    V_PREDICTION_CONTINUOUS = 7
    FLUX = 8
    IMG_TO_IMG = 9
    FLOW_COSMOS = 10


class _Cond:
    def __init__(self, cond):
        self.cond = cond


class MiniMaxH3(BaseModel):
    """ComfyUI's H3 model class. ``extra_conds`` builds the conditioning payload.

    The bridge's H3 engine reads ``minimax_keyframes`` / ``minimax_refs`` from the
    conditioning directly (the packed layout supports interior keyframes together
    with references). This class exists so packs can inspect or wrap
    ``extra_conds`` the way they do in ComfyUI.
    """

    def extra_conds(self, **kwargs):
        payload = {
            "keyframes": kwargs.get("minimax_keyframes"),
            "refs": kwargs.get("minimax_refs"),
            "cond_video_latents": [item["latent"] for item in kwargs.get("minimax_keyframes") or () if "latent" in item]
            + [item["latent"] for item in kwargs.get("minimax_refs") or () if "latent" in item],
            "cond_audio_latents": [item["audio_latent"] for item in kwargs.get("minimax_keyframes") or ()
                                   if item.get("audio_latent") is not None]
            + [item["audio_latent"] for item in kwargs.get("minimax_refs") or () if item.get("audio_latent") is not None],
            "seed": kwargs.get("seed", 0),
        }
        return {"minimax_payload": _Cond(payload)}
