"""Explicit errors for ComfyUI behaviour that has no native SpaghUI equivalent yet."""


class NotBridged(RuntimeError):
    def __init__(self, api, detail=""):
        message = f"ComfyUI API '{api}' is not bridged to SpaghUI yet"
        super().__init__(message + (f": {detail}" if detail else "."))
        self.api = api
