"""Wan VSR (RelayVSR) model family: not available in the bridge yet.

Importing this module fails with an explicit message instead of a missing-module error,
so a pack feature that needs it reports what is missing and the rest of the pack keeps working.
"""
from ....bridge_errors import NotBridged

raise NotBridged("comfy.ldm.wan.model_vsr", "the RelayVSR (Wan VSR) model has no SpaghUI engine yet; "
                 "disable RelayVSR x2 for now")
