"""``comfy.model_patcher`` facade over native SpaghUI model handles."""
import copy
import math
import uuid

from ...bridge_errors import NotBridged


class ModelPatcher:
    """Comfy-style MODEL value. ``native`` is the SpaghUI diffusion model handle."""

    def __init__(self, model=None, load_device=None, offload_device=None, size=0, weight_inplace_update=False,
                 native=None, engine=None):
        self.model = model
        self.load_device = load_device
        self.offload_device = offload_device
        self.size = size
        self.native = native
        self.bridge_engine = engine
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.patches = {}
        self.patches_uuid = None
        self.attachments = {}
        self.additional_models = {}
        self.current_device = offload_device
        self._patch_owner = uuid.uuid4().hex

    def clone(self):
        other = copy.copy(self)
        other._patch_owner = uuid.uuid4().hex
        other.model_options = copy.deepcopy(self.model_options)
        other.object_patches = dict(self.object_patches)
        other.patches = {key: list(value) for key, value in self.patches.items()}
        other.attachments = dict(self.attachments)
        other.additional_models = dict(self.additional_models)
        return other

    def is_clone(self, other):
        if self.native is not None:
            return getattr(other, "native", None) is self.native
        return self.model is not None and getattr(other, "model", None) is self.model

    def get_model_object(self, name):
        patched = self.object_patches.get(name)
        if patched is not None:
            return patched
        if self.bridge_engine is not None and hasattr(self.bridge_engine, "model_object"):
            return self.bridge_engine.model_object(self, name)
        target = self.model
        for part in name.split("."):
            if target is None:
                break
            target = getattr(target, part, None)
        if target is None:
            raise NotBridged(f"ModelPatcher.get_model_object({name!r})")
        return target

    def add_object_patch(self, name, obj):
        supported = getattr(self.bridge_engine, "supported_object_patches", ())
        if name not in supported or not callable(obj):
            raise NotBridged(f"ModelPatcher.add_object_patch({name!r})", "no equivalent in the connected engine")
        self.object_patches[name] = obj

    def set_model_unet_function_wrapper(self, function):
        raise NotBridged("ModelPatcher.set_model_unet_function_wrapper", "the native engine does not apply this callback")

    def set_model_sampler_cfg_function(self, function, disable_cfg1_optimization=False):
        if 'sampler_cfg_function' not in getattr(self.bridge_engine,'supported_model_options',()):
            raise NotBridged("ModelPatcher.set_model_sampler_cfg_function", "the native engine does not apply this callback")
        if not callable(function): raise TypeError('Expected CFG callback')
        self.model_options['sampler_cfg_function']=function
        if disable_cfg1_optimization: self.model_options['disable_cfg1_optimization']=True

    def set_model_sampler_post_cfg_function(self, function, disable_cfg1_optimization=False):
        if 'sampler_post_cfg_function' not in getattr(self.bridge_engine,'supported_model_options',()):
            raise NotBridged("ModelPatcher.set_model_sampler_post_cfg_function", "the native engine does not apply this callback")
        if not callable(function): raise TypeError('Expected post-CFG callback')
        self.model_options.setdefault('sampler_post_cfg_function',[]).append(function)
        if disable_cfg1_optimization: self.model_options['disable_cfg1_optimization']=True

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        """Apply explicit additive float weight diffs for pack-owned torch modules.

        Native checkpoints are managed by the host; arbitrary/quantized patches
        still fail rather than being accepted and then discarded.
        """
        import torch
        if not patches:
            return []
        if not self._plain_module():
            raise NotBridged("ModelPatcher.add_patches", "native arbitrary weight patches require a native equivalent")
        if not all(math.isfinite(float(x)) for x in (strength_patch, strength_model)):
            raise ValueError('Nonfinite patch strength')
        params = dict(self.model.named_parameters())
        accepted = {}
        for name, patch in patches.items():
            if not isinstance(name, str):
                raise NotBridged('partial weight patch offsets')
            if name not in params:
                continue
            if isinstance(patch, (tuple,list)) and len(patch)==1:
                patch=patch[0]
            elif isinstance(patch, (tuple,list)) and len(patch)==2 and isinstance(patch[0],str) and patch[0]=='diff':
                patch=patch[1]
                if isinstance(patch,(tuple,list)) and len(patch)==1: patch=patch[0]
            weight=params[name]
            if (not isinstance(patch,torch.Tensor) or type(weight) is not torch.nn.Parameter
                    or not weight.is_floating_point() or not patch.is_floating_point()
                    or patch.shape!=weight.shape or weight.is_meta or weight.layout!=torch.strided):
                raise NotBridged('ModelPatcher.add_patches',f'unsupported diff for {name}')
            accepted[name]=(float(strength_patch),patch.detach().cpu().clone(),float(strength_model))
        for name,patch in accepted.items(): self.patches.setdefault(name,[]).append(patch)
        self.patches_uuid=uuid.uuid4().hex
        return list(accepted)

    def _restore_plain(self, *, only_owner=False):
        if not self._plain_module(): return
        import torch
        state=getattr(self.model,'_spaghui_bridge_weight_state_v1',None)
        if not state or (only_owner and state[0]!=self._patch_owner): return
        params=dict(self.model.named_parameters())
        with torch.no_grad():
            for name,backup in state[1].items(): params[name].copy_(backup)
        delattr(self.model,'_spaghui_bridge_weight_state_v1')

    def _apply_plain(self):
        import torch
        self._restore_plain()
        if not self.patches: return
        params=dict(self.model.named_parameters()); backups={}
        try:
            with torch.no_grad():
                for name,patches in self.patches.items():
                    weight=params[name];backups[name]=weight.detach().cpu().clone()
                    dtype=torch.float64 if weight.dtype==torch.float64 else torch.float32
                    value=weight.detach().to(dtype=dtype)
                    for strength,diff,base_strength in patches:
                        value=value*base_strength+diff.to(weight.device,dtype=dtype)*strength
                    weight.copy_(value)
            self.model._spaghui_bridge_weight_state_v1=(self._patch_owner,backups)
        except BaseException:
            with torch.no_grad():
                for name,backup in backups.items(): params[name].copy_(backup)
            raise

    def model_size(self):
        return self.size

    def model_dtype(self):
        return getattr(self.model, "dtype", None)

    def memory_required(self, input_shape):
        return 0

    def loaded_size(self):
        return 0

    def get_nested_additional_models(self):
        return []

    # A pack's own torch module (not a native SpaghUI model): move it like ComfyUI would.
    def _plain_module(self):
        import torch
        return self.native is None and isinstance(self.model, torch.nn.Module)

    def assert_supported(self):
        supported = getattr(self.bridge_engine, 'supported_model_options', ())
        if (self.patches and not self._plain_module()) or any(key not in supported and (key != "transformer_options" or value) for key, value in self.model_options.items()):
            raise NotBridged("ModelPatcher options/weight patches", "unapplied changes would alter the result")
        if self.additional_models:
            raise NotBridged("ModelPatcher.additional_models")
        if set(self.object_patches) - set(getattr(self.bridge_engine, "supported_object_patches", ())):
            raise NotBridged("ModelPatcher.object_patches")

    def bridge_prepare(self):
        self.assert_supported()
        if self._plain_module():
            self.patch_model(self.load_device)

    def bridge_release(self):
        if self._plain_module():
            self._restore_plain(only_owner=True)
            target = self.offload_device if self.offload_device is not None else "cpu"
            self.model.to(target)
            self.current_device = target

    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        self.assert_supported()
        if self._plain_module():
            if load_weights: self._apply_plain()
            if device_to is not None:
                self.model.to(device_to)
                self.current_device = device_to
        return self.model

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights: self._restore_plain(only_owner=True)
        if self._plain_module() and device_to is not None:
            self.model.to(device_to)
            self.current_device = device_to

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        self.unpatch_model(device_to)
        return memory_to_free

    def detach(self, unpatch_all=True):
        self.bridge_release()
        return self.model
