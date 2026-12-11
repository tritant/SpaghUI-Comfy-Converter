"""Native Qwen Image 2.1 / Krea 2 bridge, single-image rectified flow.
Uses the host's component loaders, residency, predictors and VAE weights. Never
silently falls back to native sampling with different noise or sigmas.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from pathlib import Path
import math
import torch
from .. import context
from ..bridge_errors import NotBridged
from . import register
from .h3 import ModelSamplingH3, _runtime as _host_runtime, _check, _clear_execution_dit

def _runtime():
    _clear_execution_dit()
    return _host_runtime()
from .k_samplers import SAMPLERS

FAMILIES = ('qwen21','krea2')

def geometry(family):
    return (16,8) if family == 'krea2' else (64,16)

def mark(samples,family):
    samples._spaghui_image_flow_family = family
    return samples

def family_for(samples):
    if isinstance(samples, torch.Tensor) and samples.ndim == 4:
        return {16:'krea2',64:'qwen21'}.get(samples.shape[1])
    return None

@dataclass(frozen=True)
class Text:
    prompt: str
    family: str

class ImageFlow:
    temporal_compression = None
    native_decode_tiling = True
    supported_model_options = frozenset({'sampler_cfg_function','sampler_post_cfg_function','disable_cfg1_optimization'})
    def wrap_model(self, native):
        from ..shims.comfy.model_patcher import ModelPatcher
        channels, stride = geometry(native.family)
        sampling = ModelSamplingH3(shift=math.exp(1.15 if native.family == 'krea2' else .69),timesteps=10000)
        base = SimpleNamespace(model_sampling=sampling, latent_format=SimpleNamespace(latent_channels=channels),model_type='flow')
        result=ModelPatcher(model=base,native=native,engine=self)
        def fix_empty(samples):
            size=getattr(samples,'_spaghui_empty_image_size',None)
            if size is None: return samples
            width,height=size
            return mark(torch.zeros(1,channels,height//stride,width//stride),native.family)
        result.bridge_fix_empty_latent=fix_empty
        return result

    def model_object(self, patcher, name):
        if name in ('model_sampling','latent_format'): return getattr(patcher.model,name)
        raise NotBridged('ImageFlow model object',name)

    def wrap_clip(self, native):
        from ..shims.comfy.sd import CLIP
        return CLIP(native=native,engine=self)

    def wrap_vae(self, native):
        from ..shims.comfy.sd import VAE
        result=VAE(native=native,engine=self)
        result.latent_channels,result.downscale_ratio=geometry(native.family)
        result.upscale_ratio=result.downscale_ratio
        return result

    def to_comfy(self, value, comfy_type):
        from diffusion.values import QwenConditioning,QwenLatent
        if comfy_type == 'CONDITIONING' and isinstance(value,QwenConditioning) and value.family in FAMILIES:
            return [[value.embeddings,{'bridge_family':value.family,'bridge_signature':value.signature}]]
        if comfy_type == 'LATENT' and isinstance(value,QwenLatent) and value.family is None and value.samples is None:
            samples=torch.zeros(1,4,value.height//8,value.width//8);samples._spaghui_empty_image_size=(value.width,value.height)
            return {'samples':samples}
        if comfy_type == 'LATENT' and isinstance(value,QwenLatent) and value.family in FAMILIES:
            channels,stride=geometry(value.family)
            if value.samples is None: return {'samples':mark(torch.zeros(1,channels,value.height//stride,value.width//stride),value.family)}
            if value.samples.ndim != 5 or value.samples.shape[2] != 1: raise NotBridged('ImageFlow video latent')
            return {'samples':mark(value.samples.squeeze(2),value.family)}
        return None

    def to_native(self, value, comfy_type):
        from diffusion.values import QwenLatent,QwenConditioning
        if comfy_type == 'LATENT' and isinstance(value,dict) and value.get('noise_mask') is None:
            samples=value.get('samples'); family=getattr(samples,'_spaghui_image_flow_family',None)
            if family != family_for(samples): return None
            if family and samples.shape[0]==1:
                _,stride=geometry(family)
                return QwenLatent(samples.shape[-1]*stride,samples.shape[-2]*stride,samples.detach().float().cpu().unsqueeze(2),family)
        if comfy_type == 'CONDITIONING' and isinstance(value,(tuple,list)) and len(value)==1:
            item=value[0]
            if not isinstance(item,(tuple,list)) or len(item)!=2 or not isinstance(item[1],dict) or not isinstance(item[0],torch.Tensor): return None
            embeddings,meta=item
            family=meta.get('bridge_family');signature=meta.get('bridge_signature')
            if family in FAMILIES and signature and not set(meta)-{'bridge_family','bridge_signature','pooled_output'} and meta.get('pooled_output') is None:
                return QwenConditioning(signature,embeddings.detach().cpu(),family)
        return None

    def tokenize(self,clip,text,**kwargs):
        if kwargs: raise NotBridged('ImageFlow advanced tokenization',str(list(kwargs)))
        return Text(str(text),clip.native.family)

    def _encode(self,clip,tokens):
        if getattr(tokens,'family',None)!=clip.native.family or not hasattr(tokens,'prompt'):
            raise NotBridged('ImageFlow tokens must come from matching encoder')
        return _runtime().encode(clip.native,tokens.prompt,_check())

    def encode_from_tokens(self,clip,tokens,return_pooled=False,return_dict=False):
        value=self._encode(clip,tokens)
        if return_dict: return {'cond':value.embeddings,'pooled_output':None,'bridge_family':value.family,'bridge_signature':value.signature}
        return (value.embeddings,None) if return_pooled else value.embeddings

    def encode_from_tokens_scheduled(self,clip,tokens,add_dict=None):
        value=self._encode(clip,tokens)
        return [[value.embeddings,{'bridge_family':value.family,'bridge_signature':value.signature,**(add_dict or {})}]]

    def load_lora(self,model,clip,lora,strength_model,strength_clip):
        from diffusion.values import LoraAdapter
        if strength_clip: raise NotBridged('ImageFlow text encoder LoRA')
        if not strength_model: return model,clip
        path=getattr(lora,'bridge_path',None)
        if path is None: raise NotBridged('ImageFlow in-memory LoRA')
        path=Path(path); stamp=path.stat(); model=model.clone()
        model.native=replace(model.native,loras=(*model.native.loras,LoraAdapter(path,(stamp.st_mtime_ns,stamp.st_ctime_ns,stamp.st_size),float(strength_model))))
        return model,clip

    def encode(self,vae,pixels):
        native=vae.native; channels,stride=geometry(native.family)
        if pixels.ndim!=4 or pixels.shape[0]!=1 or pixels.shape[-1] not in (3,4): raise NotBridged('ImageFlow VAE batch/video encode')
        height,width=(pixels.shape[1]//32)*32,(pixels.shape[2]//32)*32
        if min(width,height)<32: raise ValueError('ImageFlow VAE requires at least 32 pixels')
        y,x=(pixels.shape[1]-height)//2,(pixels.shape[2]-width)//2
        pixels=pixels[:,y:y+height,x:x+width,:]
        if native.family=='krea2': pixels=pixels[...,:3]
        elif pixels.shape[-1]==3: pixels=torch.cat((pixels,torch.ones_like(pixels[...,:1])),dim=-1)
        runtime=_runtime()
        with runtime.operation(native,_check()) as check:
            component=runtime.prepare_vae(native,width,height,check,encode=True)
            pixels=pixels.to(runtime.memory.device,dtype=torch.float32).mul(2).sub(1).to(torch.bfloat16).permute(0,3,1,2).unsqueeze(2)
            modes=(component.encode(pixels).latent_dist.mode() if native.family=='krea2' else component.quant_conv(component.encoder(pixels)).chunk(2,dim=1)[0]).float()
            mean=modes.new_tensor(component.config.latents_mean).view(1,channels,1,1,1)
            std=modes.new_tensor(component.config.latents_std).view(1,channels,1,1,1)
            return mark(((modes-mean)/std).squeeze(2).cpu(),native.family)

    def decode(self,vae,samples,*,tiled=None):
        native=vae.native; channels,stride=geometry(native.family)
        if family_for(samples)!=native.family or samples.shape[0]!=1: raise NotBridged('ImageFlow incompatible VAE latent or batch')
        runtime=_runtime(); height,width=samples.shape[-2]*stride,samples.shape[-1]*stride
        with runtime.operation(native,_check()) as check:
            component=runtime.prepare_vae(native,width,height,check)
            values=samples.unsqueeze(2).to(runtime.memory.device,dtype=torch.bfloat16)
            mean=values.new_tensor(component.config.latents_mean).view(1,channels,1,1,1)
            std=values.new_tensor(component.config.latents_std).view(1,channels,1,1,1)
            pixels=runtime.decode_vae(component,values*std+mean,tiled=tiled)
            if pixels.shape[2]!=1: raise NotBridged('ImageFlow temporal VAE output')
            return pixels[:,:3,0].float().add(1).mul(.5).clamp(0,1).permute(0,2,3,1).contiguous().cpu()

    def predict(self,*args,**kwargs):
        raise NotBridged('ImageFlow standalone prediction outside sampling residency')

    def sample(self,guider,noise,latent_image,sampler,sigmas,*,denoise_mask=None,callback=None,seed=None):
        from diffusion.values import QwenConditioning
        from ..shims.comfy.model_patcher import ModelPatcher
        model=guider.model_patcher; native=model.native; family=native.family
        ModelPatcher.assert_supported(model)
        if denoise_mask is not None: raise NotBridged('ImageFlow masked sampling')
        if model.object_patches: raise NotBridged('ImageFlow object patches')
        options=guider.model_options
        if any(key not in self.supported_model_options and (key != 'transformer_options' or value) for key,value in options.items()): raise NotBridged('ImageFlow sampling options')
        cfg_fn=options.get('sampler_cfg_function'); post_fns=options.get('sampler_post_cfg_function',[])
        if family_for(latent_image)!=family or latent_image.shape[0]!=1 or noise.shape!=latent_image.shape:
            raise NotBridged('ImageFlow requires matching single-image native latent and noise')
        sigmas=list(map(float,torch.as_tensor(sigmas).flatten().tolist()))
        if len(sigmas)<2: return latent_image
        if any(not math.isfinite(s) or s<0 or s>1 for s in sigmas) or any(a<=b for a,b in zip(sigmas,sigmas[1:])): raise ValueError('Invalid ImageFlow sigma schedule')
        cfg=float(guider.cfg)
        if not math.isfinite(cfg): raise ValueError('Invalid CFG')
        def condition(name):
            value=guider.original_conds.get(name)
            native_value=self.to_native(value,'CONDITIONING')
            if native_value is None or native_value.family!=family: raise NotBridged('ImageFlow conditioning',name+' must be from the matching native text encoder, without unsupported metadata')
            return native_value
        positive=condition('positive'); negative=condition('negative') if cfg!=1 or options.get('disable_cfg1_optimization') else None
        if negative and negative.signature!=positive.signature: raise ValueError('ImageFlow encoder mismatch')
        _,stride=geometry(family);height=latent_image.shape[-2]*stride//16;width=latent_image.shape[-1]*stride//16
        if height*16!=latent_image.shape[-2]*stride or width*16!=latent_image.shape[-1]*stride: raise ValueError('ImageFlow resolution must be divisible by 16')
        tokens=height*width;runtime=_runtime(); is_krea=family=='krea2';MIB=2**20
        with runtime.operation(native,_check()) as check:
            device=runtime.memory.device
            runtime.prepare_transformer(native,max((512 if is_krea else 768)*MIB,tokens*(176 if is_krea else 256)*1024),tokens+max(positive.embeddings.shape[1],negative.embeddings.shape[1] if negative else 0),check)
            from diffusion import krea2_weights as krea
            def pack(x): return krea.pack(x,height,width).to(device) if is_krea else x.flatten(2).transpose(1,2).contiguous().to(device)
            def unpack(x): return krea.unpack(x,height,width).squeeze(2) if is_krea else x.transpose(1,2).reshape(1,64,height,width)
            times={s:torch.tensor([s],device=device,dtype=torch.float32) for s in sigmas if s > 0}
            def prepared(cond):
                if is_krea: return krea.predict_with(runtime.transformer,cond,times,height,width,device)
                from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
                embeddings=cond.embeddings.to(device,dtype=torch.bfloat16)
                mask=torch.zeros((1,embeddings.shape[1]+tokens//4),device=device,dtype=torch.bool);mask[:,embeddings.shape[1]:]=True
                cache=QwenImage21KVCache(len(runtime.transformer.transformer_blocks));mode='extract'
                def predict(values,sigma):
                    nonlocal mode
                    result=runtime.transformer(hidden_states=values.to(torch.bfloat16),encoder_hidden_states=embeddings,timestep=times[sigma],img_shapes=[[(1,height,width)]],img_mask=mask,kv_cache=cache,kv_cache_mode=mode,return_dict=False)[0][:,-tokens:].float()
                    mode='cached';return result
                return predict
            cond=prepared(positive);uncond=prepared(negative) if negative else None
            initial=torch.lerp(pack(latent_image).float(),pack(noise).float(),sigmas[0]);last=-1
            def denoise(x,sigma,index):
                nonlocal last
                check(); velocity=cond(x,sigma)
                cond_denoised=unpack(x-sigma*velocity)
                uncond_denoised=unpack(x-sigma*uncond(x,sigma)) if uncond is not None else cond_denoised
                current=unpack(x)
                x0=uncond_denoised+cfg*(cond_denoised-uncond_denoised)
                if cfg_fn or post_fns:
                    level=torch.full((current.shape[0],),sigma,device=current.device,dtype=current.dtype)
                    args={'cond':current-cond_denoised,'uncond':current-uncond_denoised,'cond_scale':cfg,
                          'sigma':level,'timestep':level,'input':current,'model':model.model,'model_options':options,
                          'cond_denoised':cond_denoised,'uncond_denoised':uncond_denoised,
                          'positive':guider.original_conds.get('positive'),'negative':guider.original_conds.get('negative')}
                    if cfg_fn: x0=current-cfg_fn(args)
                    for fn in post_fns: x0=fn({**args,'denoised':x0})
                    if not isinstance(x0,torch.Tensor) or x0.shape!=current.shape: raise ValueError('Invalid CFG callback output')
                packed_x0=pack(x0).float()
                if index!=last:
                    last=index
                    if callback: callback(index,x0.cpu(),current.cpu(),len(sigmas)-1)
                    if execution:=context.current(): execution.progress(index/max(1,len(sigmas)-1))
                return packed_x0
            result=SAMPLERS[sampler.name](denoise,initial,sigmas,seed=seed)
            result=unpack(result).contiguous().float().cpu()
            if not torch.isfinite(result).all(): raise ValueError('Nonfinite ImageFlow output')
            return mark(result,family)

ENGINE=ImageFlow()
for family in FAMILIES: register(family,ENGINE)
