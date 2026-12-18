"""Lazy resident DiP generation. First prefix is real displayed VRM history.

Subsequent chunks reuse the native final 20 feature frames (no VRM round-trip).
One generator lock serialises model calls; each session owns its own prefix.
"""
from __future__ import annotations
import json, os, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .humanml_vrm import Rig, encode_prefix, resample_history, xyz_to_vrm, PROFILES, between
from .paths import PROJECT_ROOT, asset_path

DEFAULT_ROOT=PROJECT_ROOT


class MotionGenerator:
    def __init__(self, mode='dip', device='cuda:0', replay_path=None, root=None):
        if mode not in ('dip','replay'): raise ValueError('INVALID_MOTION_MODE')
        self.mode,self.device=mode,device
        self.root=Path(root or DEFAULT_ROOT)
        self.repo=asset_path('motion_repo','external/motion-diffusion-model',root=self.root)
        self.replay_path=Path(replay_path) if replay_path else asset_path('motion_reference','models/dip/reference.npz',root=self.root)
        self.model_path=asset_path('dip_checkpoint','models/dip/model000600343.pt',root=self.root)
        self.args_path=asset_path('dip_args','models/dip/args.json',root=self.root)
        self.bert_path=asset_path('bert_path','models/bert',root=self.root,env='CASEG_BERT_PATH')
        self.lock=threading.RLock(); self.loaded=False; self.text_cache={}; self.load_count=0

    def preload(self):
        """Load assets/model before accepting interaction, without sampling motion."""
        with self.lock:
            self._load()

    def _assets(self):
        if str(self.repo) not in sys.path:sys.path.insert(0,str(self.repo))
        self.mean_path=asset_path('dip_mean','models/dip/Mean.npy',root=self.root)
        self.std_path=asset_path('dip_std','models/dip/Std.npy',root=self.root)
        self.mean=np.load(self.mean_path,allow_pickle=False)
        self.std=np.load(self.std_path,allow_pickle=False)
        if (self.mean.shape!=(263,) or self.std.shape!=(263,) or
            not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std<=0)):
            raise ValueError('INVALID_NORMALIZATION')
        with np.load(self.replay_path,allow_pickle=False) as z:
            self.reference_xyz=z['xyz'].copy()
            self.replay_features=z['features'].copy() if 'features' in z else None
            self.replay_prefix=int(z['prefix_frames']) if 'prefix_frames' in z else 20
        if self.reference_xyz.ndim!=3 or self.reference_xyz.shape[1:]!=(22,3):
            raise ValueError('REPLAY_REQUIRES_NATIVE_XYZ')

    def _load(self):
        if self.loaded:return
        self._assets()
        if self.mode=='dip':
            os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
            import torch
            from utils.model_util import create_model_and_diffusion,load_model_wo_clip
            from utils.sampler_util import ClassifierFreeSampleModel
            os.environ['NEWPROJ_BERT_PATH']=str(self.bert_path)
            config=SimpleNamespace(**json.loads(self.args_path.read_text()))
            self.model,self.diffusion=create_model_and_diffusion(config,SimpleNamespace(dataset=SimpleNamespace(num_actions=1)))
            weights=torch.load(self.model_path,map_location='cpu',weights_only=False)
            if 'model_avg' in weights:weights=weights['model_avg']
            elif 'model' in weights:weights=weights['model']
            load_model_wo_clip(self.model,weights)
            self.model.to(self.device);self.model.eval()
            self.guided=ClassifierFreeSampleModel(self.model)
        self.loaded=True;self.load_count+=1

    def begin(self, plan_id, step_id, epoch, rig, history, text_en, seed=0,
              body_profile='right_arm', finite_duration_ms=None,head_parameters=None):
        if body_profile not in PROFILES:raise ValueError('UNSUPPORTED_BODY_PROFILE')
        if not text_en or not str(text_en).strip():raise ValueError('EMPTY_MOTION_TEXT')
        with self.lock:
            r=Rig(rig)
            if body_profile=='head_pitch':
                if not history or 'head' not in history[-1].get('bones',{}):raise ValueError('PREFIX_NOT_READY: displayed head required')
                prefix=None;reference=history[-1]['bones']
                params={'amplitude_deg':6.,'cycle_ms':2000,'pause_ms':1600,**(head_parameters or {})}
                for key,lo,hi in [('amplitude_deg',4,12),('cycle_ms',1200,4000),('pause_ms',800,5000)]:
                    if not np.isfinite(params[key]) or not lo<=params[key]<=hi:raise ValueError('INVALID_HEAD_PARAMETER:'+key)
            else:
                self._load()
                prefix,reference=encode_prefix(history,r,self.mean,self.std,self.reference_xyz)
                params=None
            return MotionSession(self,plan_id,step_id,epoch,r,prefix,reference,str(text_en),
                                 seed,body_profile,finite_duration_ms,params)


class MotionSession:
    def __init__(self,generator,plan_id,step_id,epoch,rig,prefix,reference,text,seed,profile,duration,head_parameters=None):
        self.generator,self.plan_id,self.step_id=generator,plan_id,step_id
        self.epoch,self.rig,self.prefix,self.reference=epoch,rig,prefix,reference
        self.text,self.seed,self.profile,self.duration=text,int(seed),profile,duration
        self.index=0;self.closed=False;self.previous=None
        self.anchor_xyz=rig.to_xyz(reference)[None]
        self.head_parameters=head_parameters

    def close(self):
        # This flag can be set while GPU is computing. Late results are rejected.
        self.closed=True

    def next_chunk(self,text_en=None):
        g=self.generator
        with g.lock:
            if self.closed:raise RuntimeError('MOTION_SESSION_CLOSED')
            text=self.text if text_en is None else str(text_en).strip()
            if not text:raise ValueError('EMPTY_MOTION_TEXT')
            started=time.perf_counter()
            if self.head_parameters is not None:
                from scipy.spatial.transform import Rotation
                hp=self.head_parameters;period=hp['cycle_ms']+hp['pause_ms'];frames=[]
                for i in range(40):
                    t=(self.index*40+i)*50;phase=t%period
                    angle=hp['amplitude_deg']*(1-np.cos(2*np.pi*phase/hp['cycle_ms']))/2 if phase<hp['cycle_ms'] else 0
                    q=(Rotation.from_quat(self.reference['head'])*Rotation.from_euler('x',angle,degrees=True)).as_quat()
                    frames.append({'head':q.tolist()})
                next_prefix=self.prefix;xyz=self.anchor_xyz
            elif g.mode=='dip':
                import torch
                from data_loaders.humanml.scripts.motion_process import recover_from_ric
                with torch.inference_mode():
                    if text not in g.text_cache:
                        # Bounded cache avoids unbounded GPU growth in long sessions.
                        if len(g.text_cache)>=32:g.text_cache.pop(next(iter(g.text_cache)))
                        g.text_cache[text]=g.model.encode_text([text])
                    y=dict(text=[text],text_embed=g.text_cache[text],
                           prefix=torch.as_tensor(self.prefix,device=g.device),
                           scale=torch.tensor([7.5],device=g.device),
                           lengths=torch.tensor([40],device=g.device),
                           mask=torch.ones((1,1,1,40),dtype=torch.bool,device=g.device))
                    # fork_rng prevents this worker from perturbing other users of torch RNG.
                    devices=[torch.device(g.device)] if str(g.device).startswith('cuda') else []
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(self.seed+self.index)
                        sample=g.diffusion.p_sample_loop(g.guided,(1,263,1,40),
                            clip_denoised=False,model_kwargs={'y':y},device=g.device,progress=False)
                    normalized=sample.detach().cpu().numpy()
                    features=normalized[0,:,0,:].T*g.std+g.mean
                    # Include prefix in RIC integration so first prediction is continuous.
                    full=np.concatenate([self.prefix[0,:,0,:].T*g.std+g.mean,features])
                    decoded=recover_from_ric(torch.from_numpy(full.astype(np.float32)),22).numpy()
                    # Every RIC decode starts at yaw zero. Align its prefix back to
                    # the actual last displayed/generated prefix, preventing a
                    # heading reset at each autoregressive two-second boundary.
                    old=decoded[19,16]-decoded[19,17]
                    new=self.anchor_xyz[-1,16]-self.anchor_xyz[-1,17]
                    old[1]=0;new[1]=0
                    align=between(old,new)
                    xyz=align.apply((decoded[20:]-decoded[19,0]).reshape(-1,3)).reshape(40,22,3)
                    next_prefix=normalized[...,-20:].copy()
            else:
                # Replay is explicitly cached native motion, not text-conditioned generation.
                start=g.replay_prefix+self.index*40
                tail=g.reference_xyz[g.replay_prefix:]
                if len(tail)==0:raise ValueError('EMPTY_REPLAY')
                # Cyclic cached replay only validates transport/retargeting; no AR claim.
                xyz=tail[(np.arange(40)+self.index*40)%len(tail)]
                next_prefix=self.prefix
            if self.closed:raise RuntimeError('MOTION_SESSION_CLOSED')
            if self.head_parameters is None:
                allowed=set(PROFILES[self.profile])
                frames=xyz_to_vrm(xyz,self.rig,self.reference,self.previous,controlled_bones=allowed)
                frames=[{k:v for k,v in f.items() if k in allowed} for f in frames]
            if self.duration is not None:
                # Model chunks remain 2s; renderer receives only the requested
                # finite tail. Timing is quantised to the 50ms motion grid.
                remaining=int(np.ceil(self.duration/50))-self.index*40
                if remaining<=0:raise ValueError('FINITE_MOTION_ALREADY_FINISHED')
                frames=frames[:min(40,remaining)]
            if not all(f for f in frames):raise ValueError('EMPTY_RETARGETED_MOTION')
            self.prefix=next_prefix;self.previous=frames[-1]
            self.anchor_xyz=xyz[-20:].copy()
            result=dict(type='motion_chunk',plan_id=self.plan_id,step_id=self.step_id,
                epoch=self.epoch,rig_revision=self.rig.revision,fps=20,frames=frames,
                chunk_index=self.index,first_chunk=self.index==0,body_profile=self.profile,
                finite_duration_ms=self.duration,generation_ms=(time.perf_counter()-started)*1000,
                source='procedural_head' if self.head_parameters is not None else ('dip' if g.mode=='dip' else 'cached_replay'),
                generator='procedural_head' if self.head_parameters is not None else g.mode,model_load_count=g.load_count,
                limitations=['position-only swing fit; wrist/finger twist not generated',
                             'semantic instruction adherence is not guaranteed'])
            self.index+=1;self.text=text
            return result
