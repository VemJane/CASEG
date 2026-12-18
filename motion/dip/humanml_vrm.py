"""HumanML22 <-> normalized VRM adapters. XYZW quaternions, metres, Y up.

Position-only retargeting cannot recover axial twist, fingers, or wrist rotation.
Those DOFs remain at the supplied reference pose; this module does not claim
that DiP obeys hard semantic constraints.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

NAMES = ['hips','leftUpperLeg','rightUpperLeg','spine','leftLowerLeg',
         'rightLowerLeg','chest','leftFoot','rightFoot','upperChest',
         'leftToes','rightToes','neck','leftShoulder','rightShoulder',
         'head','leftUpperArm','rightUpperArm','leftLowerArm','rightLowerArm',
         'leftHand','rightHand']
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
CHAINS = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],
          [9,14,17,19,21],[9,13,16,18,20]]
PROFILES = {'upper_body':['spine','chest','upperChest','neck','head','leftShoulder','leftUpperArm','leftLowerArm','rightShoulder','rightUpperArm','rightLowerArm'],
            'right_arm':['rightShoulder','rightUpperArm','rightLowerArm'],
            'left_arm':['leftShoulder','leftUpperArm','leftLowerArm'],
            'both_arms':['leftShoulder','leftUpperArm','leftLowerArm',
                         'rightShoulder','rightUpperArm','rightLowerArm'],
            'head_pitch':['neck','head']}


def quat(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('INVALID_QUATERNION')
    return q / np.linalg.norm(q)


def between(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if min(np.linalg.norm(a),np.linalg.norm(b)) < 1e-7:
        return Rotation.identity()
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    cross, dot = np.cross(a,b), float(np.clip(a@b,-1,1))
    if dot < -0.999999:
        axis = np.cross(a, [1,0,0] if abs(a[0]) < .8 else [0,1,0])
        return Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.pi)
    return Rotation.from_quat(quat([*cross,1+dot]))


class Rig:
    def __init__(self, data):
        self.revision = data.get('revision', data.get('rig_revision'))
        if not self.revision:
            raise ValueError('RIG_REVISION_REQUIRED')
        self.bones = data['bones']
        # Normalized bone.localQuaternion excludes the enclosing VRM/stage
        # transform, while getWorldPosition includes it. Keep that parent
        # rotation explicitly so FK uses one coordinate system throughout.
        self.root_world = Rotation.from_quat(quat(data.get('root_world_quaternion',[0,0,0,1])))
        forward = np.asarray(data.get('forward', []),float)
        if forward.shape != (3,) or not np.isfinite(forward).all() or abs(forward[1]) > .01:
            raise ValueError('RIG_FORWARD_REQUIRED: horizontal world-space forward')
        if np.linalg.norm(forward) < .1:
            raise ValueError('INVALID_RIG_FORWARD')
        self.forward = forward/np.linalg.norm(forward)
        self.to_world = between([0,0,1], self.forward)
        self.rest_world = {}
        self.rest_pos = {}
        for name, b in self.bones.items():
            self.rest_pos[name] = np.asarray(b['rest_world_position'],float)
            if self.rest_pos[name].shape != (3,) or not np.isfinite(self.rest_pos[name]).all():
                raise ValueError('INVALID_REST_POSITION:'+name)
            quat(b['rest_local_quaternion'])
        def world(name, visiting):
            if name in self.rest_world:
                return self.rest_world[name]
            if name in visiting:
                raise ValueError('CYCLIC_RIG')
            b = self.bones[name]
            parent = b.get('parent')
            p = world(parent,visiting|{name}) if parent in self.bones else self.root_world
            self.rest_world[name] = p * Rotation.from_quat(quat(b['rest_local_quaternion']))
            return self.rest_world[name]
        for name in self.bones:
            world(name,set())
        required = set(NAMES) - {'upperChest','leftToes','rightToes'}
        missing = sorted(required - self.bones.keys())
        if missing:
            raise ValueError('MISSING_RIG_BONES:'+','.join(missing))
        # Reference hip-leg lengths must be physical metres, not pixel/model units.
        leg = np.linalg.norm(self.rest_pos['leftUpperLeg']-self.rest_pos['leftLowerLeg'])
        if not .05 < leg < 1.2:
            raise ValueError('RIG_UNITS_MUST_BE_METRES')

    def fk(self, pose):
        rots, positions = {}, {}
        def visit(name):
            if name in rots:
                return
            b = self.bones[name]; parent = b.get('parent')
            local = Rotation.from_quat(quat(pose.get(name,b['rest_local_quaternion'])))
            if parent in self.bones:
                visit(parent)
                offset = self.rest_world[parent].inv().apply(self.rest_pos[name]-self.rest_pos[parent])
                positions[name] = positions[parent] + rots[parent].apply(offset)
                rots[name] = rots[parent]*local
            else:
                positions[name] = self.rest_pos[name].copy()
                rots[name] = self.root_world*local
        for name in self.bones:
            visit(name)
        return positions,rots

    def to_xyz(self, pose):
        positions,_ = self.fk(pose)
        p = dict(positions)
        if 'upperChest' not in p:
            # Virtual middle spine: preserve three distinct HML spine segments.
            p['upperChest'] = p['chest']
            p['chest'] = (p['spine']+p['upperChest'])/2
        for side in ('left','right'):
            if side+'Toes' not in p:
                p[side+'Toes'] = p[side+'Foot'] + self.forward*.12
        out = np.stack([p[n] for n in NAMES])
        return self.to_world.inv().apply(out)


def resample_history(history, rig, count=21):
    """21 displayed poses over 1000ms -> 20 finite-difference feature frames."""
    if len(history) < 2:
        raise ValueError('PREFIX_NOT_READY: need displayed pose history')
    times = np.array([h['t_ms'] for h in history],float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('HISTORY_TIMESTAMPS_MUST_INCREASE')
    if times[-1]-times[0] < 999:
        raise ValueError('PREFIX_NOT_READY: need >=1000ms displayed history')
    sample_times = np.linspace(times[-1]-1000,times[-1],count)
    if np.max(np.diff(times)[np.searchsorted(times,times[-1]-1000,side='right')-1:]) > 250:
        raise ValueError('PREFIX_NOT_READY: displayed history gap exceeds 250ms')
    poses=[]
    for t in sample_times:
        i=max(0,min(len(times)-2,np.searchsorted(times,t,side='right')-1))
        alpha=(t-times[i])/(times[i+1]-times[i]); pose={}
        for name,b in rig.bones.items():
            # A partial history would silently invent the unobserved pose.
            if name not in history[i]['bones'] or name not in history[i+1]['bones']:
                raise ValueError('INCOMPLETE_DISPLAYED_HISTORY:'+name)
            keys=Rotation.from_quat([quat(history[i]['bones'][name]),quat(history[i+1]['bones'][name])])
            pose[name]=Slerp([0,1],keys)([np.clip(alpha,0,1)])[0].as_quat().tolist()
        poses.append(pose)
    return np.stack([rig.to_xyz(p) for p in poses]),poses[-1]


def encode_prefix(history, rig, mean, std, reference_xyz):
    """Uses official HumanML extraction and model-reference limb lengths."""
    import torch
    from data_loaders.humanml.common.skeleton import Skeleton
    from data_loaders.humanml.scripts.motion_process import extract_features
    from data_loaders.humanml.utils.paramUtil import t2m_raw_offsets,t2m_kinematic_chain
    xyz, reference_pose = resample_history(history,rig)
    raw=torch.from_numpy(t2m_raw_offsets).float()
    src=Skeleton(raw,t2m_kinematic_chain,'cpu')
    src_offsets=src.get_offsets_joints(torch.from_numpy(xyz[0]).float()).numpy()
    target_lengths=np.array([0]+[np.median(np.linalg.norm(reference_xyz[:,i]-reference_xyz[:,PARENTS[i]],axis=-1)) for i in range(1,22)])
    target=torch.from_numpy(t2m_raw_offsets*target_lengths[:,None]).float()
    ratio=(target_lengths[4]+target_lengths[7])/(np.linalg.norm(src_offsets[4])+np.linalg.norm(src_offsets[7]))
    q=src.inverse_kinematics_np(xyz,[2,1,17,16])
    src.set_offset(target)
    xyz=src.forward_kinematics_np(q,xyz[:,0]*ratio)
    xyz[:,:,1]-=xyz[:,:,1].min()
    xyz[:,:,0]-=xyz[0,0,0]; xyz[:,:,2]-=xyz[0,0,2]
    features=extract_features(xyz,.002,raw,t2m_kinematic_chain,[2,1,17,16],[8,11],[7,10])
    prefix=((features[-20:]-mean)/std).T[None,:,None,:].astype(np.float32)
    if prefix.shape!=(1,263,1,20) or not np.isfinite(prefix).all():
        raise ValueError('INVALID_HUMANML_PREFIX')
    return prefix,reference_pose


def xyz_to_vrm(xyz, rig, reference_pose, previous=None,controlled_bones=None):
    """Swing-fit observed limb directions, preserving reference axial twist.

    Leaves have no observable direction; no wrist/finger rotations are emitted.
    Head uses the neck->head direction, an approximation rather than true gaze.
    """
    xyz=np.asarray(xyz,float)
    if xyz.ndim!=3 or xyz.shape[1:]!=(22,3) or not np.isfinite(xyz).all():
        raise ValueError('INVALID_HUMANML_XYZ')
    ref_positions,ref_rots=rig.fk(reference_pose)
    children={name:[] for name in rig.bones}
    for name,b in rig.bones.items():
        if b.get('parent') in children:children[b['parent']].append(name)
    mapping={n:i for i,n in enumerate(NAMES)}
    frames=[]; prev=previous or {}
    # Order is topology-safe for normalized humanoid bones.
    order=[]
    def visit(n):
        if n in order:return
        p=rig.bones[n].get('parent')
        if p in rig.bones:visit(p)
        order.append(n)
    for n in rig.bones:visit(n)
    for points in xyz:
        points=rig.to_world.apply(points-points[0])
        world={}; frame={}
        for name in order:
            b=rig.bones[name]; parent=b.get('parent')
            pworld=world.get(parent,rig.root_world)
            candidates=[c for c in children[name] if c in mapping]
            # Prioritise chain direction; shoulder branches should not twist chest.
            preferred={'hips':'spine','spine':'chest','chest':'upperChest','upperChest':'neck','neck':'head'}
            if preferred.get(name) in candidates:candidates=[preferred[name]]
            controlled=controlled_bones is None or name in controlled_bones
            if controlled and name in mapping and candidates and name not in ('leftHand','rightHand'):
                c=candidates[0]
                old=ref_positions[c]-ref_positions[name]
                new=points[mapping[c]]-points[mapping[name]]
                world[name]=between(old,new)*ref_rots[name]
                local=pworld.inv()*world[name]
                q=local.as_quat()
                if name in prev and q@np.asarray(prev[name])<0:q=-q
                frame[name]=q.tolist()
            else:
                local=Rotation.from_quat(quat(reference_pose.get(name,b['rest_local_quaternion'])))
                world[name]=pworld*local
        # HumanML exposes neck/head centres but not a head-tip orientation.
        # Propagate the observed neck swing to head only in the optional profile.
        if 'neck' in frame and 'head' in rig.bones:
            frame['head']=list(reference_pose.get('head',rig.bones['head']['rest_local_quaternion']))
        frames.append(frame);prev=frame
    return frames
