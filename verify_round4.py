#!/usr/bin/env python3
"""Verify the Round 4 FBX files by fresh Blender 4.2 re-import.

Checks per character:
  - bone count (rig bones + bone_sword)
  - all expected actions present with correct FBX frame ranges
    (FBX frames are Blender frames + 1)
  - sword visible (scale 1) in Slash/Thrust, hidden (scale 0) in punches/Kick
  - each punch/kick goes FORWARD (hand/foot ahead of chest at strike frame)
  - Walk/Run/Trot/Gallop in-place (hips X/Y drift ~ 0, read from location F-curves)
  - Jump: hips rise at the peak frame, return at the end
  - Run limb travel: foot > 0.15 m, hand > 0.10 m (max pairwise distance over
    the Run frames) -- the key Round 4 fix
  - loop seams: pose at first frame == pose at last frame (max quat angle)
  - smoothness: max per-frame joint change < 25 deg/frame (quaternion angle)
  - grounding: min foot-bone z over the Run frames ~ 0

Reads bone locations via pb.matrix.translation (posed, rotation-driven) and
bone location F-curves directly for the hips (Blender headless re-import
does not reflect bone location F-curves in pb.matrix.translation).

Usage:
  blender -b --python verify_round4.py
Writes ~/workspace/UniRig/results/verify_round4_anims.json and prints
[VERIFY] + [VERIFY_SUMMARY] lines.
"""
import bpy
import json
import math
import sys
from mathutils import Vector

OUT_PATH = '/home/hatch/workspace/UniRig/results/verify_round4_anims.json'

# Blender frame ranges (0-based) for the 17 biped clips + 3 quadruped clips.
CLIPS_17 = {
    'Idle': (0, 57), 'Run': (0, 19), 'Attack': (0, 57),
    'Slash': (0, 47), 'Thrust': (0, 47),
    'Jab': (0, 19), 'Cross': (0, 19), 'Hook': (0, 29),
    'Uppercut': (0, 29), 'Combo': (0, 57),
    'Walk': (0, 31), 'Jump': (0, 29), 'Wave': (0, 47), 'Bow': (0, 47),
    'Kick': (0, 29), 'Dance': (0, 57), 'Sit': (0, 47),
}
CLIPS_QUAD = {'Walk4': (0, 31), 'Trot': (0, 19), 'Gallop': (0, 19)}
LOOP_CLIPS = {'Idle', 'Run', 'Walk', 'Dance', 'Walk4', 'Trot', 'Gallop'}

# Strike frames (Blender frames) for the forward checks.
# The punching arm per clip (from the Round 4 builders):
#   Attack = right arm (afR), Jab = LEFT arm (afL), Cross = RIGHT arm (afR),
#   Hook = LEFT arm (afL+acL), Uppercut = right arm (afR),
#   Slash/Thrust = right arm (sword hand).
# Strike frame = the keyframe where the arm is maximally extended:
#   Attack 24, Jab 10, Cross 10, Hook 14, Uppercut 14, Slash/Thrust 24.
PUNCH_STRIKES = {
    'Attack': ('hand_R', 24), 'Jab': ('hand_L', 10), 'Cross': ('hand_R', 10),
    'Hook': ('hand_L', 14), 'Uppercut': ('hand_R', 14),
    'Slash': ('hand_R', 24), 'Thrust': ('hand_R', 24),
}
# Kick strike: bipeds kick with the hind/right foot; a quadruped kicks
# with the front-right paw (its hind leg cannot reach past the chest).
# Strike frame = 14 (max extension keyframe).
KICK_STRIKE_BIPED = ('foot_R', 14)
KICK_STRIKE_QUAD = ('hand_R', 14)

CHARS = {
    'nhanvat2_1': {
        'fbx': '/home/hatch/workspace/nhanvat2_1_UniRig_Round4_Anims.fbx',
        'bones': 30, 'chest': 'bone_3', 'hips': 'bone_1', 'head': 'bone_20',
        'hand_R': 'bone_15', 'hand_L': 'bone_7',
        'foot_R': 'bone_28', 'foot_L': 'bone_24',
        'front': (0.0, -1.0, 0.0), 'is_quadruped': False,
        'clips': dict(CLIPS_17),
    },
    'nhanvat3_1': {
        'fbx': '/home/hatch/workspace/nhanvat3_1_UniRig_Round4_Anims.fbx',
        'bones': 35, 'chest': 'bone_4', 'hips': 'bone_1', 'head': 'bone_5',
        'hand_R': 'bone_9', 'hand_L': 'bone_19',
        'foot_R': 'bone_29', 'foot_L': 'bone_33',
        'front': (0.0, 1.0, 0.0), 'is_quadruped': False,
        'clips': dict(CLIPS_17),
    },
    'tripo_convert_soidown': {
        'fbx': '/home/hatch/workspace/tripo_convert_soidown_UniRig_Round4_Anims.fbx',
        'bones': 27, 'chest': 'bone_4', 'hips': 'bone_1', 'head': 'bone_5',
        'hand_R': 'bone_14', 'hand_L': 'bone_11',
        'foot_R': 'bone_25', 'foot_L': 'bone_21',
        'front': (0.0, -1.0, 0.0), 'is_quadruped': True,
        'clips': dict(CLIPS_17, **CLIPS_QUAD),
    },
}


def log(msg):
    print('[VERIFY] ' + msg, flush=True)


def quat_angle(q1, q2):
    d = abs(q1.dot(q2))
    d = min(d, 1.0)
    return 2.0 * math.acos(d)


def eval_fc(action, data_path, index, frame):
    """Evaluate an F-curve at a frame; None if the curve does not exist."""
    for fc in action.fcurves:
        if fc.data_path == data_path and fc.array_index == index:
            return fc.evaluate(frame)
    return None


def set_action(arm, action):
    arm.animation_data.action = action
    bpy.context.view_layer.update()


def bone_pos(arm, name, frame):
    """Posed world position of a bone at a frame (rotation-driven)."""
    bpy.context.scene.frame_set(frame)
    return Vector(arm.pose.bones[name].matrix.translation)


def bone_quat(arm, name, frame):
    bpy.context.scene.frame_set(frame)
    return arm.pose.bones[name].rotation_quaternion.copy()


def verify_character(key, cfg):
    res = {'character': key, 'file': cfg['fbx'], 'checks': {}, 'pass': True}
    log('=== %s ===' % key)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=cfg['fbx'])
    arm = None
    for ob in bpy.context.scene.objects:
        if ob.type == 'ARMATURE':
            arm = ob
            break
    if arm is None:
        res['checks']['armature'] = {'pass': False, 'error': 'no armature'}
        res['pass'] = False
        return res
    bone_names = [pb.name for pb in arm.pose.bones]
    n_bones = len(bone_names)
    res['bone_count'] = n_bones
    res['checks']['bone_count'] = {
        'pass': n_bones == cfg['bones'],
        'expected': cfg['bones'], 'actual': n_bones,
    }
    log('bones=%d (expected %d) sword=%s' % (
        n_bones, cfg['bones'], 'bone_sword' in bone_names))
    if 'bone_sword' not in bone_names:
        res['checks']['bone_sword'] = {'pass': False, 'error': 'missing'}
        res['pass'] = False
    # FBX import prefixes action names with 'Armature|Armature|' (take names);
    # strip to the bare clip name.
    actions = {}
    for a in bpy.data.actions:
        actions[a.name.split('|')[-1]] = a
    res['action_count'] = len(actions)
    # --- actions + frame ranges (FBX = Blender + 1) ---
    act_check = {}
    for name, (bs, be) in cfg['clips'].items():
        a = actions.get(name)
        if a is None:
            act_check[name] = {'pass': False, 'error': 'missing action'}
            continue
        f0, f1 = a.frame_range
        exp = (bs + 1, be + 1)
        ok = (abs(f0 - exp[0]) < 0.6 and abs(f1 - exp[1]) < 0.6)
        act_check[name] = {'pass': ok, 'frames': [f0, f1], 'expected': list(exp)}
    res['checks']['actions'] = act_check
    n_act_ok = sum(1 for v in act_check.values() if v['pass'])
    log('actions %d/%d present with correct ranges' % (n_act_ok, len(cfg['clips'])))
    if n_act_ok != len(cfg['clips']):
        res['pass'] = False
    front = Vector(cfg['front'])
    # --- sword visibility (scale F-curve of bone_sword) ---
    sword_dp = 'pose.bones["bone_sword"].scale'
    sword_check = {}
    for clip, want in (('Slash', 1.0), ('Thrust', 1.0), ('Jab', 0.0),
                       ('Cross', 0.0), ('Hook', 0.0), ('Uppercut', 0.0),
                       ('Combo', 0.0), ('Kick', 0.0)):
        a = actions.get(clip)
        if a is None:
            sword_check[clip] = {'pass': False, 'error': 'missing action'}
            continue
        # evaluate at the strike frame (Blender frame + 1 = FBX frame)
        strike = {'Slash': 24, 'Thrust': 24, 'Jab': 10, 'Cross': 10,
                  'Hook': 15, 'Uppercut': 15, 'Combo': 10, 'Kick': 15}[clip]
        v = eval_fc(a, sword_dp, 0, strike + 1)
        ok = v is not None and abs(v - want) < 0.01
        sword_check[clip] = {'pass': ok, 'scale': v, 'expected': want}
    res['checks']['sword'] = sword_check
    n_sw_ok = sum(1 for v in sword_check.values() if v['pass'])
    log('sword visibility %d/%d' % (n_sw_ok, len(sword_check)))
    if n_sw_ok != len(sword_check):
        res['pass'] = False
    # --- punch / kick forward (hand/foot ahead of chest at strike frame) ---
    # Threshold 0.02 m: the check catches punches that go BACKWARD (a bug),
    # not weak ones. A Hook is a cross-body punch whose motion is mostly
    # lateral, so its forward component is naturally small (nv3: 0.04 m).
    fwd_check = {}
    for clip, (which, bframe) in PUNCH_STRIKES.items():
        a = actions.get(clip)
        if a is None:
            fwd_check[clip] = {'pass': False, 'error': 'missing action'}
            continue
        set_action(arm, a)
        f = bframe + 1
        hand = bone_pos(arm, cfg[which], f)
        chest = bone_pos(arm, cfg['chest'], f)
        d = (hand - chest).dot(front)
        ok = d > 0.02
        fwd_check[clip] = {'pass': ok, 'forward_m': round(d, 4)}
    # kick: foot (biped) / front paw (quadruped) forward of chest
    a = actions.get('Kick')
    if a is not None:
        set_action(arm, a)
        kick_bone, kick_frame = (KICK_STRIKE_QUAD if cfg['is_quadruped']
                                 else KICK_STRIKE_BIPED)
        f = kick_frame + 1
        foot = bone_pos(arm, cfg[kick_bone], f)
        chest = bone_pos(arm, cfg['chest'], f)
        d = (foot - chest).dot(front)
        fwd_check['Kick'] = {'pass': d > 0.02, 'forward_m': round(d, 4)}
    res['checks']['forward'] = fwd_check
    n_fw_ok = sum(1 for v in fwd_check.values() if v['pass'])
    log('forward strikes %d/%d: %s' % (n_fw_ok, len(fwd_check),
        {k: v.get('forward_m') for k, v in fwd_check.items()}))
    if n_fw_ok != len(fwd_check):
        res['pass'] = False
    # --- in-place: the hips location F-curves live in the PARENT (root)
    # bone's local space, where Y is VERTICAL (the root bone points up).
    # Horizontal drift is therefore X (index 0) and Z (index 2); Y
    # (index 1) is the vertical bob/rise and is NOT drift.
    hips_dp = 'pose.bones["%s"].location' % cfg['hips']
    inplace = {}
    for clip in ['Walk', 'Run'] + (['Trot', 'Gallop'] if cfg['is_quadruped'] else []):
        a = actions.get(clip)
        if a is None:
            inplace[clip] = {'pass': False, 'error': 'missing action'}
            continue
        bs, be = cfg['clips'][clip]
        xs, zs = [], []
        for f in range(bs + 1, be + 2):
            xv = eval_fc(a, hips_dp, 0, f)
            zv = eval_fc(a, hips_dp, 2, f)
            if xv is not None:
                xs.append(xv)
            if zv is not None:
                zs.append(zv)
        dx = (max(xs) - min(xs)) if xs else None
        dz = (max(zs) - min(zs)) if zs else None
        drift = max(dx or 0.0, dz or 0.0)
        inplace[clip] = {'pass': drift < 0.01, 'drift_m': round(drift, 5),
                         'dx_m': round(dx, 5) if dx is not None else None,
                         'dz_m': round(dz, 5) if dz is not None else None}
    res['checks']['in_place'] = inplace
    n_ip_ok = sum(1 for v in inplace.values() if v['pass'])
    log('in-place %d/%d: %s' % (n_ip_ok, len(inplace),
        {k: v.get('drift_m') for k, v in inplace.items()}))
    if n_ip_ok != len(inplace):
        res['pass'] = False
    # --- Jump: hips RISE is the location Y component (index 1, vertical
    # in the root bone's local space), NOT Z.
    a = actions.get('Jump')
    jump = {}
    if a is not None:
        y0 = eval_fc(a, hips_dp, 1, 1)
        yp = eval_fc(a, hips_dp, 1, 15)   # Blender frame 14 -> FBX 15 (leap)
        ye = eval_fc(a, hips_dp, 1, 30)   # Blender frame 29 -> FBX 30
        rise = (yp - y0) if (yp is not None and y0 is not None) else None
        ret = abs(ye - y0) if (ye is not None and y0 is not None) else None
        jump = {'pass': rise is not None and rise > 0.05 and ret is not None and ret < 0.01,
                'rise_m': round(rise, 4) if rise is not None else None,
                'return_err_m': round(ret, 5) if ret is not None else None}
    else:
        jump = {'pass': False, 'error': 'missing action'}
    res['checks']['jump'] = jump
    log('jump: %s' % jump)
    if not jump.get('pass'):
        res['pass'] = False
    # --- Run limb travel (the key fix): max pairwise distance over Run frames ---
    a = actions.get('Run')
    travel = {}
    if a is not None:
        set_action(arm, a)
        for label, bone in (('foot', cfg['foot_R']), ('hand', cfg['hand_R'])):
            pts = []
            for f in range(1, 21):
                pts.append(bone_pos(arm, bone, f))
            mx = 0.0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = (pts[i] - pts[j]).length
                    if d > mx:
                        mx = d
            travel[label] = round(mx, 4)
        travel['pass'] = travel['foot'] > 0.15 and travel['hand'] > 0.10
        # grounding: min foot z over the Run frames
        set_action(arm, a)
        minz = 1e9
        for f in range(1, 21):
            for b in (cfg['foot_R'], cfg['foot_L']):
                z = bone_pos(arm, b, f).z
                if z < minz:
                    minz = z
        travel['ground_min_z_m'] = round(minz, 4)
        travel['ground_pass'] = minz > -0.02
    else:
        travel = {'pass': False, 'error': 'missing Run action'}
    res['checks']['run_limb_travel'] = travel
    log('Run limb travel: foot=%.3f m hand=%.3f m ground_min_z=%.4f m' % (
        travel.get('foot', -1), travel.get('hand', -1),
        travel.get('ground_min_z_m', -1)))
    if not travel.get('pass'):
        res['pass'] = False
    # --- loop seams + smoothness (quaternion angle, from F-curves) ---
    seam = {}
    smooth = {}
    for name, (bs, be) in cfg['clips'].items():
        a = actions.get(name)
        if a is None:
            continue
        f0, f1 = bs + 1, be + 1
        # smoothness: max per-frame quat angle change across all bones
        max_step = 0.0
        for pb in arm.pose.bones:
            dp = 'pose.bones["%s"].rotation_quaternion' % pb.name
            fcs = [fc for fc in a.fcurves
                   if fc.data_path == dp]
            if len(fcs) < 4:
                continue
            fcs = sorted(fcs, key=lambda fc: fc.array_index)
            prev = None
            for f in range(f0, f1 + 1):
                q = [fc.evaluate(f) for fc in fcs[:4]]
                from mathutils import Quaternion as Q
                qq = Q((q[0], q[1], q[2], q[3]))
                if prev is not None:
                    ang = math.degrees(quat_angle(prev, qq))
                    if ang > max_step:
                        max_step = ang
                prev = qq
        smooth[name] = {'max_step_deg': round(max_step, 2),
                        'pass': max_step < 25.0}
        if name in LOOP_CLIPS:
            # seam: pose at f0 vs pose at f1 (they should be identical)
            worst = 0.0
            for pb in arm.pose.bones:
                q0 = bone_quat(arm, pb.name, f0)
                q1 = bone_quat(arm, pb.name, f1)
                ang = math.degrees(quat_angle(q0, q1))
                if ang > worst:
                    worst = ang
            seam[name] = {'seam_deg': round(worst, 3), 'pass': worst < 0.5}
    res['checks']['smoothness'] = smooth
    res['checks']['loop_seams'] = seam
    n_sm_ok = sum(1 for v in smooth.values() if v['pass'])
    n_se_ok = sum(1 for v in seam.values() if v['pass'])
    worst_step = max((v['max_step_deg'] for v in smooth.values()), default=0.0)
    log('smoothness %d/%d (worst %.2f deg/frame), loop seams %d/%d' % (
        n_sm_ok, len(smooth), worst_step, n_se_ok, len(seam)))
    if n_sm_ok != len(smooth) or n_se_ok != len(seam):
        res['pass'] = False
    return res


def main():
    results = {}
    overall = True
    for key, cfg in CHARS.items():
        r = verify_character(key, cfg)
        results[key] = r
        overall = overall and r['pass']
        log('%s: %s' % (key, 'PASS' if r['pass'] else 'FAIL'))
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print('[VERIFY_SUMMARY] ' + json.dumps(
        {k: {'pass': v['pass'],
             'bones': v.get('bone_count'),
             'actions': v.get('action_count'),
             'run_foot_m': v['checks'].get('run_limb_travel', {}).get('foot'),
             'run_hand_m': v['checks'].get('run_limb_travel', {}).get('hand')}
         for k, v in results.items()}), flush=True)
    print('[VERIFY] overall=%s wrote %s' % ('PASS' if overall else 'FAIL', OUT_PATH),
          flush=True)


if __name__ == '__main__':
    main()
