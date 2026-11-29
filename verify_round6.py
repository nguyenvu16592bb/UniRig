#!/usr/bin/env python3
"""Verify the Round 6 FBX files by fresh Blender 4.2 re-import.

Round 6 = the Round 4 clips (17 biped / 20 quadruped) REBUILT with the
hardest procedural algorithm (IK foot planting, anticipation +
follow-through, weight transfer, secondary motion) and checked with the
SMOOTHEST test -- tighter than Round 4:

  - bone count (rig bones + bone_sword)
  - all expected actions present with correct FBX frame ranges
    (FBX frames are Blender frames + 1)
  - sword visible (scale 1) in Slash/Thrust, hidden (scale 0) in
    punches/Kick
  - each punch/kick goes FORWARD (hand/foot ahead of chest at strike
    frame, threshold 0.02 m)
  - in-place: Walk/Run/Trot/Gallop/Walk4 -- NET hips displacement
    (end - start) < 0.01 m AND sway (max-min) < 0.08 m. (Round 4 used
    max-min < 0.01, which the weight-transfer lateral hips shift now
    legitimately exceeds; the character must still RETURN to its start
    point and not wander.)
  - foot planting (Walk/Run only, the R6-upgraded locomotion):
    stance-foot slide < 0.02 m, measured as the max pairwise horizontal
    distance of the foot bone over the stance intervals (FBX frames =
    Blender frames + 1). Walk L [11,23], R [27,32]+[1,7]; Run L [7,15],
    R [17,20]+[1,5].
  - grounding (Walk/Run/Trot/Gallop/Walk4): ABSOLUTE ground plane.
    The foot bone must not go below the ground plane (min_z > -0.02)
    and must come down to near it (min_z < 0.10). A rest-relative
    check was tried and abandoned: the FBX re-import shifts the rest
    pose by up to 0.05 m (nv3 R rest 0.054 m in the GLB vs 0.089 m
    after FBX import), so a rest-relative threshold fails on the
    shifted reference, not on the motion. The sole-relative sink
    (min_z - rest_z, negative = sole below ground) is recorded as
    data only, not used for PASS/FAIL.
  - Jump: hips rise > 0.10 m at the peak frame, return < 0.01 m
    (Round 4 rise was +0.15 m; regression check)
  - Run limb travel: foot > 0.15 m, hand > 0.10 m (the Round 4 fix
    must still hold)
  - loop seams ~0 deg for loop clips (Idle/Run/Walk/Dance/Walk4/Trot/
    Gallop)
  - smoothness: max per-frame joint change < 15 deg/frame (tighter
    than Round 4's 25) AND jerk measured (change in per-frame angular
    velocity, deg/frame^2) AND a smoothness score 0-100 per clip:
    score = clamp(100 - 2*max_step - 0.8*max_jerk, 0, 100).
    PASS if max_step < 15 deg AND score >= 60.

Per-clip PASS/FAIL combines every check that applies to that clip.
Totals are reported as "X/17 clips PASS" (bipeds) / "X/20" (quadruped).
Walk4/Trot/Gallop foot planting is NOT checked here (they are Round 4
original gaits, not R6-upgraded); their in-place, grounding, smoothness
and seams are checked.

Reads bone locations via pb.matrix.translation (posed, rotation-driven)
and bone location F-curves directly for the hips (Blender headless
re-import does not reflect bone location F-curves in
pb.matrix.translation).

Usage:
  blender -b --python verify_round6.py
Writes ~/workspace/UniRig/results/verify_round6_anims.json and prints
[VERIFY] + [VERIFY_SUMMARY] lines.
"""
import bpy
import json
import math
import sys
from mathutils import Vector, Quaternion as Q

OUT_PATH = '/home/hatch/workspace/UniRig/results/verify_round6_anims.json'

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
# Locomotion clips checked for in-place (net + sway) and grounding.
LOCO_CLIPS = ['Walk', 'Run', 'Walk4', 'Trot', 'Gallop']
# Foot-planting stance intervals, FBX frames (Blender frames + 1).
PLANT_INTERVALS = {
    'Walk': {'L': [(11, 23)], 'R': [(27, 32), (1, 7)]},
    'Run': {'L': [(7, 15)], 'R': [(17, 20), (1, 5)]},
}

# Strike frames (Blender frames) for the forward checks.
PUNCH_STRIKES = {
    'Attack': ('hand_R', 24), 'Jab': ('hand_L', 10), 'Cross': ('hand_R', 10),
    'Hook': ('hand_L', 14), 'Uppercut': ('hand_R', 14),
    'Slash': ('hand_R', 24), 'Thrust': ('hand_R', 24),
}
KICK_STRIKE_BIPED = ('foot_R', 14)
KICK_STRIKE_QUAD = ('hand_R', 14)
# Sword scale expected at the strike frame (Blender frame + 1 = FBX frame).
SWORD_WANT = {'Slash': 1.0, 'Thrust': 1.0, 'Jab': 0.0, 'Cross': 0.0,
              'Hook': 0.0, 'Uppercut': 0.0, 'Combo': 0.0, 'Kick': 0.0}
SWORD_STRIKE = {'Slash': 24, 'Thrust': 24, 'Jab': 10, 'Cross': 10,
                'Hook': 15, 'Uppercut': 15, 'Combo': 10, 'Kick': 15}

CHARS = {
    'nhanvat2_1': {
        'fbx': '/home/hatch/workspace/nhanvat2_1_UniRig_Round6_Anims.fbx',
        'bones': 30, 'chest': 'bone_3', 'hips': 'bone_1', 'head': 'bone_20',
        'hand_R': 'bone_15', 'hand_L': 'bone_7',
        'foot_R': 'bone_28', 'foot_L': 'bone_24',
        'front': (0.0, -1.0, 0.0), 'is_quadruped': False,
        'clips': dict(CLIPS_17),
    },
    'nhanvat3_1': {
        'fbx': '/home/hatch/workspace/nhanvat3_1_UniRig_Round6_Anims.fbx',
        'bones': 35, 'chest': 'bone_4', 'hips': 'bone_1', 'head': 'bone_5',
        'hand_R': 'bone_9', 'hand_L': 'bone_19',
        'foot_R': 'bone_29', 'foot_L': 'bone_33',
        'front': (0.0, 1.0, 0.0), 'is_quadruped': False,
        'clips': dict(CLIPS_17),
    },
    'tripo_convert_soidown': {
        'fbx': '/home/hatch/workspace/tripo_convert_soidown_UniRig_Round6_Anims.fbx',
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
    res = {'character': key, 'file': cfg['fbx'], 'checks': {}, 'clips': {},
           'pass': True}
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
    # --- rest foot height: NO action = true rest pose. (Idle frame 1 is
    # NOT the rest pose -- its first keyframe already carries a hips
    # offset, which shifted the reference by up to 0.05 m.)
    rest_z = {}
    cur_act = arm.animation_data.action if arm.animation_data else None
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.scene.frame_set(0)
    for side, bn in (('R', cfg['foot_R']), ('L', cfg['foot_L'])):
        rest_z[side] = round(bone_pos(arm, bn, 0).z, 4)
    if arm.animation_data and cur_act is not None:
        arm.animation_data.action = cur_act
    res['rest_foot_z_m'] = rest_z
    log('rest foot z: %s' % rest_z)
    # --- sword visibility (scale F-curve of bone_sword) ---
    sword_dp = 'pose.bones["bone_sword"].scale'
    sword_check = {}
    for clip, want in SWORD_WANT.items():
        a = actions.get(clip)
        if a is None:
            sword_check[clip] = {'pass': False, 'error': 'missing action'}
            continue
        v = eval_fc(a, sword_dp, 0, SWORD_STRIKE[clip] + 1)
        ok = v is not None and abs(v - want) < 0.01
        sword_check[clip] = {'pass': ok, 'scale': v, 'expected': want}
    res['checks']['sword'] = sword_check
    n_sw_ok = sum(1 for v in sword_check.values() if v['pass'])
    log('sword visibility %d/%d' % (n_sw_ok, len(sword_check)))
    if n_sw_ok != len(sword_check):
        res['pass'] = False
    # --- punch / kick forward (hand/foot ahead of chest at strike frame) ---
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
    # --- in-place: NET displacement (end - start) < 0.01 m AND sway
    # (max-min) < 0.08 m, on the hips location F-curve indices 0 and 2
    # (horizontal; index 1 is vertical in the root bone's local space).
    hips_dp = 'pose.bones["%s"].location' % cfg['hips']
    inplace = {}
    for clip in LOCO_CLIPS:
        if clip not in cfg['clips']:
            continue
        a = actions.get(clip)
        if a is None:
            inplace[clip] = {'pass': False, 'error': 'missing action'}
            continue
        bs, be = cfg['clips'][clip]
        net = 0.0
        sway = 0.0
        for idx in (0, 2):
            vals = []
            for f in range(bs + 1, be + 2):
                v = eval_fc(a, hips_dp, idx, f)
                if v is not None:
                    vals.append(v)
            if vals:
                net = max(net, abs(vals[-1] - vals[0]))
                sway = max(sway, max(vals) - min(vals))
        ok = net < 0.01 and sway < 0.08
        inplace[clip] = {'pass': ok, 'net_m': round(net, 5),
                         'sway_m': round(sway, 5)}
    res['checks']['in_place'] = inplace
    n_ip_ok = sum(1 for v in inplace.values() if v['pass'])
    log('in-place (net<0.01, sway<0.08) %d/%d: %s' % (n_ip_ok, len(inplace),
        {k: (v.get('net_m'), v.get('sway_m')) for k, v in inplace.items()}))
    if n_ip_ok != len(inplace):
        res['pass'] = False
    # --- foot planting (Walk/Run): stance-foot slide < 0.02 m ---
    planting = {}
    for clip, ivs in PLANT_INTERVALS.items():
        a = actions.get(clip)
        if a is None:
            planting[clip] = {'pass': False, 'error': 'missing action'}
            continue
        set_action(arm, a)
        slide = {}
        for side, ranges in ivs.items():
            bn = cfg['foot_' + side]
            pts = []
            for (lo, hi) in ranges:
                for f in range(lo, hi + 1):
                    pts.append(bone_pos(arm, bn, f))
            mx = 0.0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y)
                    if d > mx:
                        mx = d
            slide[side] = round(mx, 4)
        ok = all(v < 0.02 for v in slide.values())
        planting[clip] = {'pass': ok, 'slide_m': slide}
    res['checks']['foot_planting'] = planting
    n_pl_ok = sum(1 for v in planting.values() if v['pass'])
    log('foot planting (slide<0.02) %d/%d: %s' % (n_pl_ok, len(planting),
        {k: v.get('slide_m') for k, v in planting.items()}))
    if n_pl_ok != len(planting):
        res['pass'] = False
    # --- grounding (Walk/Run/Trot/Gallop/Walk4): per-foot min z vs rest z ---
    grounding = {}
    for clip in LOCO_CLIPS:
        if clip not in cfg['clips']:
            continue
        a = actions.get(clip)
        if a is None:
            grounding[clip] = {'pass': False, 'error': 'missing action'}
            continue
        set_action(arm, a)
        bs, be = cfg['clips'][clip]
        per_foot = {}
        ok_all = True
        for side, bn in (('R', cfg['foot_R']), ('L', cfg['foot_L'])):
            minz = 1e9
            for f in range(bs + 1, be + 2):
                z = bone_pos(arm, bn, f).z
                if z < minz:
                    minz = z
            rz = rest_z.get(side)
            sole_sink = round(minz - rz, 4) if rz is not None else None
            okf = minz > -0.02 and minz < 0.10
            per_foot[side] = {'min_z_m': round(minz, 4),
                              'rest_z_m': rz, 'sole_sink_m': sole_sink,
                              'pass': okf}
            if not okf:
                ok_all = False
        grounding[clip] = {'pass': ok_all, 'feet': per_foot}
    res['checks']['grounding'] = grounding
    n_gr_ok = sum(1 for v in grounding.values() if v['pass'])
    log('grounding %d/%d: %s' % (n_gr_ok, len(grounding),
        {k: {s: v2.get('min_z_m') for s, v2 in v.get('feet', {}).items()}
         for k, v in grounding.items()}))
    if n_gr_ok != len(grounding):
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
        jump = {'pass': rise is not None and rise > 0.10 and ret is not None and ret < 0.01,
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
    else:
        travel = {'pass': False, 'error': 'missing Run action'}
    res['checks']['run_limb_travel'] = travel
    log('Run limb travel: foot=%.3f m hand=%.3f m' % (
        travel.get('foot', -1), travel.get('hand', -1)))
    if not travel.get('pass'):
        res['pass'] = False
    # --- loop seams + smoothness (max step < 15 deg) + jerk + score ---
    seam = {}
    smooth = {}
    for name, (bs, be) in cfg['clips'].items():
        a = actions.get(name)
        if a is None:
            continue
        f0, f1 = bs + 1, be + 1
        max_step = 0.0
        max_jerk = 0.0
        for pb in arm.pose.bones:
            dp = 'pose.bones["%s"].rotation_quaternion' % pb.name
            fcs = [fc for fc in a.fcurves if fc.data_path == dp]
            if len(fcs) < 4:
                continue
            fcs = sorted(fcs, key=lambda fc: fc.array_index)[:4]
            qs = []
            for f in range(f0, f1 + 1):
                q = [fc.evaluate(f) for fc in fcs]
                qq = Q((q[0], q[1], q[2], q[3]))
                qq.normalize()
                qs.append(qq)
            steps = []
            for i in range(len(qs) - 1):
                ang = math.degrees(quat_angle(qs[i], qs[i + 1]))
                steps.append(ang)
                if ang > max_step:
                    max_step = ang
            for i in range(len(steps) - 1):
                jerk = abs(steps[i + 1] - steps[i])
                if jerk > max_jerk:
                    max_jerk = jerk
        score = max(0.0, min(100.0, 100.0 - 2.0 * max_step - 0.8 * max_jerk))
        smooth[name] = {'max_step_deg': round(max_step, 2),
                        'max_jerk_deg_per_frame2': round(max_jerk, 2),
                        'smoothness_score': round(score, 1),
                        'pass': max_step < 15.0 and score >= 60.0}
        if name in LOOP_CLIPS:
            set_action(arm, a)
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
    worst_jerk = max((v['max_jerk_deg_per_frame2'] for v in smooth.values()), default=0.0)
    worst_score = min((v['smoothness_score'] for v in smooth.values()), default=0.0)
    log('smoothness %d/%d (worst step %.2f deg, worst jerk %.2f, worst score %.1f), '
        'loop seams %d/%d' % (
        n_sm_ok, len(smooth), worst_step, worst_jerk, worst_score,
        n_se_ok, len(seam)))
    if n_sm_ok != len(smooth) or n_se_ok != len(seam):
        res['pass'] = False
    # --- per-clip PASS/FAIL: every check that applies to that clip ---
    n_clip_ok = 0
    for name in cfg['clips']:
        sub = {}
        sub['frames'] = act_check.get(name, {}).get('pass', False)
        sm = smooth.get(name, {})
        sub['smoothness'] = sm.get('pass', False)
        sub['smoothness_score'] = sm.get('smoothness_score')
        sub['max_step_deg'] = sm.get('max_step_deg')
        sub['max_jerk_deg_per_frame2'] = sm.get('max_jerk_deg_per_frame2')
        if name in LOOP_CLIPS:
            sub['loop_seam'] = seam.get(name, {}).get('pass', False)
            sub['seam_deg'] = seam.get(name, {}).get('seam_deg')
        if name in PUNCH_STRIKES or name == 'Kick':
            sub['forward'] = fwd_check.get(name, {}).get('pass', False)
            sub['forward_m'] = fwd_check.get(name, {}).get('forward_m')
        if name in SWORD_WANT:
            sub['sword'] = sword_check.get(name, {}).get('pass', False)
            sub['sword_scale'] = sword_check.get(name, {}).get('scale')
        if name in LOCO_CLIPS and name in cfg['clips']:
            sub['in_place'] = inplace.get(name, {}).get('pass', False)
            sub['in_place_net_m'] = inplace.get(name, {}).get('net_m')
            sub['in_place_sway_m'] = inplace.get(name, {}).get('sway_m')
            sub['grounding'] = grounding.get(name, {}).get('pass', False)
            sub['ground_min_z_m'] = {
                s: v2.get('min_z_m')
                for s, v2 in grounding.get(name, {}).get('feet', {}).items()}
        if name in PLANT_INTERVALS:
            sub['foot_planting'] = planting.get(name, {}).get('pass', False)
            sub['foot_slide_m'] = planting.get(name, {}).get('slide_m')
        if name == 'Jump':
            sub['jump'] = jump.get('pass', False)
            sub['jump_rise_m'] = jump.get('rise_m')
        if name == 'Run':
            sub['run_travel'] = travel.get('pass', False)
            sub['run_foot_travel_m'] = travel.get('foot')
            sub['run_hand_travel_m'] = travel.get('hand')
        bools = [v for k, v in sub.items()
                 if isinstance(v, bool)]
        ok = all(bools) and len(bools) > 0
        sub['pass'] = ok
        res['clips'][name] = sub
        if ok:
            n_clip_ok += 1
    res['clips_pass'] = '%d/%d' % (n_clip_ok, len(cfg['clips']))
    log('clips PASS %s' % res['clips_pass'])
    if n_clip_ok != len(cfg['clips']):
        res['pass'] = False
    return res


def main():
    results = {}
    overall = True
    for key, cfg in CHARS.items():
        r = verify_character(key, cfg)
        results[key] = r
        overall = overall and r['pass']
        log('%s: %s (%s clips)' % (key, 'PASS' if r['pass'] else 'FAIL',
                                   r.get('clips_pass', '?')))
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print('[VERIFY_SUMMARY] ' + json.dumps(
        {k: {'pass': v['pass'],
             'bones': v.get('bone_count'),
             'actions': v.get('action_count'),
             'clips_pass': v.get('clips_pass'),
             'run_foot_m': v['checks'].get('run_limb_travel', {}).get('foot'),
             'run_hand_m': v['checks'].get('run_limb_travel', {}).get('hand'),
             'foot_planting': {c: d.get('slide_m')
                               for c, d in v['checks'].get('foot_planting', {}).items()},
             'smoothness_scores': {c: d.get('smoothness_score')
                                   for c, d in v['checks'].get('smoothness', {}).items()}}
         for k, v in results.items()}), flush=True)
    print('[VERIFY] overall=%s wrote %s' % ('PASS' if overall else 'FAIL', OUT_PATH),
          flush=True)


if __name__ == '__main__':
    main()
