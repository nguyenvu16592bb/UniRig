"""animate_unirig_round6.py
Round 6 of the max UniRig expansion: upgrade the EXISTING clips (17 per
biped, 20 for soidown -- NO new clips, per user 2026-11-29 ~14:10 "Ko them
clip nua") with the HARDEST procedural animation algorithm we can run in
Blender, and the SMOOTHEST test.

Reuses the Round 4 foundation (import / orientation / layout-agnostic bone
mapper / empirical axis probing / key_pose / sword / smoothing) by exec'ing
animate_unirig_round4.py minus its trailing main() call -- do NOT edit the
Round 4 file.

Upgrades applied to the existing clips:
  (a) IK foot planting (keyed approximation): during Walk/Run stance the
      stance foot stays fixed -- the shin compensates the thigh swing by
      an empirically measured ratio r = k_thigh/k_shin, the ankle keeps
      the foot flat (an = sh - th), and the hips dip by the leg-fold amount
      so the planted foot stays on the ground. Target stance slide < 0.02 m.
  (b) Anticipation + follow-through: every strike gets a wind-up key
      4 frames before the peak (opposite direction) and an overshoot key
      (+8%) 3 frames after the peak, then a settle key.
  (c) Weight transfer: the hips shift laterally over the stance foot
      during Walk/Run steps and toward the striking side during strikes
      (hips location axes are probed empirically, not assumed).
  (d) Secondary motion (overlap): spine lean/twist and hips twist keys
      are delayed 1-2 frames behind the limb keys, so the torso trails.
  (e) Jerk measurement: smoothness is scored 0-100 per clip from both the
      max per-frame joint change and the max jerk (change in angular
      velocity). Target max per-frame joint change < 15 deg (tighter than
      Round 4's 25 deg).

Clips rebuilt (same frame ranges as Round 4, so the verifier's ranges
still match): Walk, Run (planting + weight transfer + lag),
Attack, Slash, Thrust, Jab, Cross, Hook, Uppercut, Combo, Kick
(anticipation + overshoot + lag). Reused unchanged from Round 4:
Idle, Jump, Wave, Bow, Dance, Sit, Walk4, Trot, Gallop.

Usage (Blender 4.2 headless):
    blender -b --python animate_unirig_round6.py -- <input_rigged.glb> <output_anims.fbx>
"""
import bpy, math, sys, os, json
from mathutils import Vector

R4_PATH = '/home/hatch/workspace/UniRig/animate_unirig_round4.py'

# ---- load the Round 4 foundation (everything except its main() call) ----
_src = open(R4_PATH).read()
_cut = _src.index("if __name__ == '__main__' or True:")
exec(compile(_src[:_cut], R4_PATH, 'exec'), globals())


def r6log(msg):
    print("[R6] " + str(msg), flush=True)


# ---------- hips location axes (probed, not assumed) ----------
def probe_hips_axes(arm, mapping, front, right, up):
    """Classify the hips bone's location axes (parent/root local space).
    Sets each location component to +0.1 in turn and measures the world
    displacement of the hips head; the axis whose displacement aligns
    best with `right` is lateral, with `front` is forward, with `up` is
    vertical. Returns {'lat': (idx, sign), 'fwd': (idx, sign),
    'vert': (idx, sign)} where a positive location value moves the hips
    along the positive world direction."""
    pb = arm.pose.bones[mapping['hips']]
    base = pb.location.copy()
    pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    p0 = pb_head_world(arm, pb)
    disp = {}
    for idx in range(3):
        loc = [0.0, 0.0, 0.0]
        loc[idx] = 0.1
        pb.location = loc
        bpy.context.view_layer.update()
        disp[idx] = pb_head_world(arm, pb) - p0
    pb.location = base
    bpy.context.view_layer.update()
    out = {}
    used = set()
    for name, vec in (('lat', right), ('fwd', front), ('vert', up)):
        best = max(range(3), key=lambda i: abs(disp[i].dot(vec)))
        sign = 1 if disp[best].dot(vec) >= 0 else -1
        out[name] = (best, sign)
        used.add(best)
        r6log("hips axis %s -> loc[%d] sign %+d (|dot|=%.4f)" % (
            name, best, sign, abs(disp[best].dot(vec))))
    if len(used) != 3:
        r6log("WARNING: hips axes are not a permutation of 0,1,2: %s" % out)
    return out


def set_hips_loc(arm, mapping, axes, lat, vert, fwd, frame):
    """Keyframe the hips location from WORLD-direction amounts (metres):
    lat along `right`, vert along `up`, fwd along `front`. Keys all three
    location components at once (key_pose's 'hy' must NOT be used in the
    same clip, it would overwrite the lateral component)."""
    pb = arm.pose.bones.get(mapping['hips'])
    if pb is None:
        return
    loc = [0.0, 0.0, 0.0]
    for val, (idx, sign) in ((lat, axes['lat']), (vert, axes['vert']),
                             (fwd, axes['fwd'])):
        loc[idx] += sign * val
    pb.location = loc
    pb.keyframe_insert(data_path='location', frame=frame)


# ---------- empirical shin-compensation ratio (foot planting) ----------
def measure_disp(arm, pb_name, probe, angle, ref_name):
    """World displacement of ref bone's head when pb rotates by `angle`
    (radians, probe sign) from rest. Restores the rotation after."""
    pb = arm.pose.bones[pb_name]
    ref = arm.pose.bones[ref_name]
    base = pb.rotation_euler.copy()
    pb.rotation_mode = 'XYZ'
    p0 = pb_head_world(arm, ref)
    axis, sign = probe
    rot = base.copy()
    rot[AXIS_IDX[axis]] = base[AXIS_IDX[axis]] + sign * angle
    pb.rotation_euler = rot
    bpy.context.view_layer.update()
    p1 = pb_head_world(arm, ref)
    pb.rotation_euler = base
    bpy.context.view_layer.update()
    return p1 - p0


def comp_ratios(arm, mapping, probes, front, right):
    """Per leg: r = k_thigh/k_shin, where k_thigh is the toe's forward
    displacement per radian of thigh rotation and k_shin is the toe's
    BACKWARD displacement per radian of shin rotation. Setting
    shin = sh0 + thigh*r keeps the foot's forward position fixed while
    the thigh swings (keyed IK foot planting). Also probes the thigh's
    LATERAL axis (moves the toe sideways) and measures k_lat, so the
    weight-transfer hips shift can be cancelled laterally too.
    Also returns the thigh/shin bone lengths (for the hips-dip amount)."""
    out = {}
    legs = mapping['legs']
    for side in ('R', 'L'):
        if side not in legs or len(legs[side]) < 2:
            continue
        toe = legs[side][-1]
        d_th = measure_disp(arm, legs[side][0], probes['thigh_fwd_' + side], 0.3, toe)
        k1 = d_th.dot(front) / 0.3
        d_sh = measure_disp(arm, legs[side][1], probes['shin_flex_' + side], 0.3, toe)
        k2 = -d_sh.dot(front) / 0.3
        r = k1 / k2 if k2 > 1e-6 else 1.0
        # Clamp to 2.5: the measured ratio varies by rig (nv2 ~1.75,
        # nv3 ~2.08, wolf ~2.39) because it tracks the thigh/shin
        # length ratio; clamping below the measured value under-
        # compensates and the foot floats/slides. 2.5 is above any
        # plausible leg ratio. (Tried 2.2 for the wolf: its Walk L
        # slide got worse, 0.0276, so the measured 2.39 stands.)
        r = max(0.5, min(2.5, r))
        lat_probe = probe_best_axis(arm, legs[side][0], toe, right)[:2]
        probes['thigh_lat_' + side] = lat_probe
        d_lat = measure_disp(arm, legs[side][0], lat_probe, 0.3, toe)
        k_lat = d_lat.dot(right) / 0.3
        b = arm.data.bones[legs[side][0]]
        L = (Vector(b.tail_local) - Vector(b.head_local)).length
        b2 = arm.data.bones[legs[side][1]]
        L2 = (Vector(b2.tail_local) - Vector(b2.head_local)).length
        out[side] = {'r': r, 'thigh_len': L, 'shin_len': L2, 'k1': k1, 'k2': k2,
                     'k_lat': k_lat}
        r6log("comp %s: k1=%.4f k2=%.4f r=%.3f thigh_len=%.3f shin_len=%.3f k_lat=%.4f" % (side, k1, k2, r, L, L2, k_lat))
    return out


# ---------- secondary motion: lag the spine controls ----------
SPINE_CTRLS = {'sl', 'st', 'ht'}


def _norm_entry(e):
    """Entries are (frame, pose, hips) or (frame, pose, hips, latrot);
    normalise to the 4-tuple form. latrot is {'R': rad, 'L': rad} of
    lateral thigh rotation (probe magnitudes) or None."""
    if len(e) == 3:
        return (e[0], e[1], e[2], None)
    return e


def apply_lag(entries, lag, frame_end):
    """entries: list of (frame, pose, hips[, latrot]). Returns a new list
    where the spine controls (sl/st/ht) are delayed by `lag` frames
    behind the limb controls, so the torso trails the limbs (secondary
    motion / overlap). Entries landing on the same frame are merged.
    The hips location and the lateral thigh rotation stay with the limb
    keyframe (they move with the step, the spine lags)."""
    out = {}
    for e in entries:
        f, pose, hips, latrot = _norm_entry(e)
        arm_pose = {k: v for k, v in pose.items() if k not in SPINE_CTRLS}
        spine_pose = {k: v for k, v in pose.items() if k in SPINE_CTRLS}
        if arm_pose or hips is not None or latrot is not None:
            ent = out.setdefault(f, [{}, None, None])
            ent[0].update(arm_pose)
            if hips is not None:
                ent[1] = hips
            if latrot is not None:
                ent[2] = latrot
        if spine_pose:
            f2 = min(f + lag, frame_end)
            ent = out.setdefault(f2, [{}, None, None])
            ent[0].update(spine_pose)
    return sorted(((f, v[0], v[1], v[2]) for f, v in out.items()), key=lambda t: t[0])


# ---------- clip builder with hips location ----------
def _latrot(comp, lat, stance_sides):
    """Lateral thigh compensation for one frame: the hips shift by `lat`
    (world metres along `right`); each STANCE leg's thigh rotates
    laterally by -lat/k_lat so its foot stays fixed in world while the
    hips move over it. Swing legs get 0 (they hang from the hips and
    move with them). stance_sides: subset of {'R', 'L'}."""
    out = {}
    for side in ('R', 'L'):
        k = comp[side].get('k_lat') or 0.0
        if side in stance_sides and abs(k) > 1e-6:
            out[side] = -lat / k
        else:
            out[side] = 0.0
    return out


def build_clip6(arm, mapping, probes, axes, name, frame_end, entries, sword_scale):
    """entries: list of (frame, pose, hips[, latrot]) where hips is
    (lat, vert, fwd) in world metres or None and latrot is {'R': rad,
    'L': rad} of lateral thigh rotation (probe magnitudes) or None.
    Callers pass already-lag-shifted entries."""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, frame_end
    new_action(arm, name)
    for e in entries:
        f, pose, hips, latrot = _norm_entry(e)
        key_pose(arm, mapping, probes, f, pose)
        if hips is not None:
            set_hips_loc(arm, mapping, axes, hips[0], hips[1], hips[2], f)
        if latrot:
            for side, m in latrot.items():
                probe = probes.get('thigh_lat_' + side)
                bone = (mapping['legs'].get(side) or [None])[0]
                if probe is not None and bone is not None:
                    set_rot(arm, bone, probe, m, f)
        set_sword_scale(arm, sword_scale, f)


# ---------- builder-side locomotion diagnostics ----------
def foot_world(arm, bone_name):
    return arm.matrix_world @ arm.pose.bones[bone_name].matrix.translation


def diag_loco(arm, mapping, front, right):
    """Sample Walk/Run foot positions on the built actions; report stance
    slide (horizontal, split into sagittal/front and lateral/right
    components), min foot z, rest foot height, and Run limb travel.
    Same stance intervals as the verifier (Blender frames)."""
    res = {}
    legs = mapping['legs']
    arms = mapping['arms']
    footR = legs['R'][-1]
    footL = legs['L'][-1]
    handR = arms['R'][-1]
    # Rest foot height (no action): the grounding reference. Some rigs
    # place the foot-bone head above the sole, so min_z is judged
    # against this, not against z=0.
    cur = arm.animation_data.action if arm.animation_data else None
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.scene.frame_set(0)
    rest_z = {}
    for side, bn in (('R', footR), ('L', footL)):
        rest_z[side] = round(foot_world(arm, bn).z, 4)
    if arm.animation_data:
        arm.animation_data.action = cur
    for clip, intervals in (('Walk', {'L': [(10, 22)], 'R': [(26, 31), (0, 6)]}),
                            ('Run', {'L': [(6, 14)], 'R': [(16, 19), (0, 4)]})):
        act = bpy.data.actions.get(clip)
        if act is None:
            continue
        arm.animation_data.action = act
        f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
        pts = {'R': {}, 'L': {}}
        minz = 1e9
        for f in range(f0, f1 + 1):
            bpy.context.scene.frame_set(f)
            for side, bn in (('R', footR), ('L', footL)):
                p = foot_world(arm, bn)
                pts[side][f] = p
                if p.z < minz:
                    minz = p.z
        slide = {}
        slide_axis = {}
        for side, ivs in intervals.items():
            allp = []
            for (a, b) in ivs:
                for f in range(a, b + 1):
                    if f in pts[side]:
                        allp.append(pts[side][f])
            mx = 0.0
            mx_f = 0.0
            mx_r = 0.0
            for i in range(len(allp)):
                for j in range(i + 1, len(allp)):
                    d = math.hypot(allp[i].x - allp[j].x, allp[i].y - allp[j].y)
                    if d > mx:
                        mx = d
                    dv = allp[i] - allp[j]
                    df = abs(dv.dot(front))
                    dr = abs(dv.dot(right))
                    if df > mx_f:
                        mx_f = df
                    if dr > mx_r:
                        mx_r = dr
            slide[side] = round(mx, 4)
            slide_axis[side] = {'front': round(mx_f, 4), 'right': round(mx_r, 4)}
        travel = {}
        if clip == 'Run':
            for label, bn in (('foot', footR), ('hand', handR)):
                pp = []
                for f in range(f0, f1 + 1):
                    bpy.context.scene.frame_set(f)
                    pp.append(foot_world(arm, bn))
                mx = 0.0
                for i in range(len(pp)):
                    for j in range(i + 1, len(pp)):
                        d = (pp[i] - pp[j]).length
                        if d > mx:
                            mx = d
                travel[label] = round(mx, 4)
        res[clip] = {'slide_m': slide, 'slide_axis_m': slide_axis,
                     'min_foot_z_m': round(minz, 4), 'rest_foot_z_m': rest_z,
                     'travel_m': travel}
        r6log("diag %s: slide=%s axis=%s min_foot_z=%.4f rest_z=%s travel=%s" % (clip, slide, slide_axis, minz, rest_z, travel))
    return res

# ---------- upgraded locomotion: IK foot planting + weight transfer ----------
def build_walk6(arm, mapping, probes, axes, comp):
    """Walk 0-31. Stance foot planted: shin compensates the thigh swing
    (sh = 0.35 + th*r), ankle keeps the foot flat (an = sh - th), hips
    dip by the leg-fold amount and shift laterally over the stance foot.
    Spine twist lags the legs by 2 frames.
    Phase rule (the fix): a leg is COMPENSATED at every keyframe where
    its foot is in contact (heel strike through toe-off) and uses the
    swing value only mid-swing (foot in the air). Thigh sweep is +-0.12:
    any larger and the shin would have to bend backwards at the back of
    the step to keep the foot planted (knee hyperextension), and the
    compensation residual grows past the 0.02 m slide target (the
    quadruped's measured r=2.39 makes it the most sensitive)."""
    frames = [0, 8, 12, 14, 16, 18, 20, 24, 31]
    thL = [0.0, 0.12, 0.06, 0.03, 0.0, -0.03, -0.06, -0.12, 0.0]
    thR = [0.0, -0.12, -0.06, -0.03, 0.0, 0.03, 0.06, 0.12, 0.0]
    # R4 swing shin values (used only when the leg is mid-swing)
    shL_sw = [0.30, 0.15, 0.225, 0.26, 0.30, 0.35, 0.40, 0.50, 0.30]
    shR_sw = [0.30, 0.50, 0.40, 0.35, 0.30, 0.26, 0.225, 0.15, 0.30]
    # L contact f8 -> f24 (heel strike, mid-stance, toe-off);
    # R contact f24 -> f8 (next cycle). Mid-swing: L at f0/f31, R at f12/f14/f16/f18/f20.
    # Mid-stance keys at f12/f14/f16/f18/f20 keep the Bezier from bowing
    # the planted foot off its spot between the main keyframes.
    stanceL = {1, 2, 3, 4, 5, 6, 7}
    stanceR = {0, 1, 7, 8}
    rL = comp['L']['r']
    rR = comp['R']['r']
    LL = comp['L']['thigh_len']
    LR = comp['R']['thigh_len']
    SL = comp['L']['shin_len']
    SR = comp['R']['shin_len']
    afR = [0.0, 0.12, 0.06, 0.03, 0.0, -0.03, -0.06, -0.12, 0.0]
    afL = [0.0, -0.12, -0.06, -0.03, 0.0, 0.03, 0.06, 0.12, 0.0]
    tw = [0.0, 0.036, 0.018, 0.009, 0.0, -0.009, -0.018, -0.036, 0.0]
    entries = []
    for i, f in enumerate(frames):
        shL = 0.35 + thL[i] * rL if i in stanceL else shL_sw[i]
        shR = 0.35 + thR[i] * rR if i in stanceR else shR_sw[i]
        shL = max(0.05, shL)
        shR = max(0.05, shR)
        anL = max(-0.5, min(0.5, shL - thL[i]))
        anR = max(-0.5, min(0.5, shR - thR[i]))
        # weight transfer: hips over the stance foot. The shift completes
        # during the transfer (f24/f0), not mid-stance, so the planted
        # foot barely moves laterally. (L is -right, R +right.)
        lat = {0: 0.005, 8: -0.004, 12: -0.005, 14: -0.005, 16: -0.005, 18: -0.004, 20: -0.003, 24: 0.0, 31: 0.005}[f]
        # hips dip: the planted leg folds, the foot would rise by
        # thigh_len*(1-cos|th|) + shin_len*(1-cos|th-sh|); dip the hips
        # by the larger of the two legs' rise so the foot stays grounded.
        dipL = LL * (1 - math.cos(abs(thL[i]))) + SL * (1 - math.cos(abs(thL[i] - shL)))
        dipR = LR * (1 - math.cos(abs(thR[i]))) + SR * (1 - math.cos(abs(thR[i] - shR)))
        dip = max(dipL, dipR)
        pose = {'thL': thL[i], 'thR': thR[i], 'shL': shL, 'shR': shR,
                'anL': anL, 'anR': anR,
                'afR': afR[i], 'afL': afL[i], 'upR': 0.25, 'upL': 0.25,
                'elR': 0.25, 'elL': 0.25,
                'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.03}
        if mapping.get('tail'):
            pose['tw'] = 0.12 if f in (8, 24) else -0.12
        sides = set()
        if i in stanceL:
            sides.add('L')
        if i in stanceR:
            sides.add('R')
        entries.append((f, pose, (lat, -dip, 0.0), _latrot(comp, lat, sides)))
    entries = apply_lag(entries, 2, 31)
    build_clip6(arm, mapping, probes, axes, 'Walk', 31, entries, 1.0)


def build_run6(arm, mapping, probes, axes, comp):
    """Run 0-19. Same planting model as Walk, with a flight phase: hips
    dip at heel strike (f5/f15), crouch at mid-stance (f10), rise in
    flight (f0/f19). The swinging leg REACHES forward mid-swing
    (th +0.55 at f0/f10) so the foot still travels > 0.15 m even though
    the planted foot stays fixed under the hips. The toe-off thigh is
    only -0.05 and the heel-strike thigh only +0.20: the stance thigh
    range is 0.25 rad, so with a large measured r (nv3 r=2.08, wolf
    r=2.39) the shin range stays small enough to keep the max
    per-frame joint change < 15 deg. (Mid keys at f7/f17 were tried and
    made both slide and smoothness worse: the 2-frame segments spike
    the ankle and the Bezier.)"""
    frames = [0, 5, 10, 15, 19]
    # L: mid-swing reach (f0), heel strike (f5), mid-stance (f10),
    # toe-off (f15), mid-swing reach (f19).
    # R: mid-stance (f0), toe-off (f5), mid-swing reach (f10),
    # heel strike (f15), mid-stance (f19).
    thL = [0.55, 0.20, 0.0, -0.05, 0.55]
    thR = [0.0, -0.05, 0.55, 0.20, 0.0]
    # L contact f5 -> f15; R contact f15 -> f5 (next cycle).
    # Mid-swing (foot in the air, reaching forward, shin extended):
    # L at f0/f19, R at f10.
    shL_sw = [0.15, 0.35, 0.0, 0.35, 0.15]
    shR_sw = [0.0, 0.35, 0.15, 0.35, 0.0]
    stanceL = {1, 2, 3}
    stanceR = {0, 1, 3, 4}
    rL = comp['L']['r']
    rR = comp['R']['r']
    LL = comp['L']['thigh_len']
    LR = comp['R']['thigh_len']
    SL = comp['L']['shin_len']
    SR = comp['R']['shin_len']
    afR = [0.0, 0.35, 0.0, -0.35, 0.0]
    afL = [0.0, -0.35, 0.0, 0.35, 0.0]
    tw = [0.0, 0.10, 0.0, -0.10, 0.0]
    entries = []
    for i, f in enumerate(frames):
        shL = 0.5 + thL[i] * rL if i in stanceL else shL_sw[i]
        shR = 0.5 + thR[i] * rR if i in stanceR else shR_sw[i]
        shL = max(0.05, shL)
        shR = max(0.05, shR)
        # Ankle: stance leg keeps the foot flat (an = sh - th); swing leg
        # holds a fixed -0.2 (toe slightly down) so the ankle does not
        # swing the full 0.9 rad between reach and heel strike.
        anL = max(-0.5, min(0.5, shL - thL[i])) if i in stanceL else -0.2
        anR = max(-0.5, min(0.5, shR - thR[i])) if i in stanceR else -0.2
        # weight transfer: hips over the stance foot -- L at f5/f10,
        # R at f15/f0/f19; the shift completes during the transfer.
        lat = {0: 0.01, 5: -0.01, 10: -0.008, 15: 0.0, 19: 0.01}[f]
        # vertical: dip at heel strike (fold rise, both terms, scaled
        # 0.7 -- the full formula over-dips and pushes the foot below
        # the ground), crouch mid-stance, rise in flight.
        if f in (5, 15):
            dipL = LL * (1 - math.cos(abs(thL[i]))) + SL * (1 - math.cos(abs(thL[i] - shL)))
            dipR = LR * (1 - math.cos(abs(thR[i]))) + SR * (1 - math.cos(abs(thR[i] - shR)))
            vert = -0.7 * max(dipL, dipR)
        elif f == 10:
            vert = -0.015
        else:
            vert = 0.01
        pose = {'thL': thL[i], 'thR': thR[i], 'shL': shL, 'shR': shR,
                'anL': anL, 'anR': anR,
                'afR': afR[i], 'afL': afL[i], 'upR': 0.5, 'upL': 0.5,
                'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.06}
        if mapping.get('tail'):
            pose['tw'] = 0.2 if f in (5, 15) else 0.0
        sides = set()
        if i in stanceL:
            sides.add('L')
        if i in stanceR:
            sides.add('R')
        entries.append((f, pose, (lat, vert, 0.0), _latrot(comp, lat, sides)))
    entries = apply_lag(entries, 2, 19)
    build_clip6(arm, mapping, probes, axes, 'Run', 19, entries, 1.0)


# ---------- upgraded strikes: anticipation + overshoot + settle ----------
def _strike_hips(lat_side, frame_kind):
    """Hips location for a strike keyframe: (lat, vert, fwd).
    lat_side: +1 = strike toward +right (right arm), -1 = toward -right.
    frame_kind: 'rest' | 'windup' | 'peak' | 'over' | 'settle'."""
    if frame_kind == 'rest':
        return (0.0, 0.0, 0.0)
    if frame_kind == 'windup':
        return (-0.015 * lat_side, -0.005, -0.005)
    if frame_kind == 'peak':
        return (0.02 * lat_side, 0.005, 0.01)
    if frame_kind == 'over':
        return (0.02 * lat_side, 0.005, 0.01)
    return (0.01 * lat_side, 0.0, 0.005)  # settle


def build_jab6(arm, mapping, probes, axes):
    """Jab 0-19, left arm, strike frame 10. Wind-up f4, mid key f7
    (spreads the strike so the max per-frame joint change stays < 15 deg),
    peak f10, overshoot f13 (+8%), settle f16, rest f19."""
    R = {'afR': 0.3, 'upR': 0.6, 'elR': 0.9}
    entries = [
        (0,  dict(R, afL=0.3, upL=0.6, elL=0.9, sl=0.0, st=0.0),
         _strike_hips(-1, 'rest')),
        (4,  dict(R, afL=0.05, upL=0.75, elL=1.05, sl=0.0, st=-0.08, ht=-0.04),
         _strike_hips(-1, 'windup')),
        (7,  dict(R, afL=0.5, upL=0.45, elL=0.55, sl=0.01, st=0.0, ht=0.0),
         (0.0, 0.0, 0.0)),
        (10, dict(R, afL=1.0, upL=0.2, elL=0.1, afR=0.2, sl=0.03, st=0.10, ht=0.05),
         _strike_hips(-1, 'peak')),
        (13, dict(R, afL=1.08, upL=0.18, elL=0.08, afR=0.2, sl=0.03, st=0.12, ht=0.06),
         _strike_hips(-1, 'over')),
        (16, dict(R, afL=0.55, upL=0.5, elL=0.6, afR=0.3, sl=0.0, st=0.03, ht=0.02),
         _strike_hips(-1, 'settle')),
        (19, dict(R, afL=0.3, upL=0.6, elL=0.9, sl=0.0, st=0.0),
         _strike_hips(-1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Jab', 19,
                apply_lag(entries, 2, 19), 0.0)


def build_cross6(arm, mapping, probes, axes):
    """Cross 0-19, right arm, strike frame 10. Wind-up f4, mid key f7,
    peak f10, overshoot f13, settle f16, rest f19."""
    L = {'afL': 0.3, 'upL': 0.6, 'elL': 0.9}
    entries = [
        (0,  dict(L, afR=0.3, upR=0.6, elR=0.9, sl=0.0, st=0.0),
         _strike_hips(1, 'rest')),
        (4,  dict(L, afR=0.0, upR=0.8, elR=1.1, sl=-0.05, st=-0.15, ht=-0.08),
         _strike_hips(1, 'windup')),
        (7,  dict(L, afR=0.55, upR=0.5, elR=0.55, afL=0.35, sl=0.02, st=0.05, ht=0.02),
         (0.0, 0.0, 0.0)),
        (10, dict(L, afR=1.1, upR=0.2, elR=0.05, afL=0.4, sl=0.10, st=0.30, ht=0.15),
         _strike_hips(1, 'peak')),
        (13, dict(L, afR=1.18, upR=0.18, elR=0.04, afL=0.4, sl=0.10, st=0.33, ht=0.16),
         _strike_hips(1, 'over')),
        (16, dict(L, afR=0.6, upR=0.5, elR=0.55, afL=0.3, sl=0.03, st=0.08, ht=0.04),
         _strike_hips(1, 'settle')),
        (19, dict(L, afR=0.3, upR=0.6, elR=0.9, sl=0.0, st=0.0),
         _strike_hips(1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Cross', 19,
                apply_lag(entries, 2, 19), 0.0)


def build_hook6(arm, mapping, probes, axes):
    """Hook 0-29, left arm across the body, strike frame 14."""
    R = {'afR': 0.3, 'upR': 0.6, 'elR': 0.9}
    entries = [
        (0,  dict(R, afL=0.3, upL=0.6, elL=0.9, acL=0.0, sl=0.0, st=0.0),
         _strike_hips(-1, 'rest')),
        (7,  dict(R, afL=0.2, upL=0.7, elL=1.1, acL=-0.2, sl=-0.03, st=-0.20, ht=-0.10),
         _strike_hips(-1, 'windup')),
        (14, dict(R, afL=0.6, upL=0.4, elL=0.5, acL=0.6, sl=0.08, st=0.25, ht=0.13),
         _strike_hips(-1, 'peak')),
        (17, dict(R, afL=0.65, upL=0.38, elL=0.48, acL=0.66, sl=0.08, st=0.28, ht=0.14),
         _strike_hips(-1, 'over')),
        (21, dict(R, afL=0.4, upL=0.6, elL=0.7, acL=0.3, sl=0.03, st=0.10, ht=0.05),
         _strike_hips(-1, 'settle')),
        (29, dict(R, afL=0.3, upL=0.6, elL=0.9, acL=0.0, sl=0.0, st=0.0),
         _strike_hips(-1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Hook', 29,
                apply_lag(entries, 2, 29), 0.0)


def build_uppercut6(arm, mapping, probes, axes):
    """Uppercut 0-29, right arm, strike frame 14. Crouch wind-up,
    rising peak, overshoot, settle."""
    L = {'afL': 0.3, 'upL': 0.6, 'elL': 0.9}
    entries = [
        (0,  dict(L, afR=0.3, upR=0.6, elR=0.9, sl=0.0, st=0.0,
                  thR=0.0, thL=0.0, shR=0.1, shL=0.1),
         (0.0, 0.0, 0.0)),
        (7,  dict(L, afR=-0.2, upR=0.8, elR=1.2, sl=-0.05, st=-0.20, ht=-0.10,
                  thR=0.25, thL=0.25, shR=0.35, shL=0.35),
         ( -0.015, -0.02, -0.005)),
        (14, dict(L, afR=0.7, upR=0.3, elR=0.4, sl=0.10, st=0.25, ht=0.13,
                  thR=0.0, thL=0.0, shR=0.1, shL=0.1),
         (0.02, 0.03, 0.01)),
        (17, dict(L, afR=0.76, upR=0.28, elR=0.38, sl=0.10, st=0.28, ht=0.14,
                  thR=0.0, thL=0.0, shR=0.1, shL=0.1),
         (0.02, 0.035, 0.01)),
        (21, dict(L, afR=0.5, upR=0.5, elR=0.6, sl=0.03, st=0.10, ht=0.05,
                  thR=0.1, thL=0.1, shR=0.2, shL=0.2),
         (0.01, 0.0, 0.005)),
        (29, dict(L, afR=0.3, upR=0.6, elR=0.9, sl=0.0, st=0.0,
                  thR=0.0, thL=0.0, shR=0.1, shL=0.1),
         (0.0, 0.0, 0.0)),
    ]
    build_clip6(arm, mapping, probes, axes, 'Uppercut', 29,
                apply_lag(entries, 2, 29), 0.0)


def build_slash6(arm, mapping, probes, axes):
    """Slash 0-47, sword right hand, strike frame 24. Wind-up is the
    f8 key (arm pulled across); overshoot added at f27."""
    entries = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0},
         _strike_hips(1, 'rest')),
        (8,  {'afR': 0.5, 'upR': 0.7, 'elR': 1.1, 'acR': -0.3, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.20, 'ht': -0.10},
         _strike_hips(1, 'windup')),
        (16, {'afR': 0.8, 'upR': 0.5, 'elR': 0.6, 'acR': 0.2, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.05, 'ht': 0.03},
         (0.01, 0.0, 0.005)),
        (24, {'afR': 1.0, 'upR': 0.3, 'elR': 0.15, 'acR': 0.5, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.10, 'st': 0.25, 'ht': 0.13},
         _strike_hips(1, 'peak')),
        (27, {'afR': 1.08, 'upR': 0.28, 'elR': 0.13, 'acR': 0.55, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.10, 'st': 0.28, 'ht': 0.14},
         _strike_hips(1, 'over')),
        (32, {'afR': 0.6, 'upR': 0.4, 'elR': 0.3, 'acR': 0.4, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.15, 'ht': 0.08},
         _strike_hips(1, 'settle')),
        (40, {'afR': 0.4, 'upR': 0.6, 'elR': 0.8, 'acR': -0.1, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': -0.05, 'ht': -0.03},
         (0.0, 0.0, 0.0)),
        (47, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0},
         _strike_hips(1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Slash', 47,
                apply_lag(entries, 2, 47), 1.0)


def build_thrust6(arm, mapping, probes, axes):
    """Thrust 0-47, sword right hand, strike frame 24."""
    entries = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0},
         _strike_hips(1, 'rest')),
        (8,  {'afR': 0.0, 'upR': 0.8, 'elR': 1.2, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.15, 'ht': -0.08},
         _strike_hips(1, 'windup')),
        (16, {'afR': 0.7, 'upR': 0.4, 'elR': 0.5, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.10, 'ht': 0.05},
         (0.01, 0.0, 0.005)),
        (24, {'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.12, 'st': 0.25, 'ht': 0.13},
         _strike_hips(1, 'peak')),
        (27, {'afR': 1.18, 'upR': 0.18, 'elR': 0.04, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.12, 'st': 0.28, 'ht': 0.14},
         _strike_hips(1, 'over')),
        (32, {'afR': 0.9, 'upR': 0.3, 'elR': 0.15, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.08, 'st': 0.18, 'ht': 0.09},
         _strike_hips(1, 'settle')),
        (40, {'afR': 0.5, 'upR': 0.6, 'elR': 0.7, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0},
         (0.0, 0.0, 0.0)),
        (47, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0},
         _strike_hips(1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Thrust', 47,
                apply_lag(entries, 2, 47), 1.0)


def build_attack6(arm, mapping, probes, axes):
    """Attack 0-57, right punch, strike frame 24. Wind-up f12 (already in
    Round 4), overshoot added at f27, settle f36/f44."""
    entries = [
        (0,  {'afR': 0.2, 'upR': 1.0, 'afL': 0.3, 'upL': 0.9, 'st': 0.0, 'ht': 0.0, 'sl': 0.0},
         _strike_hips(1, 'rest')),
        (12, {'afR': -0.3, 'upR': 1.3, 'afL': 0.5, 'upL': 0.9, 'st': -0.15, 'ht': -0.08, 'sl': -0.05},
         _strike_hips(1, 'windup')),
        (24, {'afR': 1.0, 'upR': 0.15, 'afL': 0.2, 'upL': 0.9, 'st': 0.30, 'ht': 0.15, 'sl': 0.12},
         _strike_hips(1, 'peak')),
        (27, {'afR': 1.08, 'upR': 0.13, 'afL': 0.2, 'upL': 0.9, 'st': 0.33, 'ht': 0.16, 'sl': 0.12},
         _strike_hips(1, 'over')),
        (36, {'afR': 0.8, 'upR': 0.3, 'afL': 0.25, 'upL': 0.9, 'st': 0.20, 'ht': 0.10, 'sl': 0.08},
         _strike_hips(1, 'settle')),
        (44, {'afR': 0.4, 'upR': 0.7, 'afL': 0.3, 'upL': 0.9, 'st': 0.05, 'ht': 0.03, 'sl': 0.02},
         (0.005, 0.0, 0.0)),
        (57, {'afR': 0.2, 'upR': 1.0, 'afL': 0.3, 'upL': 0.9, 'st': 0.0, 'ht': 0.0, 'sl': 0.0},
         _strike_hips(1, 'rest')),
    ]
    build_clip6(arm, mapping, probes, axes, 'Attack', 57,
                apply_lag(entries, 2, 57), 0.0)


def build_combo6(arm, mapping, probes, axes):
    """Combo 0-57: jab (f16), cross (f32), hook (f48). Wind-ups are the
    f8/f24/f40 keys; an overshoot key is added after each strike."""
    entries = [
        (0,  {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0},
         (0.0, 0.0, 0.0)),
        (8,  {'afL': 0.1, 'upL': 0.7, 'elL': 1.0, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': -0.05, 'ht': -0.03},
         _strike_hips(-1, 'windup')),
        (12, {'afL': 0.5, 'upL': 0.45, 'elL': 0.55, 'afR': 0.25, 'upR': 0.6, 'elR': 0.9, 'sl': 0.01, 'st': 0.0, 'ht': 0.0},
         (0.0, 0.0, 0.0)),
        (16, {'afL': 1.0, 'upL': 0.2, 'elL': 0.1, 'afR': 0.2, 'upR': 0.6, 'elR': 0.9, 'sl': 0.03, 'st': 0.10, 'ht': 0.05},
         _strike_hips(-1, 'peak')),
        (19, {'afL': 1.08, 'upL': 0.18, 'elL': 0.08, 'afR': 0.2, 'upR': 0.6, 'elR': 0.9, 'sl': 0.03, 'st': 0.12, 'ht': 0.06},
         _strike_hips(-1, 'over')),
        (24, {'afL': 0.4, 'upL': 0.6, 'elL': 0.7, 'afR': 0.0, 'upR': 0.8, 'elR': 1.1, 'sl': -0.05, 'st': -0.15, 'ht': -0.08},
         _strike_hips(1, 'windup')),
        (28, {'afL': 0.4, 'upL': 0.6, 'elL': 0.8, 'afR': 0.55, 'upR': 0.5, 'elR': 0.55, 'sl': 0.02, 'st': 0.05, 'ht': 0.02},
         (0.0, 0.0, 0.0)),
        (32, {'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'sl': 0.10, 'st': 0.30, 'ht': 0.15},
         _strike_hips(1, 'peak')),
        (35, {'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'afR': 1.18, 'upR': 0.18, 'elR': 0.04, 'sl': 0.10, 'st': 0.33, 'ht': 0.16},
         _strike_hips(1, 'over')),
        (40, {'afL': 0.2, 'upL': 0.7, 'elL': 1.1, 'acL': -0.2, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': -0.03, 'st': -0.20, 'ht': -0.10},
         _strike_hips(-1, 'windup')),
        (44, {'afL': 0.4, 'upL': 0.55, 'elL': 0.8, 'acL': 0.2, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.02, 'st': 0.0, 'ht': 0.0},
         (0.0, 0.0, 0.0)),
        (48, {'afL': 0.6, 'upL': 0.4, 'elL': 0.5, 'acL': 0.6, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.08, 'st': 0.25, 'ht': 0.13},
         _strike_hips(-1, 'peak')),
        (51, {'afL': 0.65, 'upL': 0.38, 'elL': 0.48, 'acL': 0.66, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.08, 'st': 0.28, 'ht': 0.14},
         _strike_hips(-1, 'over')),
        (57, {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0},
         (0.0, 0.0, 0.0)),
    ]
    build_clip6(arm, mapping, probes, axes, 'Combo', 57,
                apply_lag(entries, 2, 57), 0.0)


def build_kick6(arm, mapping, probes, axes):
    """Kick 0-29, strike frame 14. Biped: right-leg front kick.
    Quadruped: front-right paw strike (hind leg cannot reach past
    the chest). Overshoot added at f17. The wind-up is at f4 (not f7):
    the paw swing is 1.4 rad (afR -0.4 -> 1.0), and over 7 frames
    (f7->f14) its peak per-frame change hit 15.95 deg; over 10 frames
    (f4->f14) it stays under 15 deg."""
    if mapping['is_quadruped']:
        entries = [
            (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'tw': 0.0},
             (0.0, 0.0, 0.0)),
            (4,  {'afR': -0.4, 'upR': 0.8, 'elR': 1.1, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'thR': 0.1, 'thL': 0.0, 'shR': 0.2, 'shL': 0.1, 'sl': -0.06, 'st': -0.10, 'hy': -0.01, 'tw': 0.1},
             _strike_hips(1, 'windup')),
            (14, {'afR': 1.0, 'upR': 0.2, 'elR': 0.1, 'afL': 0.2, 'upL': 0.6, 'elL': 0.9, 'thR': -0.1, 'thL': 0.1, 'shR': 0.1, 'shL': 0.2, 'sl': 0.10, 'st': 0.10, 'hy': 0.01, 'tw': -0.1},
             _strike_hips(1, 'peak')),
            (17, {'afR': 1.08, 'upR': 0.18, 'elR': 0.08, 'afL': 0.2, 'upL': 0.6, 'elL': 0.9, 'thR': -0.1, 'thL': 0.1, 'shR': 0.1, 'shL': 0.2, 'sl': 0.10, 'st': 0.12, 'hy': 0.01, 'tw': -0.1},
             _strike_hips(1, 'over')),
            (21, {'afR': 0.4, 'upR': 0.5, 'elR': 0.6, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.02, 'st': 0.03, 'hy': 0.0, 'tw': 0.0},
             _strike_hips(1, 'settle')),
            (29, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'tw': 0.0},
             (0.0, 0.0, 0.0)),
        ]
    else:
        entries = [
            (0,  {'thR': 0.0, 'shR': 0.1, 'thL': 0.0, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0},
             (0.0, 0.0, 0.0)),
            (7,  {'thR': 0.55, 'shR': 0.9, 'thL': 0.05, 'shL': 0.15, 'afR': -0.2, 'afL': 0.4, 'upR': 0.6, 'upL': 0.6, 'elR': 0.7, 'elL': 0.9, 'sl': -0.06, 'st': -0.10, 'ht': -0.05},
             ( -0.015, -0.01, -0.005)),
            (14, {'thR': 0.85, 'shR': 0.05, 'thL': -0.05, 'shL': 0.2, 'afR': -0.3, 'afL': 0.5, 'upR': 0.6, 'upL': 0.6, 'elR': 0.6, 'elL': 0.9, 'sl': 0.08, 'st': 0.15, 'ht': 0.08},
             (0.02, 0.01, 0.01)),
            (17, {'thR': 0.92, 'shR': 0.05, 'thL': -0.05, 'shL': 0.2, 'afR': -0.3, 'afL': 0.5, 'upR': 0.6, 'upL': 0.6, 'elR': 0.6, 'elL': 0.9, 'sl': 0.09, 'st': 0.16, 'ht': 0.08},
             (0.02, 0.01, 0.01)),
            (21, {'thR': 0.4, 'shR': 0.5, 'thL': 0.0, 'shL': 0.15, 'afR': 0.0, 'afL': 0.4, 'upR': 0.6, 'upL': 0.6, 'elR': 0.8, 'elL': 0.9, 'sl': 0.02, 'st': 0.05, 'ht': 0.03},
             (0.01, 0.0, 0.005)),
            (29, {'thR': 0.0, 'shR': 0.1, 'thL': 0.0, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0},
             (0.0, 0.0, 0.0)),
        ]
    # NOTE: the quad branch uses 'hy'/'tw' inside key_pose (Round 4 style);
    # build_clip6 keys hips location separately, so the 'hy' in the pose
    # would overwrite the lateral component. Strip 'hy' here and fold its
    # value into the hips tuple (vertical component) instead.
    fixed = []
    for f, pose, hips in entries:
        p = dict(pose)
        hy = p.pop('hy', None)
        h = list(hips) if hips is not None else [0.0, 0.0, 0.0]
        if hy is not None:
            h[1] = hy
        fixed.append((f, p, tuple(h)))
    build_clip6(arm, mapping, probes, axes, 'Kick', 29,
                apply_lag(fixed, 2, 29), 0.0)

# ---------- main ----------
def main6():
    inp, out = parse_args()
    if not inp or not out:
        print("Usage: blender -b --python animate_unirig_round6.py -- <in.glb> <out.fbx>")
        return 1
    arm, mesh = import_glb(inp)
    r6log("armature=%s mesh=%s verts=%d" % (arm.name, mesh.name, len(mesh.data.vertices)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right, up, zmin, height)
    probes = probe_all(arm, mapping, front, right, up)
    axes = probe_hips_axes(arm, mapping, front, right, up)
    comp = comp_ratios(arm, mapping, probes, front, right)
    sword, hand_name, handle_H = build_sword(arm, mapping, front, right, up)
    # --- upgraded clips (hardest algorithm) ---
    build_walk6(arm, mapping, probes, axes, comp)
    build_run6(arm, mapping, probes, axes, comp)
    build_attack6(arm, mapping, probes, axes)
    build_slash6(arm, mapping, probes, axes)
    build_thrust6(arm, mapping, probes, axes)
    build_jab6(arm, mapping, probes, axes)
    build_cross6(arm, mapping, probes, axes)
    build_hook6(arm, mapping, probes, axes)
    build_uppercut6(arm, mapping, probes, axes)
    build_combo6(arm, mapping, probes, axes)
    build_kick6(arm, mapping, probes, axes)
    # --- reused Round 4 clips (unchanged) ---
    build_idle(arm, mapping, probes)
    build_jump(arm, mapping, probes)
    build_wave(arm, mapping, probes)
    build_bow(arm, mapping, probes)
    build_dance(arm, mapping, probes)
    build_sit(arm, mapping, probes)
    # --- quadruped gaits (wolf only, unchanged) ---
    if mapping.get('is_quadruped'):
        build_walk4(arm, mapping, probes)
        build_trot(arm, mapping, probes)
        build_gallop(arm, mapping, probes)
    smooth_all_actions()
    diag = diag_loco(arm, mapping, front, right)
    smooth = smoothness_check(arm)
    export_fbx(arm, out)
    summary = {
        'input': inp, 'output': out,
        'bone_count': len(arm.data.bones),
        'is_quadruped': mapping.get('is_quadruped'),
        'mapping': mapping,
        'hips_axes': {k: list(v) for k, v in axes.items()},
        'comp_ratios': comp,
        'actions': sorted([a.name for a in bpy.data.actions]),
        'sword': {'hand_bone': hand_name, 'holder_bone': 'bone_sword',
                  'handle_rest': [round(v, 4) for v in handle_H] if handle_H is not None else None},
        'diag_loco': diag,
        'smoothness': smooth,
    }
    print("[R6_SUMMARY] " + json.dumps(summary))
    sys.stdout.flush()
    os._exit(0)
    return 0


if __name__ == '__main__' or True:
    try:
        rc = main6()
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("[R6] FAILED: %s" % e)
        raise SystemExit(2)
