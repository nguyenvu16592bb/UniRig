"""animate_unirig_round4.py
Round 4 of the max UniRig expansion: the LONGEST, most complete rig +
animation upgrade, built on the REAL UniRig rigs (from Colab) — NOT
Blender-only rigs.
Fresh build. Foundation (import / orientation / probing / key_pose /
sword / smoothing) reuses the tested animate_unirig_general.py and
animate_unirig_round2.py logic (not flagged files).

The core fix is a LAYOUT-AGNOSTIC bone mapper: the old mapper assumed
the nhanvat1 30-bone layout (legs = children of hips, arms = children of
chest). That failed on nhanvat3_1 (legs are children of the ROOT) and on
soidown (a QUADRUPED wolf: horns are higher than the head, so "max head-z"
picked a horn; front legs attach mid-spine, hind legs attach at the root).
The new mapper finds limbs by GROUND-REACHING (a leg chain's tip is near
the ground) and by attachment point, so it works on all three rigs
(29 / 34 / 26 bones) without hardcoding bone numbers.

Usage (Blender 4.2 headless):
    blender -b --python animate_unirig_round4.py -- <input_rigged.glb> <output_anims.fbx>
Builds PROCEDURAL clips (not mocap), all smooth Bezier:
  Bipeds (17 clips): Idle, Run, Attack, Slash, Thrust, Jab, Cross, Hook,
    Uppercut, Combo, Walk, Jump, Wave, Bow, Kick, Dance, Sit.
  Quadruped soidown (20 clips): the same 17, plus Walk4, Trot, Gallop
    (4-legged gaits: all four legs + spine flex + tail wag).
A procedural low-poly sword is built and bone-parented to a new
'bone_sword' bone (child of the RightHand / front-right paw bone,
use_deform=False). Sword visibility is keyframed via bone_sword's scale.
"""
import bpy, math, sys, os, json
from mathutils import Vector

FPS = 24
PROBE_ANGLE = 0.3

def log(msg):
    print("[R4] " + str(msg))

# ---------- args ----------
def parse_args():
    argv = sys.argv
    args = argv[argv.index('--') + 1:] if '--' in argv else []
    inp = args[0] if len(args) > 0 else ''
    out = args[1] if len(args) > 1 else ''
    return inp, out

# ---------- world helpers ----------
def pb_head_world(arm, pb):
    return arm.matrix_world @ pb.matrix.translation

def bone_head_world(arm, bone):
    return arm.matrix_world @ bone.head_local

def bone_tail_world(arm, bone):
    return arm.matrix_world @ bone.tail_local

# ---------- import ----------
def import_glb(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if not arms:
        raise RuntimeError("No armature found in " + path)
    arm = arms[0]
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    main = None
    for m in meshes:
        if any(mod.type == 'ARMATURE' for mod in m.modifiers):
            if main is None or len(m.data.vertices) > len(main.data.vertices):
                main = m
    if main is None and meshes:
        main = max(meshes, key=lambda m: len(m.data.vertices))
    for m in list(meshes):
        if m is not main:
            log("Removing stray mesh: %s (%d verts)" % (m.name, len(m.data.vertices)))
            bpy.data.objects.remove(m, do_unlink=True)
    for pb in arm.pose.bones:
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return arm, main

# ---------- orientation ----------
def determine_orientation(arm, mesh):
    mw = mesh.matrix_world
    verts = mesh.data.vertices
    zs = [(mw @ v.co).z for v in verts]
    zmin, zmax = min(zs), max(zs)
    height = zmax - zmin
    head_z = zmin + 0.8 * height
    ys = [(mw @ v.co).y for v in verts if (mw @ v.co).z >= head_z]
    ymean = sum(ys) / len(ys) if ys else 0.0
    front = Vector((0.0, 1.0, 0.0)) if ymean >= 0 else Vector((0.0, -1.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    right = front.cross(up)
    log("height=%.3f head_y_mean=%.4f front=%s right=%s zmin=%.4f" % (
        height, ymean, tuple(front), tuple(right), zmin))
    return front, right, up, height, zmin

# ---------- robust layout-agnostic bone mapping ----------
def follow_limb_chain(start_bone):
    """Follow a limb from its root, always taking the single child (or the
    longest child when branching). The chain STOPS at the first bone that
    has multiple children (that bone IS the hand/paw/wrist — its children
    are fingers/toes) or at a bone with no children (the tip). Returns the
    list of bones from root to hand/tip (inclusive)."""
    chain = [start_bone]
    cur = start_bone
    while True:
        children = list(cur.children)
        if not children:
            break
        if len(children) > 1:
            # cur has finger/toe children -> cur is the hand/paw; stop here.
            break
        cur = children[0]
        chain.append(cur)
    return chain

def map_bones(arm, front, right, up, zmin, height):
    """Layout-agnostic mapper. Finds limbs by ground-reaching and by
    attachment point, so it works on any UniRig skeleton layout.
    Returns a mapping dict (see below)."""
    bones = arm.data.bones
    root = None
    for b in bones:
        if b.parent is None:
            root = b
            break
    if root is None:
        raise RuntimeError("No root bone found")
    # --- head: highest bone near the body centreline (|x| small).
    # (Horns/ears stick up higher than the skull but are off-centre, so a
    # plain max head-z would pick a horn on the wolf.)
    cx = sorted(bone_head_world(arm, b).x for b in bones)[len(bones) // 2]
    centreline = [b for b in bones
                  if abs(bone_head_world(arm, b).x - cx) < 0.10 * height]
    if not centreline:
        centreline = list(bones)
    head_bone = max(centreline, key=lambda b: bone_head_world(arm, b).z)
    # --- spine chain: ancestors of head, root -> head.
    chain = []
    cur = head_bone
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()  # root ... head
    if len(chain) < 3:
        raise RuntimeError("Spine chain too short (%d bones)" % len(chain))
    spine = chain[1:-1]  # exclude root and head
    hips = spine[0]
    chest = spine[-1]
    spine_set = set(b.name for b in spine) | {head_bone.name, root.name}
    hips_pos = bone_head_world(arm, hips)
    ground_thresh = zmin + 0.15 * height  # a leg tip is below this height

    # --- candidate limb roots: children of spine bones or of the root,
    # excluding bones already in the spine/head set.
    cand_roots = []
    for parent in [root] + list(spine):
        for c in parent.children:
            if c.name not in spine_set:
                cand_roots.append(c)
    # --- build each candidate limb chain; keep chains with >= 2 bones
    # (single bones are skull/horn/ear fragments, not limbs).
    limbs = []
    for r in cand_roots:
        ch = follow_limb_chain(r)
        if len(ch) < 2:
            continue
        tip = ch[-1]
        tip_z = bone_head_world(arm, tip).z
        tip_tail_z = bone_tail_world(arm, tip).z
        tip_low = min(tip_z, tip_tail_z)
        limbs.append({'root': r, 'chain': ch, 'tip_z': tip_low,
                      'reaches_ground': tip_low <= ground_thresh})
    # --- classify: FIRST the tail (a chain off the root/hips that extends
    # BACKWARD, away from front). It must be excluded before leg
    # classification, because a low-hanging tail tip can sit near the
    # ground and would otherwise be mistaken for a leg.
    # NOTE: compare bone PARENTS by name, not by object identity — each
    # access to bone.parent returns a fresh Python wrapper, so `is`
    # is False even for the same underlying bone.
    tail = None
    tail_root_name = None
    for L in limbs:
        r = L['root']
        d = bone_head_world(arm, r) - hips_pos
        if r.parent is not None and r.parent.name in (root.name, hips.name):
            if d.dot(front) < -0.05 * height:
                tail = [b.name for b in L['chain']]
                tail_root_name = r.name
                break
    # --- legs = ground-reaching chains (excluding the tail); arms = the
    # rest that attach to the chest/upper spine.
    legs_raw = [L for L in limbs
                if L['reaches_ground'] and L['root'].name != tail_root_name]
    arms_raw = []
    for L in limbs:
        if L['reaches_ground'] or L['root'].name == tail_root_name:
            continue
        arms_raw.append(L)
    # --- left/right by the root head's offset from the hips, along `right`.
    def side_of(bone):
        d = bone_head_world(arm, bone) - hips_pos
        return 'R' if d.dot(right) >= 0 else 'L'
    # --- legs: biped (2) or quadruped (4). For 4 legs, split front/hind
    # by how far forward the root sits relative to the hips.
    is_quad = len(legs_raw) >= 4
    legs = {}
    legs4 = {}
    if is_quad:
        for L in legs_raw:
            s = side_of(L['root'])
            fwd = (bone_head_world(arm, L['root']) - hips_pos).dot(front)
            key = ('F' if fwd > 0 else 'H') + s  # FR/FL/HR/HL
            legs4[key] = [b.name for b in L['chain']]
        # biped-style aliases: front legs act as arms, hind legs as legs
        legs = {'R': legs4['HR'], 'L': legs4['HL']}
        arms_raw = []  # arms are the front legs (set below)
    else:
        for L in legs_raw:
            legs[side_of(L['root'])] = [b.name for b in L['chain']]
    # --- arms: biped = non-ground chains off the chest; quadruped = the
    # front legs (they do the punching / sword work).
    arms = {}
    if is_quad:
        arms = {'R': legs4['FR'], 'L': legs4['FL']}
    else:
        for L in arms_raw:
            arms[side_of(L['root'])] = [b.name for b in L['chain']]
    # --- hands/paws: last bone of each arm chain.
    hands = {}
    for s, ch in arms.items():
        hands[s] = ch[-1]
    # --- paws (quadruped): last bone of each leg4 chain.
    paws4 = {}
    for k, ch in legs4.items():
        paws4[k] = ch[-1]
    # --- shoulder: the bone the arms attach to (their common parent).
    # This is the bone a torso TWIST must rotate. It is NOT always the
    # chest: on nhanvat3_1 the arms attach to bone_3 while the chest is
    # bone_4, and on soidown the front legs attach to bone_2. Probing a
    # twist on the chest would move nothing (the arms are not its
    # descendants), so the twist is probed/applied on the shoulder.
    shoulder = chest
    if arms:
        arm_parents = set()
        for ch in arms.values():
            b = arm.data.bones[ch[0]]
            if b.parent is not None:
                arm_parents.add(b.parent.name)
        if len(arm_parents) == 1:
            shoulder = arm_parents.pop()
    mapping = {
        'root': root.name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'shoulder': shoulder,
        'head': head_bone.name,
        'legs': legs,          # biped-style: R/L (hind legs on quadruped)
        'arms': arms,          # biped-style: R/L (front legs on quadruped)
        'hands': hands,
        'legs4': legs4,        # quadruped only: FR/FL/HR/HL
        'paws4': paws4,
        'tail': tail,
        'is_quadruped': is_quad,
        'front': [round(v, 3) for v in front],
        'right': [round(v, 3) for v in right],
    }
    log("mapping: " + json.dumps(mapping))
    if 'R' not in legs or 'L' not in legs:
        log("WARNING: leg mapping incomplete: %s" % json.dumps(legs))
    if 'R' not in arms or 'L' not in arms:
        log("WARNING: arm mapping incomplete: %s" % json.dumps(arms))
    return mapping

# ---------- empirical axis probing ----------
def probe_best_axis(arm, pb_name, ref_name, desired_dir, angle=PROBE_ANGLE):
    pb = arm.pose.bones[pb_name]
    ref = arm.pose.bones[ref_name]
    desired = desired_dir.normalized()
    base = pb.rotation_euler.copy()
    pb.rotation_mode = 'XYZ'
    p0 = pb_head_world(arm, ref)
    best = None
    for axis, idx in (('X', 0), ('Y', 1), ('Z', 2)):
        rot = base.copy()
        rot[idx] = base[idx] + angle
        pb.rotation_euler = rot
        bpy.context.view_layer.update()
        p1 = pb_head_world(arm, ref)
        d = (p1 - p0).dot(desired)
        pb.rotation_euler = base
        bpy.context.view_layer.update()
        if best is None or abs(d) > best[0]:
            best = (abs(d), axis, 1 if d >= 0 else -1, d)
    log("probe %s ref=%s dir=%s -> axis=%s sign=%+d |dot|=%.4f" % (
        pb_name, ref_name, tuple(desired), best[1], best[2], best[0]))
    return best[1], best[2], best[0]

def probe_twist_axis(arm, pb_name, arm_R_name, arm_L_name, front, angle=PROBE_ANGLE):
    """Differential twist probe: +rotation moves the RIGHT ref forward and
    the LEFT ref backward."""
    pb = arm.pose.bones[pb_name]
    refR = arm.pose.bones[arm_R_name]
    refL = arm.pose.bones[arm_L_name]
    desired = front.normalized()
    base = pb.rotation_euler.copy()
    pb.rotation_mode = 'XYZ'
    p0R = pb_head_world(arm, refR)
    p0L = pb_head_world(arm, refL)
    best = None
    for axis, idx in (('X', 0), ('Y', 1), ('Z', 2)):
        rot = base.copy()
        rot[idx] = base[idx] + angle
        pb.rotation_euler = rot
        bpy.context.view_layer.update()
        dR = (pb_head_world(arm, refR) - p0R).dot(desired)
        dL = (pb_head_world(arm, refL) - p0L).dot(desired)
        pb.rotation_euler = base
        bpy.context.view_layer.update()
        score = abs(dR - dL)
        if best is None or score > best[0]:
            sign = 1 if dR >= 0 else -1
            best = (score, axis, sign, dR, dL)
    log("probe-twist %s refs=%s/%s -> axis=%s sign=%+d |diff|=%.4f (dR=%.4f dL=%.4f)" % (
        pb_name, arm_R_name, arm_L_name, best[1], best[2], best[0], best[3], best[4]))
    return best[1], best[2]

def probe_all(arm, mapping, front, right, up):
    """Probe every control axis the Round 4 clips need. Keys:
    biped-style: thigh_fwd_R/L, shin_flex_R/L, ankle_R/L,
      arm_fwd_R/L, arm_across_R/L, upper_R/L, elbow_R/L.
    quadruped gait: thigh_fwd_FR/FL/HR/HL, shin_flex_FR/FL/HR/HL,
      ankle_FR/FL/HR/HL (FR/FL share the arm bones; HR/HL share the leg
      bones, so only the differing directions get fresh probes).
    spine: spine_lean, spine_twist, hips_twist. tail: tail_wag (quad)."""
    p = {}
    legs = mapping['legs']; arms = mapping['arms']; hands = mapping['hands']
    legs4 = mapping.get('legs4') or {}
    # legs (biped legs / quadruped hind legs): root swing, 2nd flex, 3rd up
    for side in ('R', 'L'):
        if side in legs and len(legs[side]) >= 2:
            toe = legs[side][-1]
            p['thigh_fwd_' + side] = probe_best_axis(arm, legs[side][0], toe, front)[:2]
            p['shin_flex_' + side] = probe_best_axis(arm, legs[side][1], toe, -front)[:2]
        if side in legs and len(legs[side]) >= 3:
            toe = legs[side][-1]
            p['ankle_' + side] = probe_best_axis(arm, legs[side][2], toe, up)[:2]
    # arms (biped arms / quadruped front legs): fwd, across, upper, elbow
    for side in ('R', 'L'):
        if side not in arms or side not in hands:
            continue
        hand = hands[side]
        across_dir = -right if side == 'R' else right
        p['arm_fwd_' + side] = probe_best_axis(arm, arms[side][0], hand, front)[:2]
        p['arm_across_' + side] = probe_best_axis(arm, arms[side][0], hand, across_dir)[:2]
        if len(arms[side]) >= 2:
            p['upper_' + side] = probe_best_axis(arm, arms[side][1], hand, front)[:2]
        if len(arms[side]) >= 3:
            p['elbow_' + side] = probe_best_axis(arm, arms[side][2], hand, front)[:2]
    # quadruped gait extras: front legs need a BACKWARD flex (shin) and an
    # UP (ankle) probe on the same bones the arm probes used forward.
    if mapping.get('is_quadruped'):
        for key, side in (('FR', 'R'), ('FL', 'L')):
            ch = legs4.get(key)
            if not ch:
                continue
            paw = ch[-1]
            p['thigh_fwd_' + key] = p.get('arm_fwd_' + side)  # same bone/dir
            if len(ch) >= 2:
                p['shin_flex_' + key] = probe_best_axis(arm, ch[1], paw, -front)[:2]
            if len(ch) >= 3:
                p['ankle_' + key] = probe_best_axis(arm, ch[2], paw, up)[:2]
        for key, side in (('HR', 'R'), ('HL', 'L')):
            p['thigh_fwd_' + key] = p.get('thigh_fwd_' + side)
            p['shin_flex_' + key] = p.get('shin_flex_' + side)
            p['ankle_' + key] = p.get('ankle_' + side)
    # spine lean / twist, hips twist (refs = arm roots = front legs on quad).
    # The twist rotates the SHOULDER (the bone the arms attach to), not
    # the chest — on some rigs the arms are not descendants of the chest,
    # so a chest twist would move nothing.
    p['spine_lean'] = probe_best_axis(arm, mapping['chest'], mapping['head'], front)[:2]
    if 'R' in arms and 'L' in arms:
        p['spine_twist'] = probe_twist_axis(arm, mapping['shoulder'], arms['R'][0], arms['L'][0], front)
        p['hips_twist'] = probe_twist_axis(arm, mapping['hips'], arms['R'][0], arms['L'][0], front)
    # tail wag: rotate tail root so the tail tip moves sideways (along right)
    if mapping.get('tail'):
        tail = mapping['tail']
        p['tail_wag'] = probe_best_axis(arm, tail[0], tail[-1], right)[:2]
        p['tail_lift'] = probe_best_axis(arm, tail[0], tail[-1], up)[:2]
    return p

# ---------- keyframe helpers ----------
AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}

def set_rot(arm, pb_name, probe, magnitude, frame):
    """Set rotation_euler component given by probe (axis, sign) to
    sign*magnitude, keyframe. Silently skips missing bones/probes."""
    if pb_name is None or probe is None:
        return
    pb = arm.pose.bones.get(pb_name)
    if pb is None:
        return
    axis, sign = probe
    r = list(pb.rotation_euler)
    r[AXIS_IDX[axis]] = sign * magnitude
    pb.rotation_euler = r
    pb.keyframe_insert(data_path='rotation_euler', frame=frame)

def set_loc_y(arm, pb_name, value, frame):
    if pb_name is None:
        return
    pb = arm.pose.bones.get(pb_name)
    if pb is None:
        return
    pb.location = (0.0, value, 0.0)
    pb.keyframe_insert(data_path='location', frame=frame)

def new_action(arm, name):
    act = bpy.data.actions.new(name=name)
    act.use_fake_user = True
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    return act

def key_pose(arm, mapping, probes, frame, pose):
    """Biped-style pose dict. Controls: thR/thL (thigh), shR/shL (shin),
    anR/anL (ankle), afR/afL (shoulder/front-leg fwd), acR/acL (across),
    upR/upL (upper/front-leg 2nd), elR/elL (elbow/front-leg 3rd),
    sl (spine lean), st (spine twist), ht (hips twist), hy (hips loc Y),
    tw (tail wag), tl (tail lift).
    On a quadruped, th/sh/an drive the HIND legs and af/ac/up/el drive
    the FRONT legs, so the same biped clip dicts produce a 4-legged
    motion. Rotations landing on the same (bone, axis) are SUMMED."""
    legs = mapping['legs']; arms = mapping['arms']
    items = []
    def add(bone, probe_key, mag):
        if bone is None or probe_key not in probes or probes[probe_key] is None:
            return
        items.append((bone, probes[probe_key], mag))
    if 'thR' in pose and 'R' in legs:
        add(legs['R'][0], 'thigh_fwd_R', pose['thR'])
    if 'thL' in pose and 'L' in legs:
        add(legs['L'][0], 'thigh_fwd_L', pose['thL'])
    if 'shR' in pose and 'R' in legs and len(legs['R']) >= 2:
        add(legs['R'][1], 'shin_flex_R', pose['shR'])
    if 'shL' in pose and 'L' in legs and len(legs['L']) >= 2:
        add(legs['L'][1], 'shin_flex_L', pose['shL'])
    if 'anR' in pose and 'R' in legs and len(legs['R']) >= 3:
        add(legs['R'][2], 'ankle_R', pose['anR'])
    if 'anL' in pose and 'L' in legs and len(legs['L']) >= 3:
        add(legs['L'][2], 'ankle_L', pose['anL'])
    if 'afR' in pose and 'R' in arms:
        add(arms['R'][0], 'arm_fwd_R', pose['afR'])
    if 'afL' in pose and 'L' in arms:
        add(arms['L'][0], 'arm_fwd_L', pose['afL'])
    if 'acR' in pose and 'R' in arms:
        add(arms['R'][0], 'arm_across_R', pose['acR'])
    if 'acL' in pose and 'L' in arms:
        add(arms['L'][0], 'arm_across_L', pose['acL'])
    if 'upR' in pose and 'R' in arms and len(arms['R']) >= 2:
        add(arms['R'][1], 'upper_R', pose['upR'])
    if 'upL' in pose and 'L' in arms and len(arms['L']) >= 2:
        add(arms['L'][1], 'upper_L', pose['upL'])
    if 'elR' in pose and 'R' in arms and len(arms['R']) >= 3:
        add(arms['R'][2], 'elbow_R', pose['elR'])
    if 'elL' in pose and 'L' in arms and len(arms['L']) >= 3:
        add(arms['L'][2], 'elbow_L', pose['elL'])
    if 'sl' in pose:
        add(mapping['chest'], 'spine_lean', pose['sl'])
        if len(mapping['spine']) >= 2:
            add(mapping['spine'][-2], 'spine_lean', pose['sl'] * 0.5)
    if 'st' in pose:
        add(mapping['shoulder'], 'spine_twist', pose['st'])
    if 'ht' in pose:
        add(mapping['hips'], 'hips_twist', pose['ht'])
    if 'tw' in pose and mapping.get('tail'):
        add(mapping['tail'][0], 'tail_wag', pose['tw'])
    if 'tl' in pose and mapping.get('tail'):
        add(mapping['tail'][0], 'tail_lift', pose['tl'])
    acc = {}
    for bone, (axis, sign), mag in items:
        key = (bone, axis)
        acc[key] = acc.get(key, 0.0) + sign * mag
    for (bone, axis), val in acc.items():
        pb = arm.pose.bones[bone]
        r = list(pb.rotation_euler)
        r[AXIS_IDX[axis]] = val
        pb.rotation_euler = r
        pb.keyframe_insert(data_path='rotation_euler', frame=frame)
    if 'hy' in pose:
        set_loc_y(arm, mapping['hips'], pose['hy'], frame)

def key_pose4(arm, mapping, probes, frame, pose):
    """Quadruped gait pose dict. Controls per leg FR/FL/HR/HL:
    th<key> (root swing), sh<key> (2nd flex), an<key> (3rd up),
    plus sl/st/ht/hy/tw/tl as in key_pose. Used by Walk4/Trot/Gallop."""
    legs4 = mapping.get('legs4') or {}
    items = []
    def add(bone, probe_key, mag):
        if bone is None or probe_key not in probes or probes[probe_key] is None:
            return
        items.append((bone, probes[probe_key], mag))
    for key in ('FR', 'FL', 'HR', 'HL'):
        ch = legs4.get(key)
        if not ch:
            continue
        if ('th' + key) in pose:
            add(ch[0], 'thigh_fwd_' + key, pose['th' + key])
        if ('sh' + key) in pose and len(ch) >= 2:
            add(ch[1], 'shin_flex_' + key, pose['sh' + key])
        if ('an' + key) in pose and len(ch) >= 3:
            add(ch[2], 'ankle_' + key, pose['an' + key])
    if 'sl' in pose:
        add(mapping['chest'], 'spine_lean', pose['sl'])
        if len(mapping['spine']) >= 2:
            add(mapping['spine'][-2], 'spine_lean', pose['sl'] * 0.5)
    if 'st' in pose:
        add(mapping['shoulder'], 'spine_twist', pose['st'])
    if 'ht' in pose:
        add(mapping['hips'], 'hips_twist', pose['ht'])
    if 'tw' in pose and mapping.get('tail'):
        add(mapping['tail'][0], 'tail_wag', pose['tw'])
    if 'tl' in pose and mapping.get('tail'):
        add(mapping['tail'][0], 'tail_lift', pose['tl'])
    acc = {}
    for bone, (axis, sign), mag in items:
        k = (bone, axis)
        acc[k] = acc.get(k, 0.0) + sign * mag
    for (bone, axis), val in acc.items():
        pb = arm.pose.bones[bone]
        r = list(pb.rotation_euler)
        r[AXIS_IDX[axis]] = val
        pb.rotation_euler = r
        pb.keyframe_insert(data_path='rotation_euler', frame=frame)
    if 'hy' in pose:
        set_loc_y(arm, mapping['hips'], pose['hy'], frame)

def set_sword_scale(arm, value, frame):
    """Keyframe the sword-holder bone's scale (1 = visible, 0 = hidden).
    bone_sword is a real bone, so its scale F-curves live in the
    armature's action and bake into the same FBX take as the bones."""
    pb = arm.pose.bones.get('bone_sword')
    if pb is None:
        return
    pb.scale = (float(value), float(value), float(value))
    pb.keyframe_insert(data_path='scale', frame=frame)

# ---------- procedural sword ----------
def build_sword(arm, mapping, front, right, up):
    """Low-poly sword bone-parented to a new 'bone_sword' bone (child of
    the RightHand / front-right paw bone, use_deform=False). Returns
    (sword_obj, hand_bone_name, handle_center_armature_space) or Nones."""
    hand_name = mapping['hands'].get('R')
    if not hand_name:
        log("WARNING: no RightHand found, sword skipped")
        return None, None, None
    hb = arm.data.bones[hand_name]
    H = Vector(hb.head_local)
    D = Vector(hb.tail_local) - Vector(hb.head_local)
    if D.length < 1e-6:
        D = Vector((0.0, 0.0, -1.0))
    D.normalize()
    upv = Vector((0.0, 0.0, 1.0))
    if abs(D.dot(upv)) > 0.9:
        upv = Vector((0.0, 1.0, 0.0))
    S = D.cross(upv)
    if S.length < 1e-6:
        S = Vector((1.0, 0.0, 0.0))
    S.normalize()
    F = S.cross(D).normalized()
    log("sword: hand=%s H=%s D=%s" % (hand_name, tuple(round(v, 4) for v in H), tuple(round(v, 3) for v in D)))
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones.new('bone_sword')
    eb.head = H
    eb.tail = H + D * 0.10
    eb.parent = arm.data.edit_bones[hand_name]
    eb.use_deform = False
    bpy.ops.object.mode_set(mode='OBJECT')
    log("sword: bone_sword created (child of %s)" % hand_name)

    def box(center, d0, d1, s0, s1, f0, f1):
        pts = []
        for dd in (d0, d1):
            for ss in (s0, s1):
                for ff in (f0, f1):
                    pts.append(center + D * dd + S * ss + F * ff)
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return pts, faces

    verts, faces = [], []
    def add_box(center, d0, d1, s0, s1, f0, f1):
        pts, fc = box(center, d0, d1, s0, s1, f0, f1)
        base = len(verts)
        verts.extend(pts)
        faces.extend([(a + base, b + base, c + base, d + base) for (a, b, c, d) in fc])

    add_box(H, -0.05, 0.06, -0.012, 0.012, -0.012, 0.012)   # handle
    add_box(H, -0.065, -0.05, -0.016, 0.016, -0.016, 0.016)  # pommel
    add_box(H, 0.055, 0.067, -0.042, 0.042, -0.012, 0.012)   # guard
    add_box(H, 0.067, 0.37, -0.016, 0.016, -0.004, 0.004)    # blade
    tip_base_c = H + D * 0.37
    tip_apex = H + D * 0.43
    base_idx = len(verts)
    for ss in (-0.016, 0.016):
        for ff in (-0.004, 0.004):
            verts.append(tip_base_c + S * ss + F * ff)
    verts.append(tip_apex)
    apex = len(verts) - 1
    faces.extend([
        (base_idx + 0, base_idx + 1, apex),
        (base_idx + 1, base_idx + 3, apex),
        (base_idx + 3, base_idx + 2, apex),
        (base_idx + 2, base_idx + 0, apex),
    ])
    me = bpy.data.meshes.new("Sword")
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    sword = bpy.data.objects.new("Sword", me)
    bpy.context.collection.objects.link(sword)
    sword.matrix_world = arm.matrix_world
    mat = bpy.data.materials.new(name="SwordMetal")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.75, 0.78, 0.82, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.85
        bsdf.inputs["Roughness"].default_value = 0.35
    me.materials.append(mat)
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    sword.select_set(True)
    bpy.context.view_layer.objects.active = arm
    arm.data.bones.active = arm.data.bones['bone_sword']
    bpy.ops.object.parent_set(type='BONE')
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = arm
    bpy.context.view_layer.update()
    log("sword built: %d verts, bone-parented to bone_sword" % len(verts))
    return sword, hand_name, H

# ---------- clip builders (biped-style; on a quadruped the same dicts
# drive hind legs via th/sh/an and front legs via af/ac/up/el, so all
# four legs move) ----------
def build_clip(arm, mapping, probes, name, frame_end, keys, sword_scale):
    """keys: list of (frame, pose-dict). sword_scale keyframed per frame
    (1 = sword in hand, 0 = hidden for bare-hand)."""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, frame_end
    new_action(arm, name)
    for f, pose in keys:
        key_pose(arm, mapping, probes, f, pose)
        set_sword_scale(arm, sword_scale, f)

def build_idle(arm, mapping, probes):
    frames = [0, 14, 28, 42, 57]
    lean = [0.0, -0.04, 0.0, 0.04, 0.0]
    bob = [0.0, 0.005, 0.0, -0.003, 0.0]
    keys = []
    for i, f in enumerate(frames):
        af = 0.06 if f in (14, 42) else 0.0
        pose = {'afR': af, 'afL': af, 'upR': 0.15, 'upL': 0.15,
                'sl': lean[i], 'hy': bob[i]}
        if mapping.get('tail'):
            pose['tw'] = 0.15 if f in (14, 42) else -0.15
        keys.append((f, pose))
    build_clip(arm, mapping, probes, 'Idle', 57, keys, 1.0)

def build_run(arm, mapping, probes):
    frames = [0, 5, 10, 15, 19]
    thL = [0.0, 0.45, 0.0, -0.45, 0.0]
    thR = [0.0, -0.45, 0.0, 0.45, 0.0]
    shL = [0.70, 0.35, 0.0, 0.35, 0.70]
    shR = [0.0, 0.35, 0.70, 0.35, 0.0]
    afR = [0.0, 0.35, 0.0, -0.35, 0.0]
    afL = [0.0, -0.35, 0.0, 0.35, 0.0]
    tw = [0.0, 0.10, 0.0, -0.10, 0.0]
    bob = [0.0, 0.03, 0.0, 0.03, 0.0]
    keys = []
    for i, f in enumerate(frames):
        pose = {'thL': thL[i], 'thR': thR[i], 'shL': shL[i], 'shR': shR[i],
                'afR': afR[i], 'afL': afL[i], 'upR': 0.5, 'upL': 0.5,
                'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.06, 'hy': bob[i]}
        if mapping.get('tail'):
            pose['tw'] = 0.2 if f in (5, 15) else 0.0
        keys.append((f, pose))
    build_clip(arm, mapping, probes, 'Run', 19, keys, 1.0)

def build_attack(arm, mapping, probes):
    frames = [0, 12, 24, 36, 57]
    afR = [0.2, -0.3, 1.0, 1.0, 0.2]
    upR = [1.0, 1.3, 0.15, 0.15, 1.0]
    afL = [0.3, 0.5, 0.2, 0.2, 0.3]
    upL = [0.9, 0.9, 0.9, 0.9, 0.9]
    tw = [0.0, -0.15, 0.30, 0.30, 0.0]
    ln = [0.0, -0.05, 0.12, 0.12, 0.0]
    keys = []
    for i, f in enumerate(frames):
        keys.append((f, {'afR': afR[i], 'upR': upR[i], 'afL': afL[i], 'upL': upL[i],
                         'st': tw[i], 'ht': tw[i] * 0.5, 'sl': ln[i]}))
    build_clip(arm, mapping, probes, 'Attack', 57, keys, 0.0)

def build_slash(arm, mapping, probes):
    keys = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0}),
        (8,  {'afR': 0.5, 'upR': 0.7, 'elR': 1.1, 'acR': -0.3, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.20, 'ht': -0.10}),
        (16, {'afR': 0.8, 'upR': 0.5, 'elR': 0.6, 'acR': 0.2, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.05, 'ht': 0.03}),
        (24, {'afR': 1.0, 'upR': 0.3, 'elR': 0.15, 'acR': 0.5, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.10, 'st': 0.25, 'ht': 0.13}),
        (32, {'afR': 0.6, 'upR': 0.4, 'elR': 0.3, 'acR': 0.4, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.15, 'ht': 0.08}),
        (40, {'afR': 0.4, 'upR': 0.6, 'elR': 0.8, 'acR': -0.1, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': -0.05, 'ht': -0.03}),
        (47, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Slash', 47, keys, 1.0)

def build_thrust(arm, mapping, probes):
    keys = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0}),
        (8,  {'afR': 0.0, 'upR': 0.8, 'elR': 1.2, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.15, 'ht': -0.08}),
        (16, {'afR': 0.7, 'upR': 0.4, 'elR': 0.5, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.05, 'st': 0.10, 'ht': 0.05}),
        (24, {'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.12, 'st': 0.25, 'ht': 0.13}),
        (32, {'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.12, 'st': 0.25, 'ht': 0.13}),
        (40, {'afR': 0.5, 'upR': 0.6, 'elR': 0.7, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0}),
        (47, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'ht': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Thrust', 47, keys, 1.0)

def build_jab(arm, mapping, probes):
    keys = [
        (0,  {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
        (5,  {'afL': 0.1, 'upL': 0.7, 'elL': 1.0, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': -0.05, 'ht': -0.03}),
        (10, {'afL': 1.0, 'upL': 0.2, 'elL': 0.1, 'afR': 0.2, 'upR': 0.6, 'elR': 0.9, 'sl': 0.03, 'st': 0.10, 'ht': 0.05}),
        (15, {'afL': 0.4, 'upL': 0.6, 'elL': 0.7, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
        (19, {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Jab', 19, keys, 0.0)

def build_cross(arm, mapping, probes):
    keys = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0}),
        (5,  {'afR': 0.0, 'upR': 0.8, 'elR': 1.1, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.15, 'ht': -0.08}),
        (10, {'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'sl': 0.10, 'st': 0.30, 'ht': 0.15}),
        (15, {'afR': 0.5, 'upR': 0.6, 'elR': 0.6, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0}),
        (19, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Cross', 19, keys, 0.0)

def build_hook(arm, mapping, probes):
    keys = [
        (0,  {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'acL': 0.0, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
        (7,  {'afL': 0.2, 'upL': 0.7, 'elL': 1.1, 'acL': -0.2, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': -0.03, 'st': -0.20, 'ht': -0.10}),
        (14, {'afL': 0.6, 'upL': 0.4, 'elL': 0.5, 'acL': 0.6, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.08, 'st': 0.25, 'ht': 0.13}),
        (21, {'afL': 0.4, 'upL': 0.6, 'elL': 0.7, 'acL': 0.3, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.03, 'st': 0.10, 'ht': 0.05}),
        (29, {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'acL': 0.0, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Hook', 29, keys, 0.0)

def build_uppercut(arm, mapping, probes):
    keys = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1}),
        (7,  {'afR': -0.2, 'upR': 0.8, 'elR': 1.2, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': -0.05, 'st': -0.20, 'ht': -0.10, 'hy': -0.02, 'thR': 0.25, 'thL': 0.25, 'shR': 0.35, 'shL': 0.35}),
        (14, {'afR': 0.7, 'upR': 0.3, 'elR': 0.4, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.10, 'st': 0.25, 'ht': 0.13, 'hy': 0.03, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1}),
        (21, {'afR': 0.5, 'upR': 0.5, 'elR': 0.6, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.03, 'st': 0.10, 'ht': 0.05, 'hy': 0.0, 'thR': 0.1, 'thL': 0.1, 'shR': 0.2, 'shL': 0.2}),
        (29, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1}),
    ]
    build_clip(arm, mapping, probes, 'Uppercut', 29, keys, 0.0)

def build_combo(arm, mapping, probes):
    keys = [
        (0,  {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
        (8,  {'afL': 0.1, 'upL': 0.7, 'elL': 1.0, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': -0.05, 'ht': -0.03}),
        (16, {'afL': 1.0, 'upL': 0.2, 'elL': 0.1, 'afR': 0.2, 'upR': 0.6, 'elR': 0.9, 'sl': 0.03, 'st': 0.10, 'ht': 0.05}),
        (24, {'afL': 0.4, 'upL': 0.6, 'elL': 0.7, 'afR': 0.0, 'upR': 0.8, 'elR': 1.1, 'sl': -0.05, 'st': -0.15, 'ht': -0.08}),
        (32, {'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'afR': 1.1, 'upR': 0.2, 'elR': 0.05, 'sl': 0.10, 'st': 0.30, 'ht': 0.15}),
        (40, {'afL': 0.2, 'upL': 0.7, 'elL': 1.1, 'acL': -0.2, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': -0.03, 'st': -0.20, 'ht': -0.10}),
        (48, {'afL': 0.6, 'upL': 0.4, 'elL': 0.5, 'acL': 0.6, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.08, 'st': 0.25, 'ht': 0.13}),
        (57, {'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'sl': 0.0, 'st': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Combo', 57, keys, 0.0)

def build_walk(arm, mapping, probes):
    frames = [0, 8, 16, 24, 31]
    thL = [0.0, 0.25, 0.0, -0.25, 0.0]
    thR = [0.0, -0.25, 0.0, 0.25, 0.0]
    shL = [0.30, 0.15, 0.30, 0.50, 0.30]
    shR = [0.30, 0.50, 0.30, 0.15, 0.30]
    afR = [0.0, 0.20, 0.0, -0.20, 0.0]
    afL = [0.0, -0.20, 0.0, 0.20, 0.0]
    tw = [0.0, 0.06, 0.0, -0.06, 0.0]
    bob = [0.0, 0.015, 0.0, 0.015, 0.0]
    keys = []
    for i, f in enumerate(frames):
        pose = {'thL': thL[i], 'thR': thR[i], 'shL': shL[i], 'shR': shR[i],
                'afR': afR[i], 'afL': afL[i], 'upR': 0.25, 'upL': 0.25,
                'elR': 0.25, 'elL': 0.25, 'anR': 0.05, 'anL': 0.05,
                'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.03, 'hy': bob[i]}
        if mapping.get('tail'):
            pose['tw'] = 0.12 if f in (8, 24) else -0.12
        keys.append((f, pose))
    build_clip(arm, mapping, probes, 'Walk', 31, keys, 1.0)

def build_jump(arm, mapping, probes):
    keys = [
        (0,  {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0}),
        (7,  {'thR': 0.5, 'thL': 0.5, 'shR': 0.8, 'shL': 0.8, 'afR': -0.3, 'afL': -0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.5, 'elL': 0.5, 'sl': 0.05, 'st': 0.0, 'hy': -0.08}),
        (14, {'thR': -0.1, 'thL': -0.1, 'shR': 0.05, 'shL': 0.05, 'afR': 0.8, 'afL': 0.8, 'upR': 0.3, 'upL': 0.3, 'elR': 0.2, 'elL': 0.2, 'sl': 0.05, 'st': 0.0, 'hy': 0.15}),
        (21, {'thR': 0.4, 'thL': 0.4, 'shR': 0.7, 'shL': 0.7, 'afR': 0.2, 'afL': 0.2, 'upR': 0.6, 'upL': 0.6, 'elR': 0.5, 'elL': 0.5, 'sl': 0.03, 'st': 0.0, 'hy': -0.05}),
        (29, {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Jump', 29, keys, 1.0)

def build_wave(arm, mapping, probes):
    keys = [
        (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': 0.0}),
        (8,  {'afR': 1.1, 'upR': 0.3, 'elR': 0.4, 'acR': 0.25, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': 0.05, 'ht': 0.03}),
        (16, {'afR': 1.1, 'upR': 0.3, 'elR': 0.4, 'acR': -0.25, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': -0.05, 'ht': -0.03}),
        (24, {'afR': 1.1, 'upR': 0.3, 'elR': 0.4, 'acR': 0.25, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': 0.05, 'ht': 0.03}),
        (32, {'afR': 1.1, 'upR': 0.3, 'elR': 0.4, 'acR': -0.25, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': -0.05, 'ht': -0.03}),
        (40, {'afR': 1.1, 'upR': 0.3, 'elR': 0.4, 'acR': 0.1, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': 0.0}),
        (47, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'acR': 0.0, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'st': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Wave', 47, keys, 1.0)

def build_bow(arm, mapping, probes):
    keys = [
        (0,  {'sl': 0.0, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'hy': 0.0}),
        (12, {'sl': 0.25, 'afR': 0.2, 'afL': 0.2, 'upR': 0.6, 'upL': 0.6, 'elR': 0.5, 'elL': 0.5, 'thR': 0.05, 'thL': 0.05, 'shR': 0.15, 'shL': 0.15, 'hy': -0.01}),
        (24, {'sl': 0.55, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.4, 'elL': 0.4, 'thR': 0.1, 'thL': 0.1, 'shR': 0.15, 'shL': 0.15, 'hy': -0.02}),
        (36, {'sl': 0.25, 'afR': 0.2, 'afL': 0.2, 'upR': 0.6, 'upL': 0.6, 'elR': 0.5, 'elL': 0.5, 'thR': 0.05, 'thL': 0.05, 'shR': 0.15, 'shL': 0.15, 'hy': -0.01}),
        (47, {'sl': 0.0, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'hy': 0.0}),
    ]
    build_clip(arm, mapping, probes, 'Bow', 47, keys, 1.0)

# ---------- NEW clips (not in Round 2) ----------
def build_kick(arm, mapping, probes):
    """Front kick with the right leg (hind-right on a biped).
    On a QUADRUPED the hind leg cannot reach past the chest, so the
    kick is a FRONT-paw strike with the front-right leg instead."""
    if mapping['is_quadruped']:
        keys = [
            (0,  {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'tw': 0.0}),
            (7,  {'afR': -0.4, 'upR': 0.8, 'elR': 1.1, 'afL': 0.4, 'upL': 0.6, 'elL': 0.9, 'thR': 0.1, 'thL': 0.0, 'shR': 0.2, 'shL': 0.1, 'sl': -0.06, 'st': -0.10, 'hy': -0.01, 'tw': 0.1}),
            (14, {'afR': 1.0, 'upR': 0.2, 'elR': 0.1, 'afL': 0.2, 'upL': 0.6, 'elL': 0.9, 'thR': -0.1, 'thL': 0.1, 'shR': 0.1, 'shL': 0.2, 'sl': 0.10, 'st': 0.10, 'hy': 0.01, 'tw': -0.1}),
            (21, {'afR': 0.4, 'upR': 0.5, 'elR': 0.6, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.02, 'st': 0.03, 'hy': 0.0, 'tw': 0.0}),
            (29, {'afR': 0.3, 'upR': 0.6, 'elR': 0.9, 'afL': 0.3, 'upL': 0.6, 'elL': 0.9, 'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'sl': 0.0, 'st': 0.0, 'hy': 0.0, 'tw': 0.0}),
        ]
    else:
        keys = [
            (0,  {'thR': 0.0, 'shR': 0.1, 'thL': 0.0, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0}),
            (7,  {'thR': 0.55, 'shR': 0.9, 'thL': 0.05, 'shL': 0.15, 'afR': -0.2, 'afL': 0.4, 'upR': 0.6, 'upL': 0.6, 'elR': 0.7, 'elL': 0.9, 'sl': -0.06, 'st': -0.10, 'ht': -0.05, 'hy': -0.01}),
            (14, {'thR': 0.85, 'shR': 0.05, 'thL': -0.05, 'shL': 0.2, 'afR': -0.3, 'afL': 0.5, 'upR': 0.6, 'upL': 0.6, 'elR': 0.6, 'elL': 0.9, 'sl': 0.08, 'st': 0.15, 'ht': 0.08, 'hy': 0.01}),
            (21, {'thR': 0.4, 'shR': 0.5, 'thL': 0.0, 'shL': 0.15, 'afR': 0.0, 'afL': 0.4, 'upR': 0.6, 'upL': 0.6, 'elR': 0.8, 'elL': 0.9, 'sl': 0.02, 'st': 0.05, 'ht': 0.03, 'hy': 0.0}),
            (29, {'thR': 0.0, 'shR': 0.1, 'thL': 0.0, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'st': 0.0, 'hy': 0.0}),
        ]
    build_clip(arm, mapping, probes, 'Kick', 29, keys, 0.0)

def build_dance(arm, mapping, probes):
    """Rhythmic dance loop (0-57, seamless): bounce + arm sway + twist."""
    frames = [0, 14, 28, 42, 57]
    bob = [0.0, 0.04, 0.0, 0.04, 0.0]
    sway = [0.0, 0.35, 0.0, -0.35, 0.0]
    tw = [0.0, 0.15, 0.0, -0.15, 0.0]
    keys = []
    for i, f in enumerate(frames):
        pose = {'hy': bob[i], 'acR': sway[i], 'acL': -sway[i],
                'afR': 0.4, 'afL': 0.4, 'upR': 0.5, 'upL': 0.5,
                'elR': 0.6, 'elL': 0.6, 'st': tw[i], 'ht': tw[i] * 0.5,
                'sl': 0.03, 'thR': 0.15, 'thL': 0.15, 'shR': 0.3, 'shL': 0.3}
        if mapping.get('tail'):
            pose['tw'] = 0.3 if f in (14, 42) else -0.3
        keys.append((f, pose))
    build_clip(arm, mapping, probes, 'Dance', 57, keys, 1.0)

def build_sit(arm, mapping, probes):
    """Lower to a seated pose and back. Biped: thighs forward, knees bent,
    hips low. Quadruped (dog sit): hindquarters fold down, front legs
    stay straight, chest up."""
    if mapping.get('is_quadruped'):
        keys = [
            (0,  {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.0, 'afL': 0.0, 'upR': 0.1, 'upL': 0.1, 'sl': 0.0, 'hy': 0.0}),
            (12, {'thR': 0.5, 'thL': 0.5, 'shR': 0.9, 'shL': 0.9, 'afR': 0.1, 'afL': 0.1, 'upR': 0.1, 'upL': 0.1, 'sl': -0.15, 'hy': -0.06}),
            (24, {'thR': 0.9, 'thL': 0.9, 'shR': 1.2, 'shL': 1.2, 'afR': 0.15, 'afL': 0.15, 'upR': 0.05, 'upL': 0.05, 'sl': -0.25, 'hy': -0.10}),
            (36, {'thR': 0.5, 'thL': 0.5, 'shR': 0.9, 'shL': 0.9, 'afR': 0.1, 'afL': 0.1, 'upR': 0.1, 'upL': 0.1, 'sl': -0.15, 'hy': -0.06}),
            (47, {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.0, 'afL': 0.0, 'upR': 0.1, 'upL': 0.1, 'sl': 0.0, 'hy': 0.0}),
        ]
    else:
        keys = [
            (0,  {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'hy': 0.0}),
            (12, {'thR': 0.45, 'thL': 0.45, 'shR': 0.6, 'shL': 0.6, 'afR': 0.2, 'afL': 0.2, 'upR': 0.6, 'upL': 0.6, 'elR': 0.7, 'elL': 0.7, 'sl': 0.05, 'hy': -0.05}),
            (24, {'thR': 0.95, 'thL': 0.95, 'shR': 1.1, 'shL': 1.1, 'afR': 0.1, 'afL': 0.1, 'upR': 0.6, 'upL': 0.6, 'elR': 0.5, 'elL': 0.5, 'sl': 0.08, 'hy': -0.10}),
            (36, {'thR': 0.45, 'thL': 0.45, 'shR': 0.6, 'shL': 0.6, 'afR': 0.2, 'afL': 0.2, 'upR': 0.6, 'upL': 0.6, 'elR': 0.7, 'elL': 0.7, 'sl': 0.05, 'hy': -0.05}),
            (47, {'thR': 0.0, 'thL': 0.0, 'shR': 0.1, 'shL': 0.1, 'afR': 0.3, 'afL': 0.3, 'upR': 0.6, 'upL': 0.6, 'elR': 0.9, 'elL': 0.9, 'sl': 0.0, 'hy': 0.0}),
        ]
    build_clip(arm, mapping, probes, 'Sit', 47, keys, 1.0)

# ---------- QUADRUPED gaits (soidown only) ----------
def build_clip4(arm, mapping, probes, name, frame_end, keys, sword_scale):
    """Gait clip using key_pose4 (all four legs)."""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, frame_end
    new_action(arm, name)
    for f, pose in keys:
        key_pose4(arm, mapping, probes, f, pose)
        set_sword_scale(arm, sword_scale, f)

def build_walk4(arm, mapping, probes):
    """4-beat lateral-sequence walk: FL -> HR -> FR -> HL, each leg lifts
    in turn, with body sway and tail wag. Seamless loop (31 = 0)."""
    frames = [0, 8, 16, 24, 31]
    # per-leg swing (th) and flex (sh): each leg peaks at its own frame
    thFL = [0.0, 0.30, 0.0, -0.15, 0.0]
    thHR = [0.0, -0.15, 0.30, 0.0, 0.0]
    thFR = [0.0, 0.0, -0.15, 0.30, 0.0]
    thHL = [0.0, 0.0, 0.0, -0.15, 0.0]
    shFL = [0.15, 0.45, 0.15, 0.25, 0.15]
    shHR = [0.15, 0.25, 0.45, 0.15, 0.15]
    shFR = [0.15, 0.15, 0.25, 0.45, 0.15]
    shHL = [0.15, 0.15, 0.15, 0.25, 0.15]
    sway = [0.0, 0.05, 0.0, -0.05, 0.0]
    bob = [0.0, 0.01, 0.0, 0.01, 0.0]
    keys = []
    for i, f in enumerate(frames):
        pose = {'thFL': thFL[i], 'thHR': thHR[i], 'thFR': thFR[i], 'thHL': thHL[i],
                'shFL': shFL[i], 'shHR': shHR[i], 'shFR': shFR[i], 'shHL': shHL[i],
                'st': sway[i], 'ht': sway[i] * 0.5, 'sl': 0.02, 'hy': bob[i],
                'tw': 0.15 if f in (8, 24) else -0.15}
        keys.append((f, pose))
    build_clip4(arm, mapping, probes, 'Walk4', 31, keys, 1.0)

def build_trot(arm, mapping, probes):
    """2-beat diagonal trot: (FL+HR) together, then (FR+HL) together.
    Seamless loop (19 = 0)."""
    frames = [0, 5, 10, 15, 19]
    # diagonal pair A = FL+HR, pair B = FR+HL
    thA = [0.0, 0.40, 0.0, -0.40, 0.0]
    thB = [0.0, -0.40, 0.0, 0.40, 0.0]
    shA = [0.50, 0.25, 0.50, 0.80, 0.50]
    shB = [0.50, 0.80, 0.50, 0.25, 0.50]
    flex = [0.0, 0.08, 0.0, -0.08, 0.0]
    bob = [0.0, 0.025, 0.0, 0.025, 0.0]
    keys = []
    for i, f in enumerate(frames):
        pose = {'thFL': thA[i], 'thHR': thA[i], 'thFR': thB[i], 'thHL': thB[i],
                'shFL': shA[i], 'shHR': shA[i], 'shFR': shB[i], 'shHL': shB[i],
                'sl': flex[i], 'st': flex[i] * 0.5, 'ht': flex[i] * 0.3,
                'hy': bob[i], 'tw': 0.2 if f in (5, 15) else 0.0}
        keys.append((f, pose))
    build_clip4(arm, mapping, probes, 'Trot', 19, keys, 1.0)

def build_gallop(arm, mapping, probes):
    """Rotary gallop: front pair strikes, then hind pair, big spine arch
    and an airborne phase. Seamless loop (19 = 0)."""
    frames = [0, 5, 10, 15, 19]
    # front legs and hind legs move as pairs, offset in phase
    thF = [0.0, -0.50, 0.30, 0.55, 0.0]   # front pair: back -> reach -> push
    thH = [0.0, 0.55, 0.30, -0.50, 0.0]   # hind pair: opposite phase
    shF = [0.40, 0.70, 0.20, 0.60, 0.40]
    shH = [0.60, 0.20, 0.70, 0.40, 0.60]
    arch = [0.0, -0.12, 0.10, -0.12, 0.0]  # spine arch/hollow
    bob = [0.0, 0.05, 0.02, 0.05, 0.0]     # body rises in the air phase
    keys = []
    for i, f in enumerate(frames):
        pose = {'thFL': thF[i], 'thFR': thF[i], 'thHL': thH[i], 'thHR': thH[i],
                'shFL': shF[i], 'shFR': shF[i], 'shHL': shH[i], 'shHR': shH[i],
                'sl': arch[i], 'st': 0.0, 'ht': arch[i] * 0.4,
                'hy': bob[i], 'tw': 0.25 if f in (5, 15) else -0.1,
                'tl': 0.15 if f == 10 else 0.0}
        keys.append((f, pose))
    build_clip4(arm, mapping, probes, 'Gallop', 19, keys, 1.0)

# ---------- smoothing ----------
def smooth_all_actions():
    """Set every F-curve to BEZIER with AUTO handles (ease in/out, smooth arcs)."""
    n = 0
    for act in bpy.data.actions:
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
                kp.handle_left_type = 'AUTO'
                kp.handle_right_type = 'AUTO'
            n += 1
    log("smoothed %d fcurves across %d actions" % (n, len(bpy.data.actions)))
    bpy.context.view_layer.update()

def smoothness_check(arm):
    """Per action: max per-frame joint-angle change (degrees, from the
    baked rotation_euler F-curves) and, for loop clips, the start/end seam
    (position + velocity). Returns dict action -> metrics."""
    out = {}
    for act in bpy.data.actions:
        fcs = [fc for fc in act.fcurves if 'rotation_euler' in fc.data_path]
        if not fcs:
            continue
        fmin = int(min(k.co.x for fc in fcs for k in fc.keyframe_points))
        fmax = int(max(k.co.x for fc in fcs for k in fc.keyframe_points))
        max_step = 0.0
        for fc in fcs:
            prev = fc.evaluate(fmin)
            for f in range(fmin + 1, fmax + 1):
                v = fc.evaluate(f)
                d = abs(math.degrees(v - prev))
                if d > max_step:
                    max_step = d
                prev = v
        seam_pos = 0.0
        seam_vel = 0.0
        if act.name in ('Idle', 'Run', 'Walk', 'Dance', 'Walk4', 'Trot', 'Gallop'):
            for fc in fcs:
                seam_pos = max(seam_pos, abs(math.degrees(fc.evaluate(fmax) - fc.evaluate(fmin))))
                s0 = abs(math.degrees(fc.evaluate(fmin + 1) - fc.evaluate(fmin)))
                s1 = abs(math.degrees(fc.evaluate(fmax) - fc.evaluate(fmax - 1)))
                seam_vel = max(seam_vel, abs(s1 - s0))
        out[act.name] = {
            'frames': [fmin, fmax],
            'max_step_deg': round(max_step, 3),
            'seam_pos_deg': round(seam_pos, 3),
            'seam_vel_deg': round(seam_vel, 3),
        }
        log("smooth %s: max_step=%.2f deg/frame seam_pos=%.2f deg seam_vel=%.2f deg/frame" % (
            act.name, max_step, seam_pos, seam_vel))
    return out

# ---------- export ----------
def export_fbx(arm, out_path):
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 0, 57
    bpy.ops.export_scene.fbx(
        filepath=out_path,
        use_selection=False,
        bake_anim=True,
        bake_anim_use_all_actions=True,
        bake_anim_use_nla_strips=False,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        add_leaf_bones=False,
        path_mode='COPY',
        embed_textures=True,
    )
    log("exported %s (%d bytes)" % (out_path, os.path.getsize(out_path)))

# ---------- main ----------
def main():
    inp, out = parse_args()
    if not inp or not out:
        print("Usage: blender -b --python animate_unirig_round4.py -- <in.glb> <out.fbx>")
        return 1
    arm, mesh = import_glb(inp)
    log("armature=%s mesh=%s verts=%d" % (arm.name, mesh.name, len(mesh.data.vertices)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right, up, zmin, height)
    probes = probe_all(arm, mapping, front, right, up)
    sword, hand_name, handle_H = build_sword(arm, mapping, front, right, up)
    # --- 14 biped-style clips (on a quadruped the same dicts drive all
    # four legs: hind legs via th/sh/an, front legs via af/ac/up/el).
    build_idle(arm, mapping, probes)
    build_run(arm, mapping, probes)
    build_attack(arm, mapping, probes)
    build_slash(arm, mapping, probes)
    build_thrust(arm, mapping, probes)
    build_jab(arm, mapping, probes)
    build_cross(arm, mapping, probes)
    build_hook(arm, mapping, probes)
    build_uppercut(arm, mapping, probes)
    build_combo(arm, mapping, probes)
    build_walk(arm, mapping, probes)
    build_jump(arm, mapping, probes)
    build_wave(arm, mapping, probes)
    build_bow(arm, mapping, probes)
    # --- 3 new clips.
    build_kick(arm, mapping, probes)
    build_dance(arm, mapping, probes)
    build_sit(arm, mapping, probes)
    # --- 3 quadruped gaits (wolf only).
    if mapping.get('is_quadruped'):
        build_walk4(arm, mapping, probes)
        build_trot(arm, mapping, probes)
        build_gallop(arm, mapping, probes)
    smooth_all_actions()
    smooth = smoothness_check(arm)
    export_fbx(arm, out)
    summary = {
        'input': inp, 'output': out,
        'bone_count': len(arm.data.bones),
        'is_quadruped': mapping.get('is_quadruped'),
        'mapping': mapping,
        'probes': {k: list(v) if isinstance(v, (list, tuple)) else v
                   for k, v in probes.items()},
        'actions': sorted([a.name for a in bpy.data.actions]),
        'sword': {'hand_bone': hand_name, 'holder_bone': 'bone_sword',
                  'handle_rest': [round(v, 4) for v in handle_H] if handle_H is not None else None},
        'smoothness': smooth,
    }
    print("[R4_SUMMARY] " + json.dumps(summary))
    sys.stdout.flush()
    # Blender can segfault while shutting down after an export; exit
    # cleanly here now that everything is written and flushed.
    os._exit(0)
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except SystemExit:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[R4] FAILED: %s" % e)
        raise SystemExit(2)
