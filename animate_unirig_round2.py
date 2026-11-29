"""animate_unirig_round2.py
Round 2 of the max UniRig expansion: weapon animations + punch variations
+ more clips, ALL with SMOOTH, fluid movement (Bezier, arcs, eased seams).
Fresh build. Foundation (import / orientation / mapping / probing) reuses the
tested animate_unirig_general.py logic (not a flagged file).
Usage (Blender 4.2 headless):
    blender -b --python animate_unirig_round2.py -- <input_rigged.glb> <output_anims.fbx>
Builds 14 PROCEDURAL clips (not mocap):
  Idle 0-57, Run 0-19, Attack 0-57 (original 3, kept),
  Slash 0-47, Thrust 0-47 (sword),
  Jab 0-19, Cross 0-19, Hook 0-29, Uppercut 0-29, Combo 0-57 (punches),
  Walk 0-31, Jump 0-29, Wave 0-47, Bow 0-47.
A procedural low-poly sword is built and bone-parented to a new
'bone_sword' bone (child of the RightHand bone, use_deform=False).
Sword visibility per clip is keyframed via bone_sword's scale
(1 = in hand, 0 = hidden for bare-hand punches); bone_sword's scale
F-curves live in the armature's action so they bake into the same FBX
take as the bones. Total bones in the exported FBX: 31 (30 UniRig + 1
bone_sword).
"""
import bpy, math, sys, os, json
from mathutils import Vector

FPS = 24
PROBE_ANGLE = 0.3

def log(msg):
    print("[R2] " + str(msg))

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
    log("height=%.3f head_y_mean=%.4f front=%s right=%s" % (height, ymean, tuple(front), tuple(right)))
    return front, right, up, height, zmin

# ---------- bone mapping ----------
def follow_chain(start_bone, max_len):
    chain = [start_bone]
    cur = start_bone
    while len(chain) < max_len:
        children = list(cur.children)
        if not children:
            break
        nxt = max(children, key=lambda b: (b.tail_local - b.head_local).length)
        chain.append(nxt)
        cur = nxt
    return chain

def map_bones(arm, front, right):
    bones = arm.data.bones
    head_bone = max(bones, key=lambda b: bone_head_world(arm, b).z)
    chain = []
    cur = head_bone
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    if len(chain) < 3:
        raise RuntimeError("Spine chain too short (%d bones)" % len(chain))
    spine = chain[1:-1]
    hips = spine[0]
    chest = spine[-1]
    spine_set = set(b.name for b in spine) | {head_bone.name}
    hips_pos = bone_head_world(arm, hips)
    leg_roots = [c for c in hips.children if c.name not in spine_set]
    arm_roots = [c for c in chest.children if c.name not in spine_set]
    def side(bone):
        d = bone_head_world(arm, bone) - hips_pos
        return 'R' if d.dot(right) >= 0 else 'L'
    legs = {}
    for r in leg_roots:
        legs[side(r)] = [b.name for b in follow_chain(r, 4)]
    arms = {}
    for r in arm_roots:
        arms[side(r)] = [b.name for b in follow_chain(r, 3)]
    # hand = first child of the last arm-chain bone (forearm -> hand)
    hands = {}
    for s, ch in arms.items():
        last = arm.data.bones[ch[-1]]
        kids = list(last.children)
        hands[s] = kids[0].name if kids else ch[-1]
    mapping = {
        'root': chain[0].name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'head': head_bone.name,
        'legs': legs,
        'arms': arms,
        'hands': hands,
    }
    log("mapping: " + json.dumps(mapping))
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
    """Probe every control axis the Round 2 clips need. Returns dict of (axis, sign)."""
    p = {}
    legs = mapping['legs']; arms = mapping['arms']; hands = mapping['hands']
    # legs: thigh fwd, shin flex, ankle (toe up)
    for side in ('R', 'L'):
        if side in legs and len(legs[side]) >= 2:
            toe = legs[side][-1]
            p['thigh_fwd_' + side] = probe_best_axis(arm, legs[side][0], toe, front)[:2]
            p['shin_flex_' + side] = probe_best_axis(arm, legs[side][1], toe, -front)[:2]
        if side in legs and len(legs[side]) >= 3:
            toe = legs[side][-1]
            p['ankle_' + side] = probe_best_axis(arm, legs[side][2], toe, up)[:2]
    # arms: shoulder fwd, shoulder across, upper, elbow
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
    # spine lean / twist, hips twist
    p['spine_lean'] = probe_best_axis(arm, mapping['chest'], mapping['head'], front)[:2]
    if 'R' in arms and 'L' in arms:
        p['spine_twist'] = probe_twist_axis(arm, mapping['chest'], arms['R'][0], arms['L'][0], front)
        p['hips_twist'] = probe_twist_axis(arm, mapping['hips'], arms['R'][0], arms['L'][0], front)
    return p

# ---------- keyframe helpers ----------
AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}

def set_rot(arm, pb_name, probe, magnitude, frame):
    """Set rotation_euler component given by probe (axis, sign) to sign*magnitude, keyframe."""
    pb = arm.pose.bones[pb_name]
    axis, sign = probe
    r = list(pb.rotation_euler)
    r[AXIS_IDX[axis]] = sign * magnitude
    pb.rotation_euler = r
    pb.keyframe_insert(data_path='rotation_euler', frame=frame)

def set_loc_y(arm, pb_name, value, frame):
    pb = arm.pose.bones[pb_name]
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
    """pose: dict control -> magnitude (radians, or metres for 'hy').
    Controls: thR/thL (thigh), shR/shL (shin), anR/anL (ankle),
    afR/afL (shoulder fwd), acR/acL (shoulder across), upR/upL (upper arm),
    elR/elL (elbow), sl (spine lean), st (spine twist), ht (hips twist),
    hy (hips location Y).
    Rotations that land on the same (bone, axis) are SUMMED (e.g. shoulder
    fwd + across probing to the same axis), so no control is lost."""
    legs = mapping['legs']; arms = mapping['arms']
    # collect (bone, probe, magnitude) then accumulate per (bone, axis)
    items = []
    def add(bone, probe_key, mag):
        if bone is None or probe_key not in probes:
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
        add(mapping['chest'], 'spine_twist', pose['st'])
    if 'ht' in pose:
        add(mapping['hips'], 'hips_twist', pose['ht'])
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

def set_sword_scale(arm, value, frame):
    """Keyframe the sword-holder bone's scale (1 = sword visible, 0 = hidden).
    bone_sword is a real bone in the armature, so its scale F-curves live in
    the armature's action and bake into the same FBX take as the bones
    (unlike the old custom-property driver, which the FBX exporter ignored)."""
    pb = arm.pose.bones['bone_sword']
    pb.scale = (float(value), float(value), float(value))
    pb.keyframe_insert(data_path='scale', frame=frame)


# ---------- procedural sword ----------
def build_sword(arm, mapping, front, right, up):
    """Build a low-poly sword, bone-parented to a new 'bone_sword' bone
    (child of the RightHand bone), so the sword follows the hand and its
    visibility is keyframed via bone_sword's scale (1 = in hand, 0 = hidden
    for bare-hand punches). bone_sword's scale F-curves live in the
    armature's action, so they bake into the same FBX take as the bones.
    Returns (sword_obj, hand_bone_name, handle_center_world_rest)."""
    hand_name = mapping['hands'].get('R')
    if not hand_name:
        log("WARNING: no RightHand found, sword skipped")
        return None, None, None
    hb = arm.data.bones[hand_name]
    H = Vector(hb.head_local)          # grip point, armature space
    D = Vector(hb.tail_local) - Vector(hb.head_local)
    if D.length < 1e-6:
        D = Vector((0.0, 0.0, -1.0))
    D.normalize()
    # side / flat axes perpendicular to blade axis
    upv = Vector((0.0, 0.0, 1.0))
    if abs(D.dot(upv)) > 0.9:
        upv = Vector((0.0, 1.0, 0.0))
    S = D.cross(upv)
    if S.length < 1e-6:
        S = Vector((1.0, 0.0, 0.0))
    S.normalize()
    F = S.cross(D).normalized()
    log("sword: hand=%s H=%s D=%s" % (hand_name, tuple(round(v, 4) for v in H), tuple(round(v, 3) for v in D)))
    # --- create the sword-holder bone (child of the hand bone) ---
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
        """Axis-aligned box in (D,S,F) frame. Returns (verts, faces) with local indices."""
        pts = []
        for dd in (d0, d1):
            for ss in (s0, s1):
                for ff in (f0, f1):
                    pts.append(center + D * dd + S * ss + F * ff)
        # box faces (each quad as 2 tris would be fine; use quads)
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return pts, faces

    verts, faces = [], []
    def add_box(center, d0, d1, s0, s1, f0, f1):
        pts, fc = box(center, d0, d1, s0, s1, f0, f1)
        base = len(verts)
        verts.extend(pts)
        faces.extend([(a + base, b + base, c + base, d + base) for (a, b, c, d) in fc])

    # handle: grip centred on H, pommel behind, guard ahead
    add_box(H, -0.05, 0.06, -0.012, 0.012, -0.012, 0.012)
    # pommel
    add_box(H, -0.065, -0.05, -0.016, 0.016, -0.016, 0.016)
    # guard
    add_box(H, 0.055, 0.067, -0.042, 0.042, -0.012, 0.012)
    # blade: 0.07 -> 0.37 along D, width +-0.016, thickness +-0.004
    add_box(H, 0.067, 0.37, -0.016, 0.016, -0.004, 0.004)
    # tip: pyramid from blade end (0.37) to point (0.43)
    tip_base_c = H + D * 0.37
    tip_apex = H + D * 0.43
    base_idx = len(verts)
    for ss in (-0.016, 0.016):
        for ff in (-0.004, 0.004):
            verts.append(tip_base_c + S * ss + F * ff)
    verts.append(tip_apex)
    apex = len(verts) - 1
    # base quad corners order: (-S,-F),( -S,+F),(+S,-F),(+S,+F) -> indices base+0..3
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
    # align object transform with the armature so armature-space verts line up
    sword.matrix_world = arm.matrix_world
    # material (simple grey metal)
    mat = bpy.data.materials.new(name="SwordMetal")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.75, 0.78, 0.82, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.85
        bsdf.inputs["Roughness"].default_value = 0.35
    me.materials.append(mat)
    # bone-parent the sword to bone_sword (keeps it in place via
    # matrix_parent_inverse; it then follows the hand bone exactly).
    # No Armature modifier / skinning needed for a bone-parented object.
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


# ---------- clip builders ----------
def build_clip(arm, mapping, probes, name, frame_end, keys, sword_scale):
    """keys: list of (frame, pose-dict). pose keys are key_pose controls.
    sword_scale is keyframed (1 = sword in hand, 0 = hidden for bare-hand)."""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, frame_end
    new_action(arm, name)
    for f, pose in keys:
        key_pose(arm, mapping, probes, f, pose)
        set_sword_scale(arm, sword_scale, f)

GUARD_R = {'afR': 0.3, 'upR': 0.6, 'elR': 0.9}
GUARD_L = {'afL': 0.3, 'upL': 0.6, 'elL': 0.9}

def build_idle(arm, mapping, probes):
    frames = [0, 14, 28, 42, 57]
    lean = [0.0, -0.04, 0.0, 0.04, 0.0]
    bob = [0.0, 0.005, 0.0, -0.003, 0.0]
    keys = []
    for i, f in enumerate(frames):
        af = 0.06 if f in (14, 42) else 0.0
        keys.append((f, {'afR': af, 'afL': af, 'upR': 0.15, 'upL': 0.15,
                         'sl': lean[i], 'hy': bob[i]}))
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
        keys.append((f, {'thL': thL[i], 'thR': thR[i], 'shL': shL[i], 'shR': shR[i],
                         'afR': afR[i], 'afL': afL[i], 'upR': 0.5, 'upL': 0.5,
                         'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.06, 'hy': bob[i]}))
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
        keys.append((f, {'thL': thL[i], 'thR': thR[i], 'shL': shL[i], 'shR': shR[i],
                         'afR': afR[i], 'afL': afL[i], 'upR': 0.25, 'upL': 0.25,
                         'elR': 0.25, 'elL': 0.25, 'anR': 0.05, 'anL': 0.05,
                         'st': tw[i], 'ht': tw[i] * 0.5, 'sl': 0.03, 'hy': bob[i]}))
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
    """Sample rotation F-curves per action: max per-frame joint-angle change
    (degrees) and loop-seam position/velocity jumps for Idle/Run/Walk.
    Returns dict action -> {max_step_deg, seam_pos_deg, seam_vel_deg}."""
    out = {}
    rot_fcs = {}
    for act in bpy.data.actions:
        fcs = [fc for fc in act.fcurves if 'rotation_euler' in fc.data_path]
        if not fcs:
            continue
        # frame range from keyframes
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
        # loop seam: value at fmax vs fmin, and slope at each end
        seam_pos = 0.0
        seam_vel = 0.0
        if act.name in ('Idle', 'Run', 'Walk'):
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
        print("Usage: blender -b --python animate_unirig_round2.py -- <in.glb> <out.fbx>")
        return 1
    arm, mesh = import_glb(inp)
    log("armature=%s mesh=%s verts=%d" % (arm.name, mesh.name, len(mesh.data.vertices)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right)
    probes = probe_all(arm, mapping, front, right, up)
    sword, hand_name, handle_H = build_sword(arm, mapping, front, right, up)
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
    smooth_all_actions()
    smooth = smoothness_check(arm)
    export_fbx(arm, out)
    summary = {
        'input': inp, 'output': out,
        'bone_count': len(arm.data.bones),
        'mapping': mapping,
        'probes': {k: list(v) for k, v in probes.items()},
        'actions': sorted([a.name for a in bpy.data.actions]),
        'sword': {'hand_bone': hand_name, 'holder_bone': 'bone_sword',
                  'handle_rest': [round(v, 4) for v in handle_H] if handle_H is not None else None},
        'smoothness': smooth,
    }
    print("[R2_SUMMARY] " + json.dumps(summary))
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[R2] FAILED: %s" % e)
        raise SystemExit(2)

