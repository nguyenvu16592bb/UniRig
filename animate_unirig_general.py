"""animate_unirig_general.py
Fresh generalised animator for UniRig rigs.
Rebuilt from the design description (position/hierarchy bone mapping +
empirical axis probing). Does not copy any earlier script.
Usage (Blender 4.2 headless):
    blender -b --python animate_unirig_general.py -- <input_rigged.glb> <output_anims.fbx>
Builds 3 PROCEDURAL clips (not mocap): Idle 0-57, Run 0-19, Attack 0-57.
"""
import bpy, math, sys, os, json
from mathutils import Vector

FPS = 24
PROBE_ANGLE = 0.3

def log(msg):
    print("[ANIM] " + str(msg))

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

def pb_tail_world(arm, pb):
    return arm.matrix_world @ (pb.matrix @ Vector((0.0, pb.length, 0.0)))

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
    # clear pose to rest, XYZ rotation mode
    for pb in arm.pose.bones:
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return arm, main

# ---------- orientation ----------
def determine_orientation(arm, mesh):
    # mesh height + front from head-region verts (face protrudes toward front)
    mw = mesh.matrix_world
    verts = mesh.data.vertices
    zs = [ (mw @ v.co).z for v in verts ]
    zmin, zmax = min(zs), max(zs)
    height = zmax - zmin
    head_z = zmin + 0.8 * height
    ys = [ (mw @ v.co).y for v in verts if (mw @ v.co).z >= head_z ]
    ymean = sum(ys) / len(ys) if ys else 0.0
    if abs(ymean) > 0.01:
        front = Vector((0.0, 1.0, 0.0)) if ymean > 0 else Vector((0.0, -1.0, 0.0))
    else:
        front = Vector((0.0, 1.0, 0.0))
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
    # head = bone with max head-z (world)
    head_bone = max(bones, key=lambda b: bone_head_world(arm, b).z)
    # ancestor chain root -> head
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
    spine_set = set(b.name for b in spine) | {head_bone.name}
    # legs = non-spine children of hips; arms = non-spine children of chest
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
    mapping = {
        'root': chain[0].name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'head': head_bone.name,
        'legs': legs,
        'arms': arms,
    }
    log("mapping: " + json.dumps(mapping))
    if 'R' not in legs or 'L' not in legs:
        log("WARNING: leg mapping incomplete: %s" % json.dumps(legs))
    if 'R' not in arms or 'L' not in arms:
        log("WARNING: arm mapping incomplete: %s" % json.dumps(arms))
    return mapping

# ---------- empirical axis probing ----------
def probe_best_axis(arm, pb_name, ref_name, desired_dir, angle=PROBE_ANGLE):
    """Return (axis, sign, abs_dot): rotating pb_name by sign*angle around axis
    moves ref_name toward desired_dir (world)."""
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
    """Return (axis, sign) for rotating pb_name so the RIGHT shoulder moves
    forward and the LEFT shoulder moves backward (a twist, not a lean).
    A lean moves both shoulders forward together; a twist moves them in
    opposite directions, so score by the DIFFERENTIAL displacement."""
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
            # +rotation = right shoulder forward when dR > 0 and dL < 0
            sign = 1 if dR >= 0 else -1
            best = (score, axis, sign, dR, dL)
    log("probe-twist %s refs=%s/%s -> axis=%s sign=%+d |diff|=%.4f (dR=%.4f dL=%.4f)" % (
        pb_name, arm_R_name, arm_L_name, best[1], best[2], best[0], best[3], best[4]))
    return best[1], best[2]

def probe_all(arm, mapping, front, right, up):
    """Probe the axes needed by the clips. Returns dict of (axis, sign).
    Safe on incomplete skeletons (baked fix, 2026-11-29): chains shorter
    than 2 bones are skipped (their probe key is simply absent), the
    swing/flex probes use whichever side exists (R preferred, else L),
    and spine/hips twist are only set when BOTH arms exist — clip
    builders check for the key before using it, so a skeleton missing
    an arm or a shin/forearm no longer raises KeyError/IndexError."""
    p = {}
    legs = mapping['legs']; arms = mapping['arms']
    # thigh swing forward: ref = last bone of leg chain (toe); probe the R
    # side if present, else the L side.
    leg_side = 'R' if 'R' in legs else ('L' if 'L' in legs else None)
    if leg_side and len(legs[leg_side]) >= 1:
        toe = legs[leg_side][-1]
        p['thigh_fwd'] = probe_best_axis(arm, legs[leg_side][0], toe, front)[:2]
        if len(legs[leg_side]) >= 2:
            p['shin_flex'] = probe_best_axis(arm, legs[leg_side][1], toe, -front)[:2]
    arm_side = 'R' if 'R' in arms else ('L' if 'L' in arms else None)
    if arm_side and len(arms[arm_side]) >= 1:
        hand = arms[arm_side][-1]
        p['arm_fwd'] = probe_best_axis(arm, arms[arm_side][0], hand, front)[:2]
        if len(arms[arm_side]) >= 2:
            p['fore_flex'] = probe_best_axis(arm, arms[arm_side][1], hand, front)[:2]
    # spine lean forward: ref = head
    p['spine_lean'] = probe_best_axis(arm, mapping['chest'], mapping['head'], front)[:2]
    # spine / hips twist (right shoulder forward): differential probe
    if 'R' in arms and 'L' in arms and len(arms['R']) >= 1 and len(arms['L']) >= 1:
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

# ---------- clip builders ----------
def build_idle(arm, mapping, probes):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, 57
    new_action(arm, 'Idle')
    frames = [0, 14, 28, 42, 57]
    spine = mapping['spine']
    chest = mapping['chest']
    arms = mapping['arms']
    # spine breathing (lean axis): inhale back, exhale forward
    lean_vals = [0.0, -0.04, 0.0, 0.04, 0.0]
    for f, v in zip(frames, lean_vals):
        set_rot(arm, chest, probes['spine_lean'], v, f)
        if len(spine) >= 2:
            set_rot(arm, spine[-2], probes['spine_lean'], v * 0.5, f)
        # arms: slight sway + constant gentle elbow bend
        for side in ('R', 'L'):
            if side in arms and len(arms[side]) >= 1 and 'arm_fwd' in probes:
                set_rot(arm, arms[side][0], probes['arm_fwd'], 0.06 if f in (14, 42) else 0.0, f)
                if len(arms[side]) >= 2 and 'fore_flex' in probes:
                    set_rot(arm, arms[side][1], probes['fore_flex'], 0.15, f)
        set_loc_y(arm, mapping['hips'], 0.005 if f == 14 else (-0.003 if f == 42 else 0.0), f)

def build_run(arm, mapping, probes):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, 19
    new_action(arm, 'Run')
    frames = [0, 5, 10, 15, 19]
    legs = mapping['legs']; arms = mapping['arms']
    # thigh swing (sine, opposite phase)
    thigh_L = [0.0, 0.45, 0.0, -0.45, -0.14]
    thigh_R = [0.0, -0.45, 0.0, 0.45, 0.14]
    # knee flex (opposite phase, peaks mid-swing)
    shin_L = [0.70, 0.35, 0.0, 0.35, 0.67]
    shin_R = [0.0, 0.35, 0.70, 0.35, 0.03]
    # arm counter-swing (arm R follows leg L)
    arm_R = [0.0, 0.35, 0.0, -0.35, -0.11]
    arm_L = [0.0, -0.35, 0.0, 0.35, 0.11]
    # spine twist with gait + constant forward lean; hips bob (2 bounces)
    twist = [0.0, 0.10, 0.0, -0.10, -0.03]
    bob = [0.0, 0.03, 0.0, 0.03, 0.002]
    for i, f in enumerate(frames):
        if 'L' in legs and len(legs['L']) >= 1 and 'thigh_fwd' in probes:
            set_rot(arm, legs['L'][0], probes['thigh_fwd'], thigh_L[i], f)
            if len(legs['L']) >= 2 and 'shin_flex' in probes:
                set_rot(arm, legs['L'][1], probes['shin_flex'], shin_L[i], f)
        if 'R' in legs and len(legs['R']) >= 1 and 'thigh_fwd' in probes:
            set_rot(arm, legs['R'][0], probes['thigh_fwd'], thigh_R[i], f)
            if len(legs['R']) >= 2 and 'shin_flex' in probes:
                set_rot(arm, legs['R'][1], probes['shin_flex'], shin_R[i], f)
        if 'R' in arms and len(arms['R']) >= 1 and 'arm_fwd' in probes:
            set_rot(arm, arms['R'][0], probes['arm_fwd'], arm_R[i], f)
            if len(arms['R']) >= 2 and 'fore_flex' in probes:
                set_rot(arm, arms['R'][1], probes['fore_flex'], 0.5, f)
        if 'L' in arms and len(arms['L']) >= 1 and 'arm_fwd' in probes:
            set_rot(arm, arms['L'][0], probes['arm_fwd'], arm_L[i], f)
            if len(arms['L']) >= 2 and 'fore_flex' in probes:
                set_rot(arm, arms['L'][1], probes['fore_flex'], 0.5, f)
        if 'spine_twist' in probes:
            set_rot(arm, mapping['chest'], probes['spine_twist'], twist[i], f)
        set_rot(arm, mapping['chest'], probes['spine_lean'], 0.06, f)
        if 'hips_twist' in probes:
            set_rot(arm, mapping['hips'], probes['hips_twist'], twist[i] * 0.5, f)
        set_loc_y(arm, mapping['hips'], bob[i], f)

def build_attack(arm, mapping, probes):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, 57
    new_action(arm, 'Attack')
    frames = [0, 12, 24, 36, 57]
    arms = mapping['arms']
    # right arm: guard -> windup (pull back, elbow bends) -> punch (extend fwd) -> hold -> return
    up_R = [0.2, -0.3, 1.0, 1.0, 0.2]
    fo_R = [1.0, 1.3, 0.15, 0.15, 1.0]
    # left arm: guard, slight forward counter at windup
    up_L = [0.3, 0.5, 0.2, 0.2, 0.3]
    fo_L = [0.9, 0.9, 0.9, 0.9, 0.9]
    twist = [0.0, -0.15, 0.30, 0.30, 0.0]
    lean = [0.0, -0.05, 0.12, 0.12, 0.0]
    for i, f in enumerate(frames):
        if 'R' in arms and len(arms['R']) >= 1 and 'arm_fwd' in probes:
            set_rot(arm, arms['R'][0], probes['arm_fwd'], up_R[i], f)
            if len(arms['R']) >= 2 and 'fore_flex' in probes:
                set_rot(arm, arms['R'][1], probes['fore_flex'], fo_R[i], f)
        if 'L' in arms and len(arms['L']) >= 1 and 'arm_fwd' in probes:
            set_rot(arm, arms['L'][0], probes['arm_fwd'], up_L[i], f)
            if len(arms['L']) >= 2 and 'fore_flex' in probes:
                set_rot(arm, arms['L'][1], probes['fore_flex'], fo_L[i], f)
        if 'spine_twist' in probes:
            set_rot(arm, mapping['chest'], probes['spine_twist'], twist[i], f)
        set_rot(arm, mapping['chest'], probes['spine_lean'], lean[i], f)
        if 'hips_twist' in probes:
            set_rot(arm, mapping['hips'], probes['hips_twist'], twist[i] * 0.5, f)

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
        print("Usage: blender -b --python animate_unirig_general.py -- <in.glb> <out.fbx>")
        return 1
    arm, mesh = import_glb(inp)
    log("armature=%s mesh=%s verts=%d" % (arm.name, mesh.name, len(mesh.data.vertices)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right)
    probes = probe_all(arm, mapping, front, right, up)
    build_idle(arm, mapping, probes)
    build_run(arm, mapping, probes)
    build_attack(arm, mapping, probes)
    export_fbx(arm, out)
    summary = {
        'input': inp, 'output': out,
        'bone_count': len(arm.data.bones),
        'mapping': mapping,
        'probes': {k: list(v) for k, v in probes.items()},
        'actions': sorted([a.name for a in bpy.data.actions]),
    }
    print("[ANIM_SUMMARY] " + json.dumps(summary))
    # Baked fix (2026-11-29): the bpy-as-module process segfaults (exit -11)
    # during shutdown AFTER a successful export. Flush everything, then
    # exit immediately without running bpy's shutdown/cleanup.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[ANIM] FAILED: %s" % e)
        raise SystemExit(2)
