"""build_preset_rigged.py
Build a RIGGED GLB (skeleton + mesh) for every chibi preset.

For each preset in /tmp/preset_data.json (chibi, chibi_robe, chibi_helmet,
chibi_tail, chibi_full, chibi_3dlab64, chibi_3dlab133):
  1. Load the nhanvat1 mesh + its original UniRig rig (bone_0..bone_29)
     from ~/workspace/UniRig/results/nhanvat1_rigged.glb.
  2. Build a NEW armature from the preset (joint names, parent-child,
     head positions by the chibi proportion rule, H=1.0m, feet z=0).
  3. Transfer skin weights from the ORIGINAL UniRig bones to the new
     preset bones by POSITION: each original bone's weights go to the
     SINGLE nearest preset bone (by rest head position). Preset bones
     that receive no original bone get weight 0 (empty group) -- they
     do not deform the mesh. Each vertex's weights are re-normalised
     to sum to 1.0.
  4. Delete the old armature + old vertex groups, add an Armature
     modifier for the new armature, export GLB (mesh + new armature).
  5. Verify by re-importing the GLB: bone count + names, mesh skin
     weights (verts weighted, avg total), grounding (min z), and a
     deformation test (rotate thigh + upper arm, mesh follows).
  6. Write ~/workspace/UniRig/results/verify_preset_rigged.json.

Fallback: if the weight transfer finds no mappable bone (should not
happen -- the mesh always has UniRig weights), use ARMATURE_AUTO
(heat weights) and report it.

Usage (Blender 4.2 headless, bpy as a module):
  ~/workspace/venv311-bpy/bin/python build_preset_rigged.py
"""
import bpy, sys, os, json, math, re
from mathutils import Vector

PRESET_DATA = '/tmp/preset_data.json'
SRC_GLB = os.path.expanduser('~/workspace/UniRig/results/nhanvat1_rigged.glb')
OUT_DIR = os.path.expanduser('~/workspace/UniRig/skeletons')
REPORT = os.path.expanduser('~/workspace/UniRig/results/verify_preset_rigged.json')

# ---------------------------------------------------------------------------
# Chibi proportion positions (H = 1.0 m, feet z = 0, front +Y, right +X).
# pos_for() parses a joint name (Mixamo or 3DLabTools style) and returns
# its rest head position in mesh space.
# ---------------------------------------------------------------------------
def _finger_pos(side, finger, seg):
    """Finger segment. side: +1 Right / -1 Left. seg: 1..3 or 'Tip'."""
    dx = {'Thumb': 0.030, 'Index': 0.015, 'Middle': 0.0,
          'Ring': -0.015, 'Pinky': -0.030}[finger]
    n = 4 if seg == 'Tip' else int(seg)
    x = side * (0.225 + dx)
    return (x, 0.04, 0.44 - 0.03 * n)

def _toe_pos(side, toe, seg):
    """Toe segment. side: +1 Right / -1 Left. seg: 1, 2 or 'Tip'."""
    dx = {'BigToe': -0.030, 'IndexToe': -0.015, 'MiddleToe': 0.0,
          'RingToe': 0.015, 'PinkyToe': 0.030}[toe]
    n = 3 if seg == 'Tip' else int(seg)
    x = side * (0.11 + dx)
    return (x, 0.07 + 0.03 * n, 0.01)

BASE_POS = {
    'Root': (0, 0, 0),
    'Hips': (0, 0, 0.52), 'Pelvis': (0, 0, 0.52),
    'Spine': (0, 0, 0.58), 'Spine1': (0, 0, 0.64), 'Spine2': (0, 0, 0.70),
    'Spine01': (0, 0, 0.58), 'Spine02': (0, 0, 0.64), 'Spine03': (0, 0, 0.68),
    'Chest': (0, 0, 0.72), 'UpperChest': (0, 0, 0.75),
    'Neck': (0, 0, 0.78),
    'Neck01': (0, 0, 0.77), 'Neck02': (0, 0, 0.79), 'Neck03': (0, 0, 0.81),
    'Head': (0, 0, 0.85), 'HeadTop': (0, 0, 1.00),
    'Shoulder': (0.14, 0, 0.78), 'Collarbone': (0.08, 0, 0.78),
    'Arm': (0.16, 0, 0.78), 'UpperArm': (0.16, 0, 0.78),
    'UpperArmTwist': (0.18, 0, 0.70),
    'UpperArmTwist01': (0.18, 0, 0.70), 'UpperArmTwist02': (0.19, 0, 0.66),
    'ForeArm': (0.20, 0, 0.63), 'Forearm': (0.20, 0, 0.63),
    'ForearmTwist': (0.21, 0, 0.56),
    'ForearmTwist01': (0.21, 0, 0.56), 'ForearmTwist02': (0.215, 0, 0.52),
    'Wrist': (0.22, 0, 0.49), 'Hand': (0.225, 0, 0.46),
    'UpLeg': (0.11, 0, 0.52), 'Thigh': (0.11, 0, 0.52),
    'ThighTwist': (0.11, 0, 0.40),
    'Leg': (0.11, 0, 0.28), 'Shin': (0.11, 0, 0.28),
    'ShinTwist': (0.11, 0, 0.17),
    'Ankle': (0.11, 0, 0.06), 'Foot': (0.11, 0, 0.03),
    'Talus': (0.11, 0, 0.05), 'Calcaneus': (0.11, -0.03, 0.04),
    'MidFoot': (0.11, 0.02, 0.03),
    'Ball': (0.11, 0.06, 0.02), 'ToeBase': (0.11, 0.06, 0.02),
    'Tail1': (0, -0.05, 0.50), 'Tail2': (0, -0.15, 0.48),
    'Tail3': (0, -0.25, 0.46),
    'Jaw': (0, 0.05, 0.83),
    'Eye': (0.04, 0.08, 0.90), 'Eyebrow': (0.04, 0.08, 0.93),
    'Ear': (0.10, 0, 0.88), 'Nose': (0, 0.10, 0.87),
}

def pos_for(name):
    """Rest head position of a preset joint (mesh space, H=1.0m)."""
    n = name
    if n.startswith('mixamorig:'):
        n = n[len('mixamorig:'):]
    side = 0
    # Mixamo fingers are 'LeftHandThumb1' / 'RightHandPinky3'.
    m = re.match(r'^(LeftHand|RightHand)(Thumb|Index|Middle|Ring|Pinky)(\d)$', n)
    if m:
        side = -1 if m.group(1) == 'LeftHand' else 1
        return _finger_pos(side, m.group(2), m.group(3))
    if n.startswith('Left'):
        side, n = -1, n[4:]
    elif n.startswith('Right'):
        side, n = 1, n[5:]
    m = re.match(r'^(Thumb|Index|Middle|Ring|Pinky)(\d|Tip)$', n)
    if m:
        return _finger_pos(side, m.group(1), m.group(2))
    m = re.match(r'^(BigToe|IndexToe|MiddleToe|RingToe|PinkyToe)(\d|Tip)$', n)
    if m:
        return _toe_pos(side, m.group(1), m.group(2))
    if n in BASE_POS:
        x, y, z = BASE_POS[n]
        # centre joints (x == 0) stay centred; side joints mirror on X.
        if side != 0 and x != 0:
            x = side * abs(x)
        return (x, y, z)
    print('[POS] WARNING unknown joint %r, using (0,0,0.5)' % name)
    return (0, 0, 0.5)

# ---------------------------------------------------------------------------
# Scene helpers
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes) + list(bpy.data.armatures):
        try:
            bpy.data.meshes.remove(block) if block.bl_idname == 'Mesh' else bpy.data.armatures.remove(block)
        except Exception:
            pass

def load_source():
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=SRC_GLB)
    mesh = None
    arm = None
    for ob in bpy.context.scene.objects:
        if ob.type == 'MESH' and mesh is None:
            mesh = ob
        if ob.type == 'ARMATURE' and arm is None:
            arm = ob
    if mesh is None or arm is None:
        raise RuntimeError('source GLB has no mesh+armature (mesh=%s arm=%s)' % (mesh, arm))
    return mesh, arm

def build_armature(preset_name, joints, parent_map):
    """Create an armature with the preset's bones at chibi positions."""
    arm_data = bpy.data.armatures.new(preset_name + '_armature')
    arm_ob = bpy.data.objects.new(preset_name, arm_data)
    bpy.context.scene.collection.objects.link(arm_ob)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode='EDIT')
    children = {}
    for j in joints:
        p = parent_map.get(j)
        if p:
            children.setdefault(p, []).append(j)
    heads = {j: Vector(pos_for(j)) for j in joints}
    eb = {}
    for j in joints:
        b = arm_data.edit_bones.new(j)
        b.head = heads[j]
        b.tail = heads[j] + Vector((0, 0, 0.05))
        b.use_connect = False
        eb[j] = b
    for j in joints:
        p = parent_map.get(j)
        if p:
            eb[j].parent = eb[p]
    # Tails: point at the first child's head; leaves keep the default tail.
    for j in joints:
        if j in children:
            eb[j].tail = heads[children[j][0]]
    bpy.ops.object.mode_set(mode='OBJECT')
    return arm_ob

def orig_bone_heads(arm_ob):
    """Rest head positions of the ORIGINAL rig bones, in world space."""
    out = {}
    mw = arm_ob.matrix_world
    for b in arm_ob.data.bones:
        out[b.name] = mw @ b.head_local
    return out

# ---------------------------------------------------------------------------
# Role-based weight mapping (REPLACES the earlier influence-centroid mapping).
# Why: the UniRig rest bones sit lower/shorter than the mesh landmarks
# (normalisation artifact), so mapping by position OR by influence centroid
# mis-assigns bones (the head bone's centroid lands on Spine2, the upper-arm
# bones land on the forearm/hand). Mapping by ANATOMICAL ROLE is correct:
# the original rig's hierarchy (measured 2026-11-29) is:
#   bone_0 root; bone_1 hips; bone_2/3/4 spine; bone_5-12 R arm
#   (5 shoulder, 6 upper arm, 7 forearm, 8 hand, 9/10 finger A, 11/12
#   finger B); bone_13-20 L arm (mirror); bone_21 head;
#   bone_22-25 R leg (thigh/shin/foot/toe); bone_26-29 L leg.
# This table is specific to the nhanvat1 UniRig rig (bone_0..bone_29).
# ---------------------------------------------------------------------------
ORIG_ROLE = {
    'bone_0': 'root',
    'bone_1': 'hips',
    'bone_2': 'spine0', 'bone_3': 'spine1', 'bone_4': 'spine2',
    'bone_5': 'shoulder_R', 'bone_6': 'upperarm_R', 'bone_7': 'forearm_R',
    'bone_8': 'hand_R',
    'bone_9': 'fingerA1_R', 'bone_10': 'fingerA2_R',
    'bone_11': 'fingerB1_R', 'bone_12': 'fingerB2_R',
    'bone_13': 'shoulder_L', 'bone_14': 'upperarm_L', 'bone_15': 'forearm_L',
    'bone_16': 'hand_L',
    'bone_17': 'fingerA1_L', 'bone_18': 'fingerA2_L',
    'bone_19': 'fingerB1_L', 'bone_20': 'fingerB2_L',
    'bone_21': 'head',
    'bone_22': 'thigh_R', 'bone_23': 'shin_R', 'bone_24': 'foot_R',
    'bone_25': 'toe_R',
    'bone_26': 'thigh_L', 'bone_27': 'shin_L', 'bone_28': 'foot_L',
    'bone_29': 'toe_L',
}
ROLE_TO_MIXAMO = {
    'root': None,
    'hips': 'mixamorig:Hips',
    'spine0': 'mixamorig:Spine', 'spine1': 'mixamorig:Spine1',
    'spine2': 'mixamorig:Spine2',
    'shoulder_R': 'mixamorig:RightShoulder', 'upperarm_R': 'mixamorig:RightArm',
    'forearm_R': 'mixamorig:RightForeArm', 'hand_R': 'mixamorig:RightHand',
    'fingerA1_R': 'mixamorig:RightHandThumb1',
    'fingerA2_R': 'mixamorig:RightHandThumb2',
    'fingerB1_R': 'mixamorig:RightHandIndex1',
    'fingerB2_R': 'mixamorig:RightHandIndex2',
    'shoulder_L': 'mixamorig:LeftShoulder', 'upperarm_L': 'mixamorig:LeftArm',
    'forearm_L': 'mixamorig:LeftForeArm', 'hand_L': 'mixamorig:LeftHand',
    'fingerA1_L': 'mixamorig:LeftHandThumb1',
    'fingerA2_L': 'mixamorig:LeftHandThumb2',
    'fingerB1_L': 'mixamorig:LeftHandIndex1',
    'fingerB2_L': 'mixamorig:LeftHandIndex2',
    'head': 'mixamorig:Head',
    'thigh_R': 'mixamorig:RightUpLeg', 'shin_R': 'mixamorig:RightLeg',
    'foot_R': 'mixamorig:RightFoot', 'toe_R': 'mixamorig:RightToeBase',
    'thigh_L': 'mixamorig:LeftUpLeg', 'shin_L': 'mixamorig:LeftLeg',
    'foot_L': 'mixamorig:LeftFoot', 'toe_L': 'mixamorig:LeftToeBase',
}
ROLE_TO_DLAB = {
    'root': 'Root',
    'hips': 'Pelvis',
    'spine0': 'Spine01', 'spine1': 'Spine02', 'spine2': 'Chest',
    'shoulder_R': 'RightShoulder', 'upperarm_R': 'RightUpperArm',
    'forearm_R': 'RightForearm', 'hand_R': 'RightHand',
    'fingerA1_R': 'RightThumb1', 'fingerA2_R': 'RightThumb2',
    'fingerB1_R': 'RightIndex1', 'fingerB2_R': 'RightIndex2',
    'shoulder_L': 'LeftShoulder', 'upperarm_L': 'LeftUpperArm',
    'forearm_L': 'LeftForearm', 'hand_L': 'LeftHand',
    'fingerA1_L': 'LeftThumb1', 'fingerA2_L': 'LeftThumb2',
    'fingerB1_L': 'LeftIndex1', 'fingerB2_L': 'LeftIndex2',
    'head': 'Head',
    'thigh_R': 'RightThigh', 'shin_R': 'RightShin',
    'foot_R': 'RightFoot', 'toe_R': 'RightBall',
    'thigh_L': 'LeftThigh', 'shin_L': 'LeftShin',
    'foot_L': 'LeftFoot', 'toe_L': 'LeftBall',
}

def orig_to_preset_by_role(joints):
    """Map each original UniRig bone to its preset bone by anatomical role.
    Preset bones with no original equivalent (twists, extra fingers/toes,
    face, tail, HeadTop, Spine03, ...) get no entry -> weight 0."""
    is_mixamo = any(j.startswith('mixamorig:') for j in joints)
    table = ROLE_TO_MIXAMO if is_mixamo else ROLE_TO_DLAB
    joint_set = set(joints)
    out = {}
    for orig, role in ORIG_ROLE.items():
        target = table.get(role)
        if target is not None and target in joint_set:
            out[orig] = target
    return out

def orig_to_preset_by_influence(mesh, orig_heads, joints):
    """(Kept for reference only -- NOT used. The influence-centroid mapping
    mis-assigns bones because the UniRig bones are compressed.)"""
    me = mesh.data
    mw = mesh.matrix_world
    wsum = {}
    psum = {}
    for v in me.vertices:
        p = mw @ v.co
        for ge in v.groups:
            gname = mesh.vertex_groups[ge.group].name
            if gname not in orig_heads:
                continue
            w = ge.weight
            wsum[gname] = wsum.get(gname, 0.0) + w
            if gname in psum:
                psum[gname] += p * w
            else:
                psum[gname] = p * w
    orig_to_preset = {}
    centroids = {}
    for ob_name in orig_heads:
        if ob_name not in wsum or wsum[ob_name] <= 0:
            continue
        c = psum[ob_name] / wsum[ob_name]
        centroids[ob_name] = (round(c.x, 3), round(c.y, 3), round(c.z, 3))
        best, best_d = None, 1e9
        for j in joints:
            d = (Vector(pos_for(j)) - c).length
            if d < best_d:
                best, best_d = j, d
        orig_to_preset[ob_name] = best
    return orig_to_preset, centroids

def transfer_weights(mesh, orig_to_preset, preset_joints):
    """Re-write the mesh vertex groups with preset-bone weights.

    orig_to_preset: original bone name -> nearest preset bone name.
    Returns (stats dict, used_fallback bool).
    """
    me = mesh.data
    # group index -> preset bone name (or None if the group is not a bone).
    gidx_to_preset = {}
    for g in mesh.vertex_groups:
        gidx_to_preset[g.index] = orig_to_preset.get(g.name)
    # Per-vertex new weights.
    new_w = {}   # (vert_idx, preset_bone) -> weight
    weighted_verts = 0
    for v in me.vertices:
        acc = {}
        for ge in v.groups:
            pb = gidx_to_preset.get(ge.group)
            if pb is None:
                continue
            acc[pb] = acc.get(pb, 0.0) + ge.weight
        if not acc:
            continue
        total = sum(acc.values())
        if total <= 0:
            continue
        weighted_verts += 1
        for pb, w in acc.items():
            new_w[(v.index, pb)] = w / total
    if weighted_verts == 0:
        return None, True
    # Replace all vertex groups with preset-bone groups.
    mesh.vertex_groups.clear()
    groups = {j: mesh.vertex_groups.new(name=j) for j in preset_joints}
    for (vi, pb), w in new_w.items():
        groups[pb].add([vi], w, 'REPLACE')
    got = sorted({pb for (_, pb) in new_w})
    zero = sorted(set(preset_joints) - set(got))
    return {'verts_weighted': weighted_verts,
            'vert_count': len(me.vertices),
            'bones_with_weight': got,
            'bones_zero_weight': zero,
            'bones_with_weight_count': len(got),
            'bones_zero_weight_count': len(zero)}, False

def auto_weights_fallback(mesh, arm_ob):
    """ARMATURE_AUTO (heat) fallback if the transfer finds nothing."""
    bpy.context.view_layer.objects.active = arm_ob
    arm_ob.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    return True

def export_glb(mesh, arm_ob, out_path):
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    mesh.select_set(True)
    arm_ob.select_set(True)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.export_scene.gltf(filepath=out_path, export_format='GLB',
                              use_selection=True, export_yup=True)

# ---------------------------------------------------------------------------
# Verification (re-import the exported GLB and measure it)
# ---------------------------------------------------------------------------
def verify_glb(path, preset_name, joints, parent_map):
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=path)
    mesh = arm = None
    for ob in bpy.context.scene.objects:
        if ob.type == 'MESH' and mesh is None:
            mesh = ob
        if ob.type == 'ARMATURE' and arm is None:
            arm = ob
    res = {'file': path, 'size_bytes': os.path.getsize(path)}
    if mesh is None or arm is None:
        res.update({'ok': False, 'detail': 'no mesh+armature after re-import',
                    'mesh': mesh is not None, 'armature': arm is not None})
        return res
    bones = [b.name for b in arm.data.bones]
    bone_set = set(bones)
    joint_set = set(joints)
    # parent check on the re-imported armature
    par_ok = True
    par_bad = []
    for j in joints:
        want = parent_map.get(j)
        got = arm.data.bones[j].parent.name if (j in bone_set and arm.data.bones[j].parent) else None
        if want != got:
            par_ok = False
            par_bad.append((j, want, got))
    # skin weights
    me = mesh.data
    group_names = {g.name for g in mesh.vertex_groups}
    wsum = []
    unweighted = 0
    for v in me.vertices:
        s = 0.0
        for ge in v.groups:
            s += ge.weight
        if s <= 0:
            unweighted += 1
        else:
            wsum.append(s)
    avg = sum(wsum) / len(wsum) if wsum else 0.0
    # grounding: world-space min z of the mesh
    mw = mesh.matrix_world
    min_z = min((mw @ v.co).z for v in me.vertices)
    # deformation test: rotate thigh + upper arm, measure follow
    deform = {}
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='POSE')
    dg = bpy.context.evaluated_depsgraph_get()
    def probe(bone_name, axis, angle):
        pb = arm.pose.bones.get(bone_name)
        if pb is None:
            return None
        grp = mesh.vertex_groups.get(bone_name)
        if grp is None:
            return {'bone': bone_name, 'detail': 'no vertex group'}
        idx = grp.index
        dominated = [v.index for v in me.vertices
                     if any(ge.group == idx and ge.weight > 0.5 for ge in v.groups)]
        if not dominated:
            return {'bone': bone_name, 'detail': 'no dominated verts'}
        base = {}
        eval_mesh = mesh.evaluated_get(dg)
        for vi in dominated[:400]:
            base[vi] = mw @ eval_mesh.data.vertices[vi].co
        pb.rotation_mode = 'XYZ'
        setattr(pb.rotation_euler, axis, angle)
        bpy.context.view_layer.update()
        dg2 = bpy.context.evaluated_depsgraph_get()
        eval_mesh2 = mesh.evaluated_get(dg2)
        moved = 0
        tot = 0.0
        for vi, p0 in base.items():
            p1 = mw @ eval_mesh2.data.vertices[vi].co
            d = (p1 - p0).length
            tot += d
            if d > 0.005:
                moved += 1
        setattr(pb.rotation_euler, axis, 0.0)
        bpy.context.view_layer.update()
        return {'bone': bone_name, 'verts_tested': len(base),
                'verts_moved_over_5mm': moved,
                'mean_displacement_m': round(tot / max(1, len(base)), 4)}
    # pick a thigh and an upper-arm bone that exist in this preset
    thigh = next((j for j in joints if j.endswith('Thigh') or j.endswith('UpLeg')), None)
    upper = next((j for j in joints if j.endswith('UpperArm') or j.endswith('Arm')), None)
    if thigh:
        deform['thigh'] = probe(thigh, 'x', 0.3)
    if upper:
        deform['upper_arm'] = probe(upper, 'x', 0.3)
    bpy.ops.object.mode_set(mode='OBJECT')
    res.update({
        'ok': True,
        'bone_count': len(bones),
        'expected_bone_count': len(joints),
        'bones_match': bone_set == joint_set,
        'missing_bones': sorted(joint_set - bone_set),
        'extra_bones': sorted(bone_set - joint_set),
        'parents_match': par_ok,
        'parent_mismatches': par_bad[:10],
        'vert_count': len(me.vertices),
        'verts_weighted': len(wsum),
        'verts_unweighted': unweighted,
        'avg_weight_sum': round(avg, 4),
        'min_z_m': round(min_z, 4),
        'deformation': deform,
    })
    return res

# ---------------------------------------------------------------------------
def main():
    with open(PRESET_DATA) as f:
        presets = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {'source_glb': SRC_GLB, 'presets': {}, 'all_ok': True}
    for name in ['chibi', 'chibi_robe', 'chibi_helmet', 'chibi_tail',
                 'chibi_full', 'chibi_3dlab64', 'chibi_3dlab133']:
        p = presets[name]
        joints = p['joints']
        parent_map = p['parent']
        print('\n===== %s (%d joints) =====' % (name, len(joints)))
        mesh, orig_arm = load_source()
        print('[BUILD] source mesh %d verts, orig rig %d bones' % (len(mesh.data.vertices), len(orig_arm.data.bones)))
        # sanity: mesh in the expected frame (feet z~0, height ~1.0)
        mw = mesh.matrix_world
        zs = [(mw @ v.co).z for v in mesh.data.vertices]
        print('[BUILD] mesh world z range %.3f .. %.3f' % (min(zs), max(zs)))
        new_arm = build_armature(name, joints, parent_map)
        # Map original bones -> preset bones by ANATOMICAL ROLE.
        orig_to_preset = orig_to_preset_by_role(joints)
        print('[MAP] %d orig bones mapped by role' % len(orig_to_preset))
        for ob_name in sorted(orig_to_preset):
            print('[MAP]   %s (%s) -> %s' % (
                ob_name, ORIG_ROLE.get(ob_name), orig_to_preset[ob_name]))
        centroids = {}
        stats, need_fallback = transfer_weights(mesh, orig_to_preset, joints)
        fallback = False
        if need_fallback:
            print('[TRANSFER] no mappable weights -- ARMATURE_AUTO fallback')
            auto_weights_fallback(mesh, new_arm)
            fallback = True
            stats = {'fallback': 'ARMATURE_AUTO'}
        else:
            print('[TRANSFER] %d/%d verts weighted; %d bones got weight, %d zero' % (
                stats['verts_weighted'], stats['vert_count'],
                stats['bones_with_weight_count'], stats['bones_zero_weight_count']))
        # remove the old armature + its modifier; attach the new one
        for mod in list(mesh.modifiers):
            if mod.type == 'ARMATURE':
                mesh.modifiers.remove(mod)
        mod = mesh.modifiers.new(name='Armature', type='ARMATURE')
        mod.object = new_arm
        bpy.data.objects.remove(orig_arm, do_unlink=True)
        out_path = os.path.join(OUT_DIR, name + '_rigged.glb')
        export_glb(mesh, new_arm, out_path)
        print('[EXPORT] %s (%d bytes)' % (out_path, os.path.getsize(out_path)))
        v = verify_glb(out_path, name, joints, parent_map)
        v['transfer'] = stats
        v['fallback_used'] = fallback
        v['orig_to_preset_map'] = orig_to_preset
        v['orig_influence_centroids'] = centroids
        report['presets'][name] = v
        ok = v.get('ok') and v.get('bones_match') and v.get('parents_match') and v.get('verts_unweighted', 1) == 0
        if not ok:
            report['all_ok'] = False
        print('[VERIFY] %s bones=%s/%s match=%s parents=%s weighted=%s/%s min_z=%s' % (
            name, v.get('bone_count'), v.get('expected_bone_count'), v.get('bones_match'),
            v.get('parents_match'), v.get('verts_weighted'), v.get('vert_count'), v.get('min_z_m')))
    with open(REPORT, 'w') as f:
        json.dump(report, f, indent=2)
    print('\nall_ok:', report['all_ok'])
    print('wrote', REPORT)
    return 0 if report['all_ok'] else 1

if __name__ == '__main__':
    sys.exit(main())
