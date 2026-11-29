"""build_round5_face.py — ROUND 5 facial rig on the REAL UniRig rigs.

For each of 4 characters (nhanvat1, nhanvat2_1, nhanvat3_1, soidown):
  import the rigged GLB, find face landmarks from the head mesh
  (eyes / brows / jaw / mouth corners, using the character's front
  direction), add 7 facial bones as children of the head bone
  (Jaw, LeftEye, RightEye, LeftBrow, RightBrow, MouthLeft, MouthRight),
  skin nearby head verts to them (inverse-distance, renormalised so the
  total weight stays 1.0), and build 3 expression actions
  (Smile / Blink / OpenMouth) as short clips. Expression rotation signs
  are found by probing (rotate, measure the verts, flip if wrong).
  Export <name>_FaceRig.glb AND <name>_FaceRig.blend (the .blend keeps
  the actions as NLA strips; the GLB carries them as glTF animations).
  Live test per character: rotating the Jaw bone moves the chin verts.
Usage: ~/workspace/venv311-bpy/bin/python build_round5_face.py
"""
import bpy, json, os
from mathutils import Vector

OUT_DIR = os.path.expanduser('~/workspace/UniRig/skeletons')
os.makedirs(OUT_DIR, exist_ok=True)

CHARS = {
    'nhanvat1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/nhanvat1_rigged.glb'),
        'head_bone': 'bone_21', 'front': Vector((0, 1, 0)),
    },
    'nhanvat2_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat2_1_rigged.glb'),
        'head_bone': 'bone_20', 'front': Vector((0, 1, 0)),
    },
    'nhanvat3_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat3_1_rigged.glb'),
        'head_bone': 'bone_5', 'front': Vector((0, 1, 0)),
    },
    'soidown': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/tripo_convert_soidown_rigged.glb'),
        'head_bone': 'bone_6', 'front': Vector((0, -1, 0)),
        'quadruped': True,
    },
}
UP = Vector((0, 0, 1))


def log(*a):
    print('[R5-FACE]', *a)


def eval_centroid(arm, mesh, bone_name, min_w=0.3):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    grp = mesh.vertex_groups.get(bone_name)
    pts = []
    if grp:
        for v in mesh.data.vertices:
            for g in v.groups:
                if g.group == grp.index and g.weight >= min_w:
                    pts.append(Vector(me.vertices[v.index].co))
                    break
    ev.to_mesh_clear()
    if not pts:
        return None
    s = Vector()
    for p in pts:
        s += p
    return s / len(pts)


def find_landmarks(mesh, front):
    """Face landmarks from the head mesh. Returns dict of world positions."""
    vs = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    zs = [v.z for v in vs]
    zmin, zmax = min(zs), max(zs)
    H = zmax - zmin
    hb = zmin + 0.78 * H          # head bottom
    ht = zmax                     # head top
    hh = ht - hb
    head_vs = [v for v in vs if v.z >= hb]
    # front coordinate: project onto front dir (bipeds +Y, soidown -Y)
    def fcoord(v):
        return v.dot(front)
    # right direction = front x up
    right = front.cross(UP)
    right.normalize()

    def band(z0, z1, front_frac=0.35, x_side=None):
        sel = [v for v in head_vs if hb + z0 * hh <= v.z <= hb + z1 * hh]
        if not sel:
            return None
        fs = [fcoord(v) for v in sel]
        fmax, fmin = max(fs), min(fs)
        thr = fmax - front_frac * (fmax - fmin)
        sel = [v for v in sel if fcoord(v) >= thr]
        if x_side is not None:
            sel = [v for v in sel if v.dot(right) * x_side > 0.01]
        if not sel:
            return None
        s = Vector()
        for v in sel:
            s += v
        return s / len(sel)

    lm = {}
    # eyes: z 0.45-0.70 of head height, front, split L/R
    lm['LeftEye'] = band(0.45, 0.70, x_side=-1)
    lm['RightEye'] = band(0.45, 0.70, x_side=+1)
    # brows: z 0.70-0.92, front, split L/R
    lm['LeftBrow'] = band(0.70, 0.92, x_side=-1)
    lm['RightBrow'] = band(0.70, 0.92, x_side=+1)
    # jaw / chin: z 0.00-0.25, front, centre
    lm['Jaw'] = band(0.00, 0.25, front_frac=0.45)
    # mouth corners: z 0.25-0.45, front, split L/R
    lm['MouthLeft'] = band(0.25, 0.45, x_side=-1)
    lm['MouthRight'] = band(0.25, 0.45, x_side=+1)
    # Snap each landmark onto the nearest actual head vertex. A band centroid
    # can sit in empty space inside a wide/flat chin (nv3: nearest vert was
    # 0.074 m away, so the max Jaw weight was only 0.18 and the probe found
    # no verts above its 0.2 threshold). Snapping puts the bone on the
    # surface so the nearest verts get weight ~0.7.
    for k, p in list(lm.items()):
        if p is None:
            continue
        best = min(head_vs, key=lambda v: (v - p).length)
        lm[k] = best
    return lm


def build_character(name, cfg):
    log('=== %s ===' % name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=cfg['glb'])
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    mesh = max((o for o in bpy.data.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o is not mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    front = cfg['front']
    head_bone = cfg['head_bone']
    lm = find_landmarks(mesh, front)
    log('  landmarks:', {k: ([round(v, 3) for v in p] if p else None)
                         for k, p in lm.items()})
    # fall back: if a landmark is missing, place it relative to the head bone
    head_h = Vector((arm.matrix_world @ arm.pose.bones[head_bone].matrix).translation)
    fallback = {
        'LeftEye': head_h + Vector((-0.05, 0, 0.12)) if front.y > 0 else head_h + Vector((0.05, 0, 0.12)),
        'RightEye': head_h + Vector((0.05, 0, 0.12)) if front.y > 0 else head_h + Vector((-0.05, 0, 0.12)),
        'LeftBrow': head_h + Vector((-0.05, 0, 0.17)) if front.y > 0 else head_h + Vector((0.05, 0, 0.17)),
        'RightBrow': head_h + Vector((0.05, 0, 0.17)) if front.y > 0 else head_h + Vector((-0.05, 0, 0.17)),
        'Jaw': head_h + Vector((0, 0, -0.08)),
        'MouthLeft': head_h + Vector((-0.04, 0, 0.02)) if front.y > 0 else head_h + Vector((0.04, 0, 0.02)),
        'MouthRight': head_h + Vector((0.04, 0, 0.02)) if front.y > 0 else head_h + Vector((-0.04, 0, 0.02)),
    }
    # soidown front is -Y: shift landmarks toward -Y for the fallback
    if cfg.get('quadruped'):
        for k in fallback:
            fallback[k] = head_h + (fallback[k] - head_h)
    for k, v in fallback.items():
        if lm.get(k) is None:
            lm[k] = v
            log('  landmark %s missing -> fallback %s' % (k, [round(x, 3) for x in v]))

    # ---- add facial bones (children of the head bone) ----
    face_bones = ['Jaw', 'LeftEye', 'RightEye', 'LeftBrow', 'RightBrow',
                  'MouthLeft', 'MouthRight']
    bpy.ops.object.mode_set(mode='EDIT')
    for fb in face_bones:
        p = lm[fb]
        eb = arm.data.edit_bones.new(fb)
        eb.head = arm.matrix_world.inverted() @ p
        # bone points along the front direction (out of the face)
        eb.tail = arm.matrix_world.inverted() @ (p + front * 0.03)
        eb.parent = arm.data.edit_bones[head_bone]
        eb.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()

    # ---- skin nearby head verts to the facial bones ----
    # gather head-region verts once
    vs = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    zs = [v.z for v in vs]
    zmin, zmax = min(zs), max(zs)
    hb = zmin + 0.78 * (zmax - zmin)
    head_idx = [i for i, v in enumerate(vs) if v.z >= hb - 0.02]
    skin_report = {}
    for fb in face_bones:
        p = lm[fb]
        R = 0.10 if fb == 'Jaw' else 0.07
        grp = mesh.vertex_groups.new(name=fb)
        affected = 0
        for i in head_idx:
            v = vs[i]
            d = (v - p).length
            if d < R:
                w = 0.7 * (1.0 - d / R)
                # scale existing weights so the total stays 1.0
                mv = mesh.data.vertices[i]
                for g in mv.groups:
                    g.weight *= (1.0 - w)
                grp.add([i], w, 'REPLACE')
                affected += 1
        skin_report[fb] = affected
    log('  skinned verts per face bone:', skin_report)
    bpy.context.view_layer.update()

    # ---- probe + live Jaw test (BEFORE creating NLA strips, which would
    # override manual pose values). Metric: MEAN ABSOLUTE per-vert
    # displacement of all bone-weighted verts — the centroid is insensitive
    # (verts on opposite sides of the pivot cancel), and the chin tip sits
    # near the pivot so it barely moves. For the sign probe, use the mean z
    # change of the FRONT verts (in front of the pivot along `front`):
    # those move down when the jaw opens / the eye closes. ----
    def bone_verts(bone_name, min_w=0.1):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = mesh.evaluated_get(dg)
        me = ev.to_mesh()
        grp = mesh.vertex_groups.get(bone_name)
        pts = []
        if grp:
            for v in mesh.data.vertices:
                for g in v.groups:
                    if g.group == grp.index and g.weight >= min_w:
                        pts.append(Vector(me.vertices[v.index].co))
                        break
        ev.to_mesh_clear()
        return pts

    def mean_abs_disp(before, after):
        if not before or not after or len(before) != len(after):
            return 0.0
        return sum((b - a).length for a, b in zip(before, after)) / len(before)

    def probe(bone_name, axis, angle):
        pb = arm.pose.bones[bone_name]
        pb.rotation_mode = 'XYZ'
        pivot = lm[bone_name]
        before = bone_verts(bone_name)
        front_before = [p for p in before if (p - pivot).dot(front) > 0.01]
        pb.rotation_euler[axis] = angle
        bpy.context.view_layer.update()
        after = bone_verts(bone_name)
        front_after = [p for p in after if (p - pivot).dot(front) > 0.01]
        pb.rotation_euler[axis] = 0.0
        bpy.context.view_layer.update()
        if not front_before or not front_after:
            return 0.0, 0.0
        dz = (sum(p.z for p in front_after) / len(front_after)
              - sum(p.z for p in front_before) / len(front_before))
        return dz, mean_abs_disp(before, after)

    # Jaw open = front chin verts go DOWN (negative z). Probe X axis.
    dz, mad = probe('Jaw', 0, 0.3)
    jaw_sign = -1.0 if dz > 0 else 1.0   # if +0.3 lifts the chin, use negative
    log('  Jaw probe: +0.3 rad on X moves front-chin dz=%.4f (mean abs %.4f) -> open sign %+.0f'
        % (dz, mad, jaw_sign))
    # Blink = eye verts go DOWN. Probe X axis on LeftEye.
    dz_e, mad_e = probe('LeftEye', 0, 0.3)
    eye_sign = -1.0 if dz_e > 0 else 1.0
    log('  Eye probe: +0.3 rad on X moves eye-front dz=%.4f -> blink sign %+.0f' % (dz_e, eye_sign))

    # ---- live test: rotating Jaw moves the chin verts (mean abs disp) ----
    pb = arm.pose.bones['Jaw']
    pb.rotation_mode = 'XYZ'
    before = bone_verts('Jaw')
    pb.rotation_euler[0] = jaw_sign * 0.3
    bpy.context.view_layer.update()
    after = bone_verts('Jaw')
    jaw_move = mean_abs_disp(before, after)
    pb.rotation_euler[0] = 0.0
    bpy.context.view_layer.update()
    log('  Jaw rotation test: Jaw verts mean abs move %.4f m -> %s'
        % (jaw_move, 'PASS' if jaw_move > 0.001 else 'FAIL'))

    # ---- expression actions (24 frames each) ----
    def key_rot(action_name, keys):
        """keys: list of (frame, {bone: (axis, angle)})"""
        act = bpy.data.actions.new(name=action_name)
        arm.animation_data_create()
        arm.animation_data.action = act
        for frame, rots in keys:
            for bn, (axis, ang) in rots.items():
                pb = arm.pose.bones[bn]
                pb.rotation_mode = 'XYZ'
                pb.rotation_euler[axis] = ang
                pb.keyframe_insert(data_path='rotation_euler', index=axis, frame=frame)
        # reset pose
        for bn in face_bones:
            pb = arm.pose.bones[bn]
            pb.rotation_euler = (0, 0, 0)
        bpy.context.view_layer.update()
        return act

    # Smile: mouth corners lift (rotate about local X to raise them), jaw closes slightly
    smile = key_rot('Smile', [
        (0, {}),
        (12, {'MouthLeft': (0, jaw_sign * 0.0), 'MouthRight': (0, jaw_sign * 0.0)}),
        (24, {}),
    ])
    # rebuild Smile properly with upward motion on mouth corners:
    # use rotation about local X with the sign that lifts (opposite of eye-close)
    bpy.data.actions.remove(smile)
    smile = key_rot('Smile', [
        (0, {}),
        (12, {'MouthLeft': (0, -eye_sign * 0.25), 'MouthRight': (0, -eye_sign * 0.25),
              'Jaw': (0, jaw_sign * 0.08)}),
        (24, {}),
    ])
    blink = key_rot('Blink', [
        (0, {}),
        (4, {'LeftEye': (0, eye_sign * 0.4), 'RightEye': (0, eye_sign * 0.4)}),
        (8, {}),
        (24, {}),
    ])
    openmouth = key_rot('OpenMouth', [
        (0, {}),
        (12, {'Jaw': (0, jaw_sign * 0.35)}),
        (24, {}),
    ])
    actions = ['Smile', 'Blink', 'OpenMouth']
    # stash all three in NLA so the GLB carries 3 animations
    arm.animation_data_create()
    for aname in actions:
        act = bpy.data.actions[aname]
        track = arm.animation_data.nla_tracks.new()
        track.name = aname
        strip = track.strips.new(aname, 0, act)
        strip.blend_type = 'REPLACE'
    arm.animation_data.action = None
    bpy.context.view_layer.update()

    # ---- export ----
    glb_path = os.path.join(OUT_DIR, name + '_FaceRig.glb')
    blend_path = os.path.join(OUT_DIR, name + '_FaceRig.blend')
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB',
                              export_animations=True)
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log('  exported %s (%d B) + blend' % (glb_path, os.path.getsize(glb_path)))
    return {'character': name, 'face_bones': face_bones,
            'landmarks': {k: [round(v, 3) for v in p] for k, p in lm.items()},
            'skin_report': skin_report, 'actions': actions,
            'jaw_sign': jaw_sign, 'eye_sign': eye_sign,
            'jaw_test_move_m': round(jaw_move, 4),
            'jaw_test_pass': bool(jaw_move > 0.001),
            'glb': glb_path, 'blend': blend_path,
            'glb_bytes': os.path.getsize(glb_path)}


def main():
    results = []
    for name, cfg in CHARS.items():
        try:
            results.append(build_character(name, cfg))
        except Exception as e:
            import traceback
            traceback.print_exc()
            results.append({'character': name, 'error': str(e)})
    print(json.dumps(results, indent=1))
    with open('/tmp/r5_face_build.json', 'w') as f:
        json.dump(results, f, indent=1)
    print('saved /tmp/r5_face_build.json')


if __name__ == '__main__':
    main()
