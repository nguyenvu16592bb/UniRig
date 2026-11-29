"""verify_round2.py
Fresh verification for the Round 2 FBX (re-import with Blender 4.2 headless).
Usage:
    blender -b --python verify_round2.py -- <in.fbx> <out.json>
Checks: bones, actions + frame ranges, sword-in-hand (Slash/Thrust),
sword visibility (scale 1 weapon clips vs 0 punch clips), punch forward,
Walk/Run in-place, Jump rise/return, loop seams + smoothness (re-imported
F-curves), sword tip trajectory (Slash diagonal).
"""
import bpy, math, sys, os, json
from mathutils import Vector

def log(msg):
    print("[V2] " + str(msg))

def parse_args():
    argv = sys.argv
    args = argv[argv.index('--') + 1:] if '--' in argv else []
    return (args[0] if len(args) > 0 else ''), (args[1] if len(args) > 1 else '')

def action_short(name):
    return name.split('|')[-1]

def pb_world(arm, pb_name):
    pb = arm.pose.bones[pb_name]
    return arm.matrix_world @ pb.matrix.translation

def deformed_verts(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.data
    mw = ev.matrix_world
    return [mw @ v.co for v in me.vertices]

def sword_bbox_diag(verts):
    if not verts:
        return 0.0
    xs = [v.x for v in verts]; ys = [v.y for v in verts]; zs = [v.z for v in verts]
    return math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)

def main():
    inp, outp = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=inp)
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    arm = arms[0]
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    # main mesh = largest; sword = the one named Sword
    main = max(meshes, key=lambda m: len(m.data.vertices)) if meshes else None
    sword = None
    for m in meshes:
        if 'sword' in m.name.lower():
            sword = m
    log("armature=%s bones=%d meshes=%d main=%s sword=%s" % (
        arm.name, len(arm.data.bones), len(meshes),
        main.name if main else None, sword.name if sword else None))
    # actions by short name
    acts = {}
    for a in bpy.data.actions:
        acts.setdefault(action_short(a.name), a)
    log("actions: %s" % sorted(acts.keys()))
    # bone mapping (same position logic as the builder, but by known names)
    # head = bone_21, chest = bone_4, hips = bone_1
    # R hand = bone_8, L hand = bone_16, R ankle = bone_24, L ankle = bone_28
    result = {
        'file': inp, 'size_bytes': os.path.getsize(inp),
        'armature': arm.name, 'bone_count': len(arm.data.bones),
        'bone_names': sorted([b.name for b in arm.data.bones]),
        'mesh': main.name if main else None,
        'vert_count': len(main.data.vertices) if main else 0,
        'sword': sword.name if sword else None,
        'sword_verts': len(sword.data.vertices) if sword else 0,
        'actions': {},
        'checks': {},
    }
    for name, a in acts.items():
        fr = [int(min(k.co.x for fc in a.fcurves for k in fc.keyframe_points)),
              int(max(k.co.x for fc in a.fcurves for k in fc.keyframe_points))] if a.fcurves else [0, 0]
        result['actions'][name] = {'frames': fr, 'fcurves': len(a.fcurves)}

    def set_action(frame, name):
        act = acts.get(name)
        if act is None:
            return False
        if arm.animation_data is None:
            arm.animation_data_create()
        arm.animation_data.action = act
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        return True

    checks = result['checks']
    # --- punch forward: hand Y vs chest Y at full-extension frame (Blender frames) ---
    punch_tests = [
        ('Attack', 24, 'bone_8'), ('Jab', 10, 'bone_16'), ('Cross', 10, 'bone_8'),
        ('Hook', 14, 'bone_16'), ('Uppercut', 14, 'bone_8'),
        ('Combo', 16, 'bone_16'), ('Combo', 32, 'bone_8'), ('Combo', 48, 'bone_16'),
        ('Thrust', 24, 'bone_8'),
    ]
    for clip, f, hand in punch_tests:
        if set_action(f, clip):
            hy = pb_world(arm, hand).y
            cy = pb_world(arm, 'bone_4').y
            checks['%s_f%d_fwd' % (clip, f)] = round(hy - cy, 4)
            log("%s f%d: hand_y=%.4f chest_y=%.4f fwd=%.4f" % (clip, f, hy, cy, hy - cy))
    # --- sword in hand + visibility + tip trajectory (Slash / Thrust) ---
    if sword is not None:
        for clip, frames in (('Slash', [0, 8, 16, 24, 32, 40, 47]),
                             ('Thrust', [0, 8, 16, 24, 32, 40, 47])):
            for f in frames:
                if not set_action(f, clip):
                    continue
                hand_p = pb_world(arm, 'bone_8')
                verts = deformed_verts(sword)
                dmin = min((v - hand_p).length for v in verts) if verts else -1
                diag = sword_bbox_diag(verts)
                # tip = farthest sword vert from the hand
                tip = max(verts, key=lambda v: (v - hand_p).length) if verts else None
                checks['%s_f%d_sword' % (clip, f)] = {
                    'hand_to_sword_min_m': round(dmin, 4),
                    'sword_bbox_diag_m': round(diag, 4),
                    'tip': [round(v, 4) for v in tip] if tip else None,
                }
                log("%s f%d: sword min_dist=%.4f bbox_diag=%.4f tip=%s" % (
                    clip, f, dmin, diag, [round(v, 3) for v in tip] if tip else None))
        # sword visibility in punch clips (should be hidden, bbox ~0)
        for clip, f in (('Jab', 10), ('Cross', 10), ('Hook', 14), ('Uppercut', 14), ('Combo', 32)):
            if set_action(f, clip):
                verts = deformed_verts(sword)
                diag = sword_bbox_diag(verts)
                checks['%s_f%d_sword_hidden' % (clip, f)] = round(diag, 4)
                log("%s f%d (punch): sword bbox_diag=%.4f (expect ~0)" % (clip, f, diag))
    # --- Walk / Run in-place: hips world X/Y drift ---
    for clip, frames in (('Walk', [0, 8, 16, 24, 31]), ('Run', [0, 5, 10, 15, 19])):
        xs, ys, zs = [], [], []
        for f in frames:
            if set_action(f, clip):
                p = pb_world(arm, 'bone_1')
                xs.append(p.x); ys.append(p.y); zs.append(p.z)
        checks[clip + '_hips_drift'] = {
            'x_range_m': round(max(xs) - min(xs), 4) if xs else -1,
            'y_range_m': round(max(ys) - min(ys), 4) if ys else -1,
            'z_values': [round(v, 4) for v in zs],
        }
        log("%s hips drift x=%.4f y=%.4f z=%s" % (clip, max(xs) - min(xs), max(ys) - min(ys),
                                                  [round(v, 3) for v in zs]))
    # --- Jump: hips Z rise then return (read bone_1 location F-curves
    # directly: headless re-import does not reflect location fcurves in the
    # pose-bone matrix, so pb.matrix.translation stays at rest) ---
    a = acts.get('Jump')
    if a is not None:
        locs = [fc for fc in a.fcurves
                if fc.data_path == 'pose.bones["bone_1"].location']
        if len(locs) >= 3:
            # location array: index 1 = local Y = world Z (hips bone points up)
            fcy = [fc for fc in locs if fc.array_index == 1]
            if fcy:
                zs = {}
                for f in (1, 8, 15, 22, 30):  # FBX 1-based frames
                    zs[str(f)] = round(0.2598 + fcy[0].evaluate(f), 4)
                checks['jump_hips_z'] = zs
                log("Jump hips z (fcurve): %s" % zs)
    # --- Walk/Run hips bob via location F-curves ---
    for clip in ('Walk', 'Run'):
        a = acts.get(clip)
        if a is None:
            continue
        locs = [fc for fc in a.fcurves
                if fc.data_path == 'pose.bones["bone_1"].location' and fc.array_index == 1]
        if locs:
            fmin = int(min(k.co.x for fc in locs for k in fc.keyframe_points))
            fmax = int(max(k.co.x for fc in locs for k in fc.keyframe_points))
            vals = [round(0.2598 + locs[0].evaluate(f), 4) for f in range(fmin, fmax + 1)]
            checks[clip + '_hips_bob_z'] = vals
            log("%s hips bob z range: %.4f .. %.4f" % (clip, min(vals), max(vals)))
    # --- Loop seams + smoothness from re-imported F-curves ---
    # NOTE: FBX export bakes rotations as QUATERNIONS, so measure the angle
    # between consecutive quaternions (2*acos(|dot|)) instead of Euler steps.
    def quat_max_step(a, fmin, fmax):
        # group quaternion fcurves by bone
        by_bone = {}
        for fc in a.fcurves:
            if 'rotation_quaternion' in fc.data_path:
                by_bone.setdefault(fc.data_path, []).append(fc)
        max_step = 0.0
        for dp, fcs in by_bone.items():
            if len(fcs) < 4:
                continue
            fcs = sorted(fcs, key=lambda c: c.array_index)
            prev = None
            for f in range(fmin, fmax + 1):
                q = [fc.evaluate(f) for fc in fcs]
                n = math.sqrt(sum(v * v for v in q))
                if n < 1e-9:
                    continue
                q = [v / n for v in q]
                if prev is not None:
                    dot = abs(sum(x * y for x, y in zip(q, prev)))
                    dot = min(1.0, dot)
                    ang = math.degrees(2.0 * math.acos(dot))
                    max_step = max(max_step, ang)
                prev = q
        return max_step

    def quat_seam(a, fmin, fmax):
        by_bone = {}
        for fc in a.fcurves:
            if 'rotation_quaternion' in fc.data_path:
                by_bone.setdefault(fc.data_path, []).append(fc)
        seam = 0.0
        for dp, fcs in by_bone.items():
            if len(fcs) < 4:
                continue
            fcs = sorted(fcs, key=lambda c: c.array_index)
            q0 = [fc.evaluate(fmin) for fc in fcs]
            q1 = [fc.evaluate(fmax) for fc in fcs]
            n0 = math.sqrt(sum(v * v for v in q0)); n1 = math.sqrt(sum(v * v for v in q1))
            if n0 < 1e-9 or n1 < 1e-9:
                continue
            q0 = [v / n0 for v in q0]; q1 = [v / n1 for v in q1]
            dot = abs(sum(x * y for x, y in zip(q0, q1)))
            seam = max(seam, math.degrees(2.0 * math.acos(min(1.0, dot))))
        return seam

    for name in ('Idle', 'Run', 'Walk'):
        a = acts.get(name)
        if a is None:
            continue
        fcs = [fc for fc in a.fcurves if 'rotation_quaternion' in fc.data_path]
        if not fcs:
            continue
        fmin = int(min(k.co.x for fc in fcs for k in fc.keyframe_points))
        fmax = int(max(k.co.x for fc in fcs for k in fc.keyframe_points))
        max_step = quat_max_step(a, fmin, fmax)
        seam = quat_seam(a, fmin, fmax)
        checks[name + '_seam'] = {'max_step_deg': round(max_step, 3),
                                  'seam_pos_deg': round(seam, 3),
                                  'frames': [fmin, fmax]}
        log("%s reimport: max_step=%.2f deg/frame seam_pos=%.2f deg" % (name, max_step, seam))
    # --- all actions max step (smoothness, quaternion) ---
    for name, a in acts.items():
        fcs = [fc for fc in a.fcurves if 'rotation_quaternion' in fc.data_path]
        if not fcs:
            continue
        fmin = int(min(k.co.x for fc in fcs for k in fc.keyframe_points))
        fmax = int(max(k.co.x for fc in fcs for k in fc.keyframe_points))
        checks['smooth_' + name] = round(quat_max_step(a, fmin, fmax), 3)
    # --- grounding at rest (Idle f0) ---
    if set_action(0, 'Idle') and main is not None:
        verts = deformed_verts(main)
        zs = [v.z for v in verts]
        checks['idle_mesh_min_z'] = round(min(zs), 4)
        checks['idle_mesh_max_z'] = round(max(zs), 4)
        log("Idle mesh z: min=%.4f max=%.4f" % (min(zs), max(zs)))
    with open(outp, 'w') as fh:
        json.dump(result, fh, indent=2)
    print("[V2_SUMMARY] " + json.dumps(result['checks']))
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[V2] FAILED: %s" % e)
        raise SystemExit(2)
