"""verify_round5_rig.py — fresh Blender 4.2 re-import verification for
ROUND 5 (control rig + facial rig + 12-pose test).

Control rigs: re-import each <name>_ControlRig.glb, check the control
bones exist as joints; re-open each <name>_ControlRig.blend, check the
IK constraints are present (glTF cannot store IK constraints, so they
live in the .blend only — this is reported honestly).
Face rigs: re-import each <name>_FaceRig.glb, check the 7 facial bones
exist and the 3 expression actions are present; rotate the Jaw bone and
measure the chin-vert movement (mean abs displacement).
12-pose: read test_12_poses.json (original) + test_12_poses_fixed.json
(skin-smoothed) and summarise.
Output: ~/workspace/UniRig/results/verify_round5_rig.json
Usage: ~/workspace/venv311-bpy/bin/python verify_round5_rig.py
"""
import bpy, json, os
from mathutils import Vector

SKEL = os.path.expanduser('~/workspace/UniRig/skeletons')
OUT = os.path.expanduser('~/workspace/UniRig/results')
FIX = os.path.join(OUT, 'fixed')

NAMES = ['nhanvat1', 'nhanvat2_1', 'nhanvat3_1', 'soidown']
CTRL_BONES = ['CTRL_Root', 'CTRL_Hips', 'CTRL_Spine', 'CTRL_Head']
FACE_BONES = ['Jaw', 'LeftEye', 'RightEye', 'LeftBrow', 'RightBrow',
              'MouthLeft', 'MouthRight']
ACTIONS = ['Smile', 'Blink', 'OpenMouth']


def log(*a):
    print('[R5-VERIFY]', *a)


def deformed_verts(mesh):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [Vector(v.co) for v in me.vertices]
    ev.to_mesh_clear()
    return pts


def verify_control(name):
    glb = os.path.join(SKEL, name + '_ControlRig.glb')
    blend = os.path.join(SKEL, name + '_ControlRig.blend')
    r = {'character': name, 'glb': glb, 'glb_bytes': os.path.getsize(glb),
         'blend': blend, 'blend_bytes': os.path.getsize(blend)}
    # GLB re-import: control bones exist as joints
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    bones = [b.name for b in arm.data.bones]
    r['control_bones_in_glb'] = [b for b in CTRL_BONES if b in bones]
    r['ik_target_bones_in_glb'] = [b for b in bones
                                   if b.startswith('IK_') or b.startswith('Pole_')]
    r['fk_bones_in_glb'] = [b for b in bones if b.startswith('FK_')]
    r['total_bones_in_glb'] = len(bones)
    # .blend re-open: IK constraints present
    bpy.ops.wm.open_mainfile(filepath=blend)
    arm2 = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    iks = []
    for pb in arm2.pose.bones:
        for c in pb.constraints:
            if c.type == 'IK':
                iks.append({'bone': pb.name, 'target': c.target.name if c.target else None,
                            'pole_target': c.pole_target.name if c.pole_target else None,
                            'chain_count': c.chain_count})
    r['ik_constraints_in_blend'] = iks
    r['ik_constraint_count'] = len(iks)
    log('%s control: %d/%d CTRL bones in GLB, %d IK targets, %d FK, %d IK constraints in blend'
        % (name, len(r['control_bones_in_glb']), len(CTRL_BONES),
           len(r['ik_target_bones_in_glb']), len(r['fk_bones_in_glb']),
           len(iks)))
    return r


def verify_face(name):
    glb = os.path.join(SKEL, name + '_FaceRig.glb')
    blend = os.path.join(SKEL, name + '_FaceRig.blend')
    r = {'character': name, 'glb': glb, 'glb_bytes': os.path.getsize(glb),
         'blend': blend, 'blend_bytes': os.path.getsize(blend)}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    mesh = max((o for o in bpy.data.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    bones = [b.name for b in arm.data.bones]
    r['face_bones_in_glb'] = [b for b in FACE_BONES if b in bones]
    # actions in the GLB (glTF animations)
    r['actions_in_glb'] = [a.name for a in bpy.data.actions]
    # Jaw rotation test on the re-imported GLB
    grp = mesh.vertex_groups.get('Jaw')
    pb = arm.pose.bones.get('Jaw')
    jaw_move = 0.0
    if grp and pb:
        pb.rotation_mode = 'XYZ'
        before = deformed_verts(mesh)
        idx = [v.index for v in mesh.data.vertices
               for g in v.groups if g.group == grp.index and g.weight >= 0.1]
        pb.rotation_euler[0] = -0.3
        bpy.context.view_layer.update()
        after = deformed_verts(mesh)
        if idx:
            jaw_move = sum((after[i] - before[i]).length for i in idx) / len(idx)
        pb.rotation_euler[0] = 0.0
        bpy.context.view_layer.update()
    r['jaw_test_move_m'] = round(jaw_move, 4)
    r['jaw_test_pass'] = bool(jaw_move > 0.001)
    log('%s face: %d/%d face bones, actions=%s, Jaw move=%.4f m -> %s'
        % (name, len(r['face_bones_in_glb']), len(FACE_BONES),
           r['actions_in_glb'], jaw_move,
           'PASS' if r['jaw_test_pass'] else 'FAIL'))
    return r


def main():
    out = {'round': 5, 'scope': 'control rig (IK/FK) + facial rig + 12-pose test',
           'cancelled': 'chibi_ultra200 / chibi_ultra300 presets CANCELLED per user 2026-11-29 ~12:31 ("Khong nhieu xuong nhu the")',
           'honest_limits': [
               'glTF does NOT store IK constraints — the exported ControlRig GLBs contain the control bones as joints (usable as handles, or in Blender by re-adding the constraint), but the IK constraint itself lives only in the .blend file.',
               'Control rig and facial rig are Blender-side additions on the real UniRig skeleton, NOT UniRig AI output.',
               'Soidown facial rig is approximate (wolf muzzle, not a human face).',
               '12-pose PASS thresholds (max stretch < 10x, p95 < 2x, no flyaways) are self-defined from 3DLabTools observations, NOT official 3DLabTools standards.',
               'Not tested on a real phone/studio.',
           ],
           'control_rigs': [], 'face_rigs': [], 'poses_12': {}}
    for n in NAMES:
        out['control_rigs'].append(verify_control(n))
    for n in NAMES:
        out['face_rigs'].append(verify_face(n))
    # 12-pose summaries
    for fname, key in (('test_12_poses.json', 'original'),
                       ('test_12_poses_fixed.json', 'skin_smoothed')):
        p = os.path.join(OUT, fname)
        if os.path.exists(p):
            d = json.load(open(p))
            out['poses_12'][key] = {
                c['character']: {'pass': c.get('pass_count'), 'total': c.get('total'),
                                 'fixed_glb': c.get('fixed_glb')}
                for c in d.get('characters', []) if 'pass_count' in c}
    with open(os.path.join(OUT, 'verify_round5_rig.json'), 'w') as f:
        json.dump(out, f, indent=1)
    log('saved %s' % os.path.join(OUT, 'verify_round5_rig.json'))
    log('control: ' + ', '.join('%s %d IK' % (c['character'], c['ik_constraint_count'])
                                for c in out['control_rigs']))
    log('face: ' + ', '.join('%s Jaw %.4f %s' % (c['character'], c['jaw_test_move_m'],
                                                 'PASS' if c['jaw_test_pass'] else 'FAIL')
                             for c in out['face_rigs']))
    log('poses12: %s' % json.dumps(out['poses_12']))


if __name__ == '__main__':
    main()
