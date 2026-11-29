"""build_round5_control.py — ROUND 5 control rig (IK/FK) on the REAL UniRig rigs.

For each of 4 characters (nhanvat1, nhanvat2_1, nhanvat3_1, soidown):
  import the rigged GLB, add control bones to the same armature:
    CTRL_Root (master), CTRL_Hips, CTRL_Spine, CTRL_Head,
    per-limb IK target + pole target, FK control chain per limb.
  Add IK constraints (legs + arms, chain_count=2) and Copy Rotation
  constraints (spine/head from CTRL, limbs from FK at influence 0 so IK
  is active by default; animator switches IK->0 / FK->1 to use FK).
  For soidown (quadruped): IK on all FOUR legs + spine control.
  Export <name>_ControlRig.glb AND <name>_ControlRig.blend (the .blend
  preserves the IK constraints — glTF cannot store constraints, verified
  by an export/re-import test).
  Live IK test per character: move each IK ankle/wrist handle 0.2 m and
  measure the foot/hand verts displacement (must be > 0.1 m).
Usage: run with the bpy venv python: ~/workspace/venv311-bpy/bin/python build_round5_control.py
"""
import bpy, json, os
from mathutils import Vector

OUT_DIR = os.path.expanduser('~/workspace/UniRig/skeletons')
os.makedirs(OUT_DIR, exist_ok=True)

CHARS = {
    'nhanvat1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/nhanvat1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3', 'bone_4'], 'head': 'bone_21',
        'arm_R': ['bone_5', 'bone_6', 'bone_7', 'bone_8'],
        'arm_L': ['bone_13', 'bone_14', 'bone_15', 'bone_16'],
        'leg_R': ['bone_22', 'bone_23', 'bone_24', 'bone_25'],
        'leg_L': ['bone_26', 'bone_27', 'bone_28', 'bone_29'],
        'front': Vector((0, 1, 0)), 'quadruped': False,
    },
    'nhanvat2_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat2_1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3'], 'head': 'bone_20',
        'arm_R': ['bone_4', 'bone_5', 'bone_6', 'bone_7'],
        'arm_L': ['bone_12', 'bone_13', 'bone_14', 'bone_15'],
        'leg_R': ['bone_21', 'bone_22', 'bone_23', 'bone_24'],
        'leg_L': ['bone_25', 'bone_26', 'bone_27', 'bone_28'],
        'front': Vector((0, 1, 0)), 'quadruped': False,
    },
    'nhanvat3_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat3_1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3', 'bone_4', 'bone_5'], 'head': 'bone_5',
        'arm_R': ['bone_6', 'bone_7', 'bone_8', 'bone_9'],
        'arm_L': ['bone_16', 'bone_17', 'bone_18', 'bone_19'],
        'leg_R': ['bone_26', 'bone_27', 'bone_28', 'bone_29'],
        'leg_L': ['bone_30', 'bone_31', 'bone_32', 'bone_33'],
        'front': Vector((0, 1, 0)), 'quadruped': False,
        'reparent_legs_to_hips': True,
    },
    'soidown': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/tripo_convert_soidown_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3', 'bone_4'], 'head': 'bone_6',
        'front': Vector((0, -1, 0)), 'quadruped': True,
        'legs': {'FL_R': ['bone_9', 'bone_10', 'bone_11'],
                 'FL_L': ['bone_12', 'bone_13', 'bone_14'],
                 'HL_R': ['bone_18', 'bone_19', 'bone_20', 'bone_21'],
                 'HL_L': ['bone_22', 'bone_23', 'bone_24', 'bone_25']},
        'tail': ['bone_15', 'bone_16', 'bone_17'],
        'reparent_hind_to_hips': True,
    },
}


def log(*a):
    print('[R5-CTRL]', *a)


def pose_head(arm, name):
    """World-space rest head position of a pose bone."""
    pb = arm.pose.bones[name]
    return Vector((arm.matrix_world @ pb.matrix).translation)


def to_arm_space(arm, world_pos):
    return arm.matrix_world.inverted() @ Vector(world_pos)


def add_bone(arm_data, name, head, tail, parent=None, deform=False):
    eb = arm_data.edit_bones.new(name)
    eb.head = head
    eb.tail = tail
    eb.use_deform = deform
    if parent is not None:
        eb.parent = arm_data.edit_bones[parent]
    return eb


def eval_mesh_verts(arm, mesh, bone_name, min_w=0.5):
    """Evaluated (deformed) world positions of verts weighted to a bone."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    grp = mesh.vertex_groups.get(bone_name)
    if grp is None:
        return []
    # map original vertex index -> evaluated position
    pts = []
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group == grp.index and g.weight >= min_w:
                pts.append(Vector(me.vertices[v.index].co))
                break
    ev.to_mesh_clear()
    return pts


def centroid(pts):
    if not pts:
        return None
    c = Vector((0, 0, 0))
    for p in pts:
        c += p
    return c / len(pts)


def set_pose_matrix(arm, bone_name, world_pos):
    """Move a pose bone so its head lands at world_pos (keeps rotation)."""
    pb = arm.pose.bones[bone_name]
    m = pb.matrix.copy()
    m.translation = to_arm_space(arm, world_pos)
    pb.matrix = m
    bpy.context.view_layer.update()


def build_character(name, cfg):
    log('=== %s ===' % name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=cfg['glb'])
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    mesh = max((o for o in bpy.data.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    # remove the stray 42-vert icosphere if present
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o is not mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    arm_data = arm.data
    heads = {}
    for b in arm.pose.bones:
        heads[b.name] = Vector((arm.matrix_world @ b.matrix).translation)
    # Deform-bone rest geometry (head/tail/roll) from the EDIT bones.
    # The control bones are created as exact duplicates of the deform bones
    # (same head, tail AND roll) so Copy Rotation/Location constraints are
    # identity at rest. (A control bone pointing straight +Z would rotate
    # the deform bone to match it — that broke soidown's front-leg IK.)
    geom = {}
    bpy.ops.object.mode_set(mode='EDIT')
    for eb in arm_data.edit_bones:
        geom[eb.name] = {'head': Vector(arm.matrix_world @ eb.head),
                         'tail': Vector(arm.matrix_world @ eb.tail),
                         'roll': eb.roll}
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()

    # ---- re-parent legs to hips where they hang off the root (nv3, soidown) ----
    reparented = []
    bpy.ops.object.mode_set(mode='EDIT')
    if cfg.get('reparent_legs_to_hips'):
        for leg in (cfg['leg_R'], cfg['leg_L']):
            eb = arm_data.edit_bones[leg[0]]
            eb.parent = arm_data.edit_bones[cfg['hips']]
            reparented.append(leg[0])
    if cfg.get('reparent_hind_to_hips'):
        for leg in (cfg['legs']['HL_R'], cfg['legs']['HL_L']):
            eb = arm_data.edit_bones[leg[0]]
            eb.parent = arm_data.edit_bones[cfg['hips']]
            reparented.append(leg[0])
    # rest-pose check after re-parent: heads must not move
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    for bn in reparented:
        after = Vector((arm.matrix_world @ arm.pose.bones[bn].matrix).translation)
        if (after - heads[bn]).length > 1e-4:
            log('  WARNING re-parent moved %s by %.4f' % (bn, (after - heads[bn]).length))

    # ---- add control bones (edit mode) ----
    front = cfg['front']
    hips_h = heads[cfg['hips']]
    spine_top = cfg['spine'][-1]
    spine_h = heads[spine_top]
    head_h = heads[cfg['head']]
    root_h = heads[cfg['root']]

    def ctrl_dup(name, deform_name, parent=None):
        """Control bone as an exact duplicate of a deform bone (head/tail/roll)."""
        g = geom[deform_name]
        eb = arm_data.edit_bones.new(name)
        eb.head = to_arm_space(arm, g['head'])
        eb.tail = to_arm_space(arm, g['tail'])
        eb.roll = g['roll']
        eb.use_deform = False
        if parent is not None:
            eb.parent = arm_data.edit_bones[parent]
        return eb

    def ctrl(name, head, tail, parent=None):
        return add_bone(arm_data, name, to_arm_space(arm, head),
                        to_arm_space(arm, tail), parent=parent, deform=False)

    bpy.ops.object.mode_set(mode='EDIT')
    # master + hips + spine + head: exact duplicates of the deform bones
    ctrl_dup('CTRL_Root', cfg['root'])
    ctrl_dup('CTRL_Hips', cfg['hips'], parent='CTRL_Root')
    ctrl_dup('CTRL_Spine', spine_top, parent='CTRL_Hips')
    ctrl_dup('CTRL_Head', cfg['head'], parent='CTRL_Spine')

    # limbs: (label, chain, is_leg, pole_dir)
    limbs = []
    if cfg['quadruped']:
        for lbl, chain in cfg['legs'].items():
            is_front = lbl.startswith('FL')
            pole_dir = front if is_front else -front
            limbs.append((lbl, chain, True, pole_dir))
    else:
        limbs.append(('Arm_R', cfg['arm_R'], False, -front))
        limbs.append(('Arm_L', cfg['arm_L'], False, -front))
        limbs.append(('Leg_R', cfg['leg_R'], True, front))
        limbs.append(('Leg_L', cfg['leg_L'], True, front))

    ik_targets = {}   # label -> (ik_bone, end_bone, pole_bone)
    fk_chains = {}
    for label, chain, is_leg, pole_dir in limbs:
        # chain: [proximal, ..., end]. IK target at end bone head.
        # joint (knee/elbow) = chain[1] head; end = chain[-1] head.
        end_h = heads[chain[-1]]
        joint_h = heads[chain[1]]
        base_h = heads[chain[0]]
        # IK target bone at the end joint
        ik_name = 'IK_' + label
        ctrl(ik_name, end_h, end_h + Vector((0, 0, 0.05)))
        # pole target: at the joint, offset along pole_dir (+ a little outward)
        side = 1.0 if (end_h.x >= 0) else -1.0
        pole_h = joint_h + pole_dir * 0.18 + Vector((side * 0.03, 0, 0))
        pole_name = 'Pole_' + label
        ctrl(pole_name, pole_h, pole_h + Vector((0, 0, 0.05)))
        ik_targets[label] = (ik_name, chain[-1], pole_name)
        # FK chain: one FK bone per deform segment, parented in a chain.
        # FK root parent: hips for legs, spine-top for arms.
        # FK bones duplicate the deform bone geometry (head/tail/roll) so
        # the Copy Rotation constraints are identity at rest.
        fk_parent = 'CTRL_Hips' if is_leg else 'CTRL_Spine'
        fk_names = []
        for i, bn in enumerate(chain):
            fk_name = 'FK_' + bn
            ctrl_dup(fk_name, bn, parent=fk_parent)
            fk_parent = fk_name
            fk_names.append(fk_name)
        fk_chains[label] = (chain, fk_names)

    # soidown tail control (duplicate of the tail root bone)
    if cfg['quadruped']:
        ctrl_dup('CTRL_Tail', cfg['tail'][0], parent='CTRL_Hips')
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()

    # ---- constraints (pose mode) ----
    # root + hips follow master controls
    pb = arm.pose.bones[cfg['root']]
    c = pb.constraints.new('COPY_LOCATION'); c.target = arm; c.subtarget = 'CTRL_Root'
    c = pb.constraints.new('COPY_ROTATION'); c.target = arm; c.subtarget = 'CTRL_Root'
    pb = arm.pose.bones[cfg['hips']]
    c = pb.constraints.new('COPY_LOCATION'); c.target = arm; c.subtarget = 'CTRL_Hips'
    c = pb.constraints.new('COPY_ROTATION'); c.target = arm; c.subtarget = 'CTRL_Hips'
    # spine top + head follow FK spine/head controls
    pb = arm.pose.bones[spine_top]
    c = pb.constraints.new('COPY_ROTATION'); c.target = arm; c.subtarget = 'CTRL_Spine'
    pb = arm.pose.bones[cfg['head']]
    c = pb.constraints.new('COPY_ROTATION'); c.target = arm; c.subtarget = 'CTRL_Head'
    # tail
    if cfg['quadruped']:
        pb = arm.pose.bones[cfg['tail'][0]]
        c = pb.constraints.new('COPY_ROTATION'); c.target = arm; c.subtarget = 'CTRL_Tail'
    # IK + FK per limb
    ik_count = 0
    for label, chain, is_leg, pole_dir in limbs:
        ik_name, end_bone, pole_name = ik_targets[label]
        # IK on the second bone of the chain (chain_count=2 covers chain[0..1])
        ik_bone = chain[1] if len(chain) > 2 else chain[-1]
        pb = arm.pose.bones[ik_bone]
        c = pb.constraints.new('IK')
        c.target = arm
        c.subtarget = ik_name
        c.pole_target = arm
        c.pole_subtarget = pole_name
        c.chain_count = 2
        c.influence = 1.0
        ik_count += 1
        # FK copy-rotation (influence 0: IK active by default)
        chain_bones, fk_names = fk_chains[label]
        for bn, fkn in zip(chain_bones, fk_names):
            pb2 = arm.pose.bones[bn]
            c2 = pb2.constraints.new('COPY_ROTATION')
            c2.target = arm
            c2.subtarget = fkn
            c2.influence = 0.0
    bpy.context.view_layer.update()
    log('  IK constraints: %d, control bones added' % ik_count)

    # ---- live IK test: move each IK handle 0.2 m and measure limb verts ----
    ik_test = {}
    for label, chain, is_leg, pole_dir in limbs:
        ik_name, end_bone, pole_name = ik_targets[label]
        # rest foot/hand verts (weighted to the end bone)
        before = eval_mesh_verts(arm, mesh, end_bone, min_w=0.4)
        c0 = centroid(before)
        if c0 is None:
            ik_test[label] = {'ok': False, 'reason': 'no verts weighted to ' + end_bone}
            continue
        # move the IK handle +0.2 m in world Z
        cur = Vector((arm.matrix_world @ arm.pose.bones[ik_name].matrix).translation)
        set_pose_matrix(arm, ik_name, cur + Vector((0, 0, 0.2)))
        after = eval_mesh_verts(arm, mesh, end_bone, min_w=0.4)
        c1 = centroid(after)
        moved = (c1 - c0).length if c1 is not None else 0.0
        ik_test[label] = {'ok': bool(moved > 0.10), 'verts_moved_m': round(moved, 4),
                          'end_bone': end_bone, 'ik_target': ik_name}
        log('  IK %s: end verts moved %.3f m (handle +0.2 Z) -> %s'
            % (label, moved, 'PASS' if moved > 0.10 else 'FAIL'))
        # restore
        set_pose_matrix(arm, ik_name, cur)
    bpy.context.view_layer.update()

    # ---- export ----
    glb_path = os.path.join(OUT_DIR, name + '_ControlRig.glb')
    blend_path = os.path.join(OUT_DIR, name + '_ControlRig.blend')
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB',
                              export_animations=False)
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log('  exported %s (%d B) + blend' % (glb_path, os.path.getsize(glb_path)))
    ctrl_bones = [b.name for b in arm.data.bones
                  if b.name.startswith(('CTRL_', 'IK_', 'Pole_', 'FK_'))]
    return {'character': name, 'control_bones': sorted(ctrl_bones),
            'ik_constraints': ik_count, 'reparented': reparented,
            'ik_test': ik_test, 'glb': glb_path, 'blend': blend_path,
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
    with open('/tmp/r5_control_build.json', 'w') as f:
        json.dump(results, f, indent=1)
    print('saved /tmp/r5_control_build.json')


if __name__ == '__main__':
    main()
