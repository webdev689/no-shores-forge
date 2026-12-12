"""A gun seen from six sides, large and flat-lit, for auditing its model before any strip is drawn (the bible's
"Auditing Forge Work"): its right, left, top, belly, muzzle and butt, each to one scale, on one sheet; and its open
edges counted, part by part, since a gap between two closed parts shows only from the side it opens on.

    python -I tools/sprite-forge/gunview.py --kind chainbell --finish plain --out /tmp/chainbell.png [--px 900]
        [--beside thunderlock]

`--beside` draws another gun under each view at the same scale, to measure one against the other."""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import guns3p  # noqa: E402

# each view: its name, the way the eye looks and the way up, in the gun's space (x its right, y ahead, z up)
VIEWS = (('right', (-1, 0, 0), (0, 0, 1)), ('left', (1, 0, 0), (0, 0, 1)), ('top', (0, 0, -1), (-1, 0, 0)),
         ('belly', (0, 0, 1), (1, 0, 0)), ('muzzle', (0, -1, 0), (0, 0, 1)), ('butt', (0, 1, 0), (0, 0, 1)))
MARGIN = 12


def gun_space():
    """The turn from a gun's own frame (+X its belly, -Y its right, +Z ahead) to the gun's space."""
    return Matrix(((0, -1, 0, 0), (0, 0, 1, 0), (-1, 0, 0, 0), (0, 0, 0, 1)))


def open_edges(obs):
    """Each object's open edges (an edge of one face alone), by its part's name: {part: count}, the closed left out."""
    import bmesh
    out = {}
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        bm = bmesh.new()
        bm.from_object(ob, dg)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)   # an edge split doubles its corners: one surface still
        n = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        bm.free()
        if n:
            out[ob.name.rsplit('.', 1)[-1]] = n
    return out


def bounds(obs):
    pts = np.concatenate([np.array([ob.matrix_world @ v.co for v in ob.data.vertices]) for ob in obs])
    return pts.min(axis=0), pts.max(axis=0)


def shot(obs, way, up, px, samples, tmp):
    """`obs` seen along `way` with `up` up the picture, flat-lit, `px` pixels a metre, cut to what it draws."""
    sc = bpy.context.scene
    way, up = Vector(way).normalized(), Vector(up).normalized()
    right = way.cross(up)
    lo, hi = bounds(obs)
    corners = [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    us, vs = [c.dot(right) for c in corners], [c.dot(up) for c in corners]
    w, h = (max(us) - min(us)) * px + 2 * MARGIN, (max(vs) - min(vs)) * px + 2 * MARGIN
    mid = right * (max(us) + min(us)) / 2 + up * (max(vs) + min(vs)) / 2
    cam = sc.camera
    cam.data.ortho_scale = max(w, h) / px
    cam.matrix_world = Matrix((right, up, -way)).transposed().to_4x4()
    cam.location = mid - way * 5.0
    sc.render.resolution_x, sc.render.resolution_y = int(round(w)), int(round(h))
    sc.cycles.samples = samples
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    return Image.open(tmp).convert('RGBA')


def stage_scene():
    """An empty scene lit flat: a bright even world and a soft key from over the eye's shoulder, so every side reads."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    cam = bpy.data.objects.new('eye', bpy.data.cameras.new('eye'))
    cam.data.type = 'ORTHO'
    cam.data.clip_end = 20.0
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.world = bpy.data.worlds.new('world')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value, bg.inputs['Strength'].default_value = (1, 1, 1, 1), 0.9
    sc.render.engine = 'CYCLES'
    sc.render.film_transparent = True
    sc.view_settings.view_transform = 'Standard'
    return sc


def sheet(kinds, finish, px, samples):
    """Every view of each gun of `kinds`, one under the other in each view's cell, named; and each gun's open edges."""
    stage_scene()
    tmp = os.path.join(tempfile.mkdtemp(), 'v.png')
    guns, edges = {}, {}
    for kind in kinds:
        obs = guns3p.BUILD[kind](finish, name=f'view.{kind}')
        for ob in obs:
            ob.matrix_world = gun_space()
        bpy.context.view_layer.update()
        guns[kind], edges[kind] = obs, open_edges(obs)
    cells = []
    for name, way, up in VIEWS:
        pics = []
        for kind, obs in guns.items():
            for other in guns.values():
                for ob in other:
                    ob.hide_render = other is not obs
            pics.append(shot(obs, way, up, px, samples, tmp))
        cells.append((name, pics))
    pad, label = 16, 18
    w = max(sum(p.width for p in pics[:1]) for _, pics in cells)
    w = max(max(p.width for p in pics) for _, pics in cells) + 2 * pad
    h = sum(label + sum(p.height + pad for p in pics) for _, pics in cells) + pad
    out = Image.new('RGBA', (w, h), (58, 64, 72, 255))
    draw = ImageDraw.Draw(out)
    y = pad
    for name, pics in cells:
        draw.text((pad, y), f'{name}  ({" over ".join(guns)})  {px:.0f} px a metre', fill=(235, 235, 235, 255))
        y += label
        for p in pics:
            out.alpha_composite(p, (pad, y))
            y += p.height + pad
    return out, edges, {k: tuple(float(v) for v in (bounds(obs)[1] - bounds(obs)[0])) for k, obs in guns.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=tuple(guns3p.BUILD))
    ap.add_argument('--finish', default='plain')
    ap.add_argument('--beside', default='', choices=('', *guns3p.BUILD))
    ap.add_argument('--out', required=True)
    ap.add_argument('--px', type=float, default=900.0)
    ap.add_argument('--samples', type=int, default=24)
    args = ap.parse_args()
    kinds = [args.kind] + ([args.beside] if args.beside else [])
    pic, edges, sizes = sheet(kinds, args.finish, args.px, args.samples)
    pic.save(args.out)
    for kind in kinds:
        across, length, tall = sizes[kind]
        print(f'{kind}: {length:.3f} m long, {tall:.3f} tall, {across:.3f} across; open edges: '
              f'{edges[kind] or "none"}', flush=True)
    print(args.out)


if __name__ == '__main__':
    main()
