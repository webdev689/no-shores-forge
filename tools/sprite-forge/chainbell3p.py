"""The Chainbell as the forge builds it: an automatic rifle of the Dwarven guns' make, of the Thunderlock's and the
Pistolet's family (guns3p.py), brass, dark steel, oiled walnut and teal enamel, plain and gilded.

Its parts are its name's. The ball: a bronze sphere of metal pellets hung under the receiver ahead of the trigger
guard, banded in steel, a teal lens in a cog on each side, taken off whole and a full one seated to reload. The chain:
an endless chain of cups on the receiver's left side, round a small cog at the breech and a larger one at the ball's
neck, that lifts the pellets from the ball to the breech, a bright pellet in each cup of its rising run. The bell: a
short heavy barrel in an eight-sided bronze jacket cut with cooling slots, ending in a flared bell that throws them.
No flint and no pan: a spring wound by the crank wheel on its right side turns the chain. Its walnut butt, raked grip
and forestock are the Thunderlock's own, so every fist that holds the Thunderlock holds it (`guns3p.FORESTOCK`,
`guns3p.BUTT`), and it is 1.02 m from its butt plate to the bell's lip where the Thunderlock is 1.11.

Its frame is a gun's (guns3p.py): the right fist's grip at the origin, the muzzle up +Z, the belly toward +X. Its parts
are laid out in the gun's space, x its right, y ahead, z up. The ball's parts are named `ball...`, the chain's cogs
`cog...`, its cups `link...` and its pellets `pellet...`, so a reload lifts the ball away (gunplay.py) and a shot
turns the chain (fpguns.py)."""
import math

import numpy as np

import guns3p as g

BZ = g.BORE['chainbell']
MUZZLE_Y = g.MUZZLE['chainbell'][2]
# the ball: its radius, its middle (y ahead of the grip, z under it), the half width of its neck where the receiver's
# well takes it
BALL_R = 0.055
BALL_AT = (0.176, -0.012)
BALL_NECK = 0.021
BALL_FOOT = BALL_AT[1] - BALL_R - 0.0165   # the underside of its boss
BELLY = BZ - 0.0405   # the receiver's underside
SIDE = 0.0208   # the receiver's sides, each this far from the gun's middle
# the feed chain on the left side: each cog's middle (y, z) and the radius its chain runs at, the breech's and the
# ball's; the cups' pitch along it
COGS = ((0.040, BZ + 0.003, 0.0115), (0.166, BZ - 0.027, 0.0145))
PITCH = 0.0105
COG_TEETH = (8, 10)
BALL_PARTS, CHAIN_PARTS, COG_PARTS = 'ball', ('link', 'pellet'), 'cog'


def _lathe(name, profile, mat, at, sides=24):
    """A part turned about a plumb line through (x, y) `at`: `profile` its (radius, z) in order."""
    t = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    loops = [np.stack([at[0] + r * np.cos(t), at[1] + r * np.sin(t), np.full(sides, z)], 1) for r, z in profile]
    return g._rings(name, loops, mat)


def _orb(name, at, r, mat, sides=10):
    """A small ball, a pellet, its middle at gun-space point `at`."""
    x, y, z = at
    th = np.linspace(0.12, math.pi - 0.12, 6)
    return _lathe(name, [(r * math.sin(a), z + r * math.cos(a)) for a in th], mat, (x, y), sides)


def chain_path(step=PITCH, grow=0.0):
    """The chain's run round its two cogs, as (y, z) points `step` apart, from the ball's cog up the top run to the
    breech's, round it and back along the lower run; and how many of them lie on the rising top run. `grow` metres
    further out all round: its bed's outline."""
    (ya, za, ra), (yb, zb, rb) = COGS
    ra, rb = ra + grow, rb + grow
    d = np.array([ya - yb, za - zb])
    L = float(np.linalg.norm(d))
    base = math.atan2(d[1], d[0])
    off = math.acos((rb - ra) / L)   # the angle from the cogs' line to each tangent's radius

    def on(c, r, a):
        return np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a)])
    top_b, top_a = on((yb, zb), rb, base - off), on((ya, za), ra, base - off)
    low_a, low_b = on((ya, za), ra, base + off), on((yb, zb), rb, base + off)
    # the top run is the one over the cogs' line: swap if the tangent chosen lies under it
    if top_b[1] + top_a[1] < low_a[1] + low_b[1]:
        top_b, top_a, low_a, low_b, off = low_b, low_a, top_a, top_b, -off
    pts = []

    def line(a, b):
        n = max(1, int(round(float(np.linalg.norm(b - a)) / step)))
        pts.extend(a + (b - a) * k / n for k in range(n))

    def arc(c, r, a, b, far):
        a0, a1 = math.atan2(a[1] - c[1], a[0] - c[0]), math.atan2(b[1] - c[1], b[0] - c[0])
        mid = math.atan2(far[1] - c[1], far[0] - c[0])   # the arc goes round the side away from the other cog
        sweep = (a1 - a0) % (2 * math.pi)
        if abs(((a0 + sweep / 2 - mid + math.pi) % (2 * math.pi)) - math.pi) > math.pi / 2:
            sweep -= 2 * math.pi
        n = max(1, int(round(abs(sweep) * r / step)))
        pts.extend(on(c, r, a0 + sweep * k / n) for k in range(n))
    line(top_b, top_a)
    rising = len(pts)
    arc((ya, za), ra, top_a, low_a, (2 * ya - yb, 2 * za - zb))
    line(low_a, low_b)
    arc((yb, zb), rb, low_b, top_b, (2 * yb - ya, 2 * zb - za))
    return np.array(pts), rising


def _chain(name, M):
    """The feed chain on the left side: its two cogs on their hubs, a steel band round them, a cup at each pitch and
    a pellet in each cup of the rising run."""
    x0, x1 = -SIDE - 0.0062, -SIDE - 0.0008   # the chain's outer and inner faces
    mid = (x0 + x1) / 2
    pts, rising = chain_path()
    band = [(mid, y, z) for y, z in np.concatenate([pts, pts[:2]])]
    # its bed on the receiver's side: a bronze plate with a dark channel the chain runs in, so its steel reads
    obs = [g._slab(f'{name}.chainplate', [tuple(q) for q in chain_path(0.004, 0.0085)[0]], x1 - 0.0004, x1 + 0.0016,
                   M['brass']),
           g._slab(f'{name}.chainbed', [tuple(q) for q in chain_path(0.004, 0.0048)[0]], x1 - 0.0010, x1 + 0.0002,
                   M['bore'], bevel=0.0002),
           g._swept(f'{name}.linkband', band, lambda t: (0.0016, 0.0009), M['steel'])]
    for k, (y, z) in enumerate(pts):
        obs.append(g._disc(f'{name}.link{k}', (float(y), float(z)), 0.0031, x0, x1, M['steel'], n=8))
        if 0 < k < rising:
            obs.append(_orb(f'{name}.pellet{k}', (x0 - 0.0012, float(y), float(z)), 0.0030, M['brass']))
    for k, ((y, z, r), teeth, hub) in enumerate(zip(COGS, COG_TEETH, ('steel', 'teal'))):
        obs += [g._cog(f'{name}.cog{k}', (y, z), r - 0.0022, teeth, x0 + 0.0008, x1 + 0.0008, M['brass'], depth=0.26),
                g._disc(f'{name}.coghub{k}', (y, z), 0.42 * r, x0 - 0.0016, x1, M[hub])]
    return obs


def _ball(name, M):
    """The ball of pellets under the receiver: a bronze sphere on a neck, a steel band round its middle and one from
    pole to pole, a teal lens in a bronze cog on each side, and a boss at its foot to draw it off by."""
    y, z = BALL_AT
    r = BALL_R
    top = math.asin(BALL_NECK / r)
    shell = [(r * math.sin(a), z + r * math.cos(a)) for a in np.linspace(top, math.pi - 0.02, 20)]
    obs = [_lathe(f'{name}.ballshell', shell, M['brass'], (0.0, y), sides=28),
           _lathe(f'{name}.ballneck', [(BALL_NECK + 0.0026, z + r * math.cos(top) + 0.0090),
                                       (BALL_NECK + 0.0034, z + r * math.cos(top) + 0.0060),
                                       (BALL_NECK + 0.0034, z + r * math.cos(top) - 0.0010),
                                       (BALL_NECK + 0.0012, z + r * math.cos(top) - 0.0040)], M['steel'], (0.0, y)),
           _lathe(f'{name}.ballband', [(r + 0.0004, z + 0.0052), (r + 0.0016, z + 0.0040), (r + 0.0016, z - 0.0040),
                                       (r + 0.0004, z - 0.0052)], M['steel'], (0.0, y), sides=28),
           g._along_y(f'{name}.ballhoop', [(r + 0.0004, y - 0.0046), (r + 0.0013, y - 0.0034), (r + 0.0013, y + 0.0034),
                                           (r + 0.0004, y + 0.0046)], M['steel'], at=(0.0, z), sides=28),
           _lathe(f'{name}.ballboss', [(0.0150, z - r + 0.0040), (0.0150, z - r - 0.0030), (0.0105, z - r - 0.0060),
                                       (0.0105, z - r - 0.0105), (0.0128, z - r - 0.0120), (0.0128, z - r - 0.0150),
                                       (0.0060, z - r - 0.0165)], M['brass'], (0.0, y), sides=16)]
    for side, tag in ((1.0, 'R'), (-1.0, 'L')):
        a, b = sorted((side * (r - 0.0058), side * (r + 0.0010)))
        c, d = sorted((side * (r - 0.0040), side * (r + 0.0026)))
        obs += [g._cog(f'{name}.balleye{tag}', (y, z), 0.0235, 12, a, b, M['brass'], depth=0.2),
                g._disc(f'{name}.balllens{tag}', (y, z), 0.0138, c, d, M['teal'])]
    return obs


def _slots(name, M, r):
    """The jacket's cooling slots: four along each of its upper and side flats, dark."""
    obs = []
    for t, turn in enumerate((45.0, -45.0, 90.0, -90.0)):
        for k, y in enumerate((0.266, 0.312, 0.358, 0.404)):
            obs.append(g._slab(f'{name}.slot{t}{k}', [(y, BZ + r - 0.0012), (y + 0.031, BZ + r - 0.0012),
                                                      (y + 0.031, BZ + r + 0.0004), (y, BZ + r + 0.0004)],
                               -0.0034, 0.0034, M['bore'], bevel=0.0002, turn=turn, about=BZ))
    return obs


def _bell(name, M):
    """The bell at the muzzle: bronze, a throat ringed behind it, flared to a rolled lip, its mouth dark; a fin swept
    back off each side and the front sight a blade on its throat."""
    y1 = MUZZLE_Y
    flare = [(0.0146, y1 - 0.087), (0.0166, y1 - 0.083), (0.0166, y1 - 0.074), (0.0156, y1 - 0.071),
             (0.0162, y1 - 0.058), (0.0182, y1 - 0.044), (0.0218, y1 - 0.030), (0.0272, y1 - 0.017),
             (0.0338, y1 - 0.007), (0.0384, y1 - 0.003), (0.0400, y1 - 0.0016), (0.0400, y1), (0.0372, y1 + 0.0008)]
    return ([g._along_y(f'{name}.bell', flare, M['brass'], at=(0.0, BZ), sides=28),
             g._along_y(f'{name}.bore', [(0.0340, y1 - 0.0010), (0.0340, y1 + 0.0014)], M['bore'], at=(0.0, BZ),
                        sides=24),
             g._slab(f'{name}.frontsight', [(y1 - 0.046, BZ + 0.0172), (y1 - 0.060, BZ + 0.0158),
                                            (y1 - 0.056, BZ + 0.0236), (y1 - 0.048, BZ + 0.0244)],
                     -0.0011, 0.0011, M['brass'], bevel=0.0003)]
            + g._fins(f'{name}.bellfin', y1 - 0.082, y1 - 0.040, 0.0164, 0.0120, BZ, M['brass'], turns=(90.0, -90.0),
                      thick=0.0016))


def _wheel(name, M):
    """The crank wheel on the right side that winds the spring: a bronze cog on a steel plate, a teal hub, its crank
    a steel arm with a bronze knob; and the port the spent air leaves by, dark, ahead of it."""
    y, z = 0.098, BZ - 0.010
    x = SIDE
    knob = (y + 0.0185, z + 0.0075)
    plate = [(-0.012, z + 0.001), (0.004, z + 0.0125), (0.060, z + 0.0150), (0.150, z + 0.0140), (0.226, z + 0.0080),
             (0.238, z - 0.001), (0.226, z - 0.0105), (0.150, z - 0.0165), (0.060, z - 0.0175), (0.004, z - 0.0135)]
    return [g._slab(f'{name}.sideplate', plate, x - 0.001, x + 0.0010, M['brass']),
            g._disc(f'{name}.wheelplate', (y, z), 0.0300, x - 0.001, x + 0.0016, M['steel'], n=24),
            g._cog(f'{name}.wheel', (y, z), 0.0272, 14, x + 0.0012, x + 0.0048, M['brass']),
            g._disc(f'{name}.wheelhub', (y, z), 0.0086, x + 0.0030, x + 0.0066, M['teal']),
            g._slab(f'{name}.crank', [(y - 0.004, z - 0.0030), (knob[0] + 0.001, knob[1] - 0.0034),
                                      (knob[0] + 0.003, knob[1] + 0.0020), (y - 0.002, z + 0.0034)],
                    x + 0.0048, x + 0.0068, M['steel'], bevel=0.0004),
            g._disc(f'{name}.crankknob', knob, 0.0036, x + 0.0060, x + 0.0170, M['brass'], n=12),
            g._slab(f'{name}.port', [(0.176, BZ - 0.0030), (0.222, BZ - 0.0030), (0.222, BZ + 0.0105),
                                     (0.176, BZ + 0.0105)], x - 0.001, x + 0.0005, M['bore'], bevel=0.0002),
            g._slab(f'{name}.portlip', [(0.172, BZ + 0.0105), (0.226, BZ + 0.0105), (0.226, BZ + 0.0135),
                                        (0.172, BZ + 0.0135)], x - 0.001, x + 0.0022, M['brass'], bevel=0.0004)]


def build(finish='plain', name='chainbell'):
    """The Chainbell in its own frame: every part an object named `<name>.<part>`."""
    M = g.materials_of(finish)
    bz, at = BZ, (0.0, BZ)
    jacket = 0.0215
    obs = _bell(name, M) + [
        # the barrel, short and heavy, in its eight-sided bronze jacket from the receiver to past the left fist
        g._along_y(f'{name}.barrel', [(0.0150, 0.236), (0.0140, MUZZLE_Y - 0.084)], M['steel'], at=at),
        g._along_y(f'{name}.jacket', [(jacket, 0.250), (jacket, 0.452)], M['brass'], 'octagon', at, sides=8),
        g._along_y(f'{name}.jacketfoot', [(0.0226, 0.243), (0.0240, 0.2465), (0.0240, 0.2535), (0.0226, 0.257)],
                   M['brass'], at=at),
        g._along_y(f'{name}.jackethead', [(0.0226, 0.445), (0.0240, 0.4485), (0.0240, 0.4555), (0.0170, 0.461)],
                   M['brass'], at=at),
        g._along_y(f'{name}.band', [(0.0150, 0.512), (0.0168, 0.5145), (0.0168, 0.5225), (0.0150, 0.525)], M['brass'],
                   at=at),
        # the focus ring behind the bell, where the conduits end, a teal gem in a bronze cup on its top
        g._along_y(f'{name}.focus', [(0.0144, 0.556), (0.0166, 0.5585), (0.0166, 0.5735), (0.0144, 0.576)], M['brass'],
                   at=at),
        g._cylinder(f'{name}.focuscup', (0.0, 0.566, bz + 0.0156), (0.0, 0.566, bz + 0.0188), 0.0031, M['brass']),
        g._gem(f'{name}.focusgem', (0.0, 0.566, bz + 0.0208), 0.0026, M['teal']),
        # the receiver: a steel box, a bronze cover over its top with the Dwemer spine stepped along it, a ring sight
        # at its rear and the resonance gem in a cup at its front
        g._body(f'{name}.receiver', [(0.246, bz + 0.0210, BELLY, SIDE - 0.0004), (0.110, bz + 0.0210, BELLY - 0.0005,
                                                                                 SIDE),
                                     (-0.018, bz + 0.0200, BELLY, SIDE - 0.0002), (-0.040, bz + 0.0110, bz - 0.0390,
                                                                                   0.0186)], M['steel'], p=7.0),
        g._body(f'{name}.cover', [(0.214, bz + 0.0246, bz + 0.0190, 0.0166), (0.004, bz + 0.0246, bz + 0.0190, 0.0166),
                                  (-0.026, bz + 0.0222, bz + 0.0150, 0.0150)], M['brass'], p=5.0),
        g._spine(f'{name}.spine', 0.052, 0.192, bz + 0.0246, bz, 3, M['brass']),
        g._cylinder(f'{name}.cup', (0.0, 0.230, bz + 0.0204), (0.0, 0.230, bz + 0.0250), 0.0046, M['brass']),
        g._gem(f'{name}.gem', (0.0, 0.230, bz + 0.0274), 0.0035, M['teal']),
        # the well the ball's neck seats in, under the receiver
        _lathe(f'{name}.well', [(BALL_NECK + 0.0052, BELLY + 0.0010), (BALL_NECK + 0.0064, BELLY - 0.0015),
                                (BALL_NECK + 0.0064, BELLY - 0.0065), (BALL_NECK + 0.0040, BELLY - 0.0085)],
               M['brass'], (0.0, BALL_AT[0])),
        # the walnut: the butt and the raked grip, the Thunderlock's own, and the forestock under the jacket
        g._body(f'{name}.butt', g.BUTT_ROWS, M['stock'], p=2.3),
        g._along_grip(f'{name}.grip', 'chainbell', [(0.068, 0.0190, 0.0190, 0.0158), (0.030, 0.0192, 0.0192, 0.0160),
                                                    (-0.010, 0.0199, 0.0198, 0.0166), (-0.040, 0.0199, 0.0196, 0.0165),
                                                    (-0.055, 0.0204, 0.0199, 0.0168), (-0.060, 0.0207, 0.0201, 0.0170)],
                      M['stock']),
        g._body(f'{name}.forestock', [(0.502, bz - 0.0060, bz - 0.0360, 0.0140), (0.472, bz - 0.0050, bz - 0.0460,
                                                                                  0.0164),
                                      (0.430, bz - 0.0040, bz - 0.0520, 0.0176), (0.380, bz - 0.0040, bz - 0.0520,
                                                                                  0.0176),
                                      (0.300, bz - 0.0040, bz - 0.0500, 0.0172), (0.252, bz - 0.0020, bz - 0.0455,
                                                                                  0.0178)], M['stock'], p=2.8),
        # the bronze furniture: the nose cap, the grip cap and the butt plate
        g._body(f'{name}.nosecap', [(0.514, bz - 0.0080, bz - 0.0300, 0.0112),
                                    (0.506, bz - 0.0050, bz - 0.0362, 0.0145),
                                    (0.499, bz - 0.0045, bz - 0.0372, 0.0147)], M['brass'], p=5.0),
        g._along_grip(f'{name}.gripcap', 'chainbell', [(-0.059, 0.0209, 0.0203, 0.0172),
                                                       (-0.064, 0.0204, 0.0198, 0.0168),
                                                       (-0.069, 0.0150, 0.0146, 0.0122)], M['brass'], p=5.0),
        g._body(f'{name}.buttplate', [(-0.3245, bz - 0.0085, bz - 0.1295, 0.0216),
                                      (-0.3290, bz - 0.0088, bz - 0.1300, 0.0215),
                                      (-0.3310, bz - 0.0105, bz - 0.1280, 0.0200)], M['brass'], p=2.3),
    ]
    obs += g._peep(name, 0.010, bz + 0.0246, 0.0040, 0.0009, M['brass'])
    for k, y in enumerate((0.238, -0.014)):   # a bronze band round the receiver at its front and behind its cover
        top = bz + (0.0218 if k == 0 else 0.0206)
        obs.append(g._body(f'{name}.strap{k}', [(y + 0.006, top, BELLY - 0.0008, SIDE + 0.0008),
                                                (y, top + 0.0004, BELLY - 0.0012, SIDE + 0.0012),
                                                (y - 0.006, top, BELLY - 0.0008, SIDE + 0.0008)], M['brass'], p=7.0))
    obs += _slots(name, M, jacket * math.cos(math.pi / 8))
    # the conduits from the jacket's head to the focus ring, standing off the barrel on a clamp
    obs += g._conduits(f'{name}.conduit', 0.458, 0.5585, 0.0146, 0.0142, bz, M['brass'], 0.0019, clamps=(0.4925,))
    for side in (1.0, -1.0):   # a Dwemer cog round a teal gem on each side of the butt
        tag = 'R' if side > 0 else 'L'
        a, b = sorted((side * 0.0204, side * 0.0230))
        c, d = sorted((side * 0.0212, side * 0.0240))
        obs += [g._cog(f'{name}.buttcog{tag}', (-0.252, bz - 0.064), 0.0125, 10, a, b, M['brass']),
                g._disc(f'{name}.buttgem{tag}', (-0.252, bz - 0.064), 0.0066, c, d, M['teal'])]
    obs += _chain(name, M) + _wheel(name, M) + _ball(name, M)
    # the trigger guard: a bronze strap from the ball's well back along the belly, its bow round the trigger to the
    # grip's front
    up, front = g._grip_axis('chainbell')
    end = up * 0.040 + front * 0.0195
    guard = [(0.118, BELLY - 0.0002), (0.078, BELLY - 0.0002), (0.070, 0.0430), (0.063, 0.0345), (0.054, 0.0280),
             (0.043, 0.0255), (0.034, 0.0280), (float(end[0]), float(end[1]))]
    obs.append(g._swept(f'{name}.guard', [(0.0, y, z) for y, z in guard], lambda t: (0.0034, 0.0013), M['brass']))
    obs.append(g._swept(f'{name}.trigger', [(0.0, 0.050, BELLY + 0.0005), (0.0, 0.049, 0.0440), (0.0, 0.046, 0.0375),
                                            (0.0, 0.041, 0.0335)], lambda t: (0.0011, 0.0018 - 0.0008 * t), M['steel']))
    return obs


def part_of(ob_name):
    """An object's part, by its name's last piece: 'ball' (lifted away in a reload), 'chain' (its cups and pellets,
    run along with a shot), 'cog0' or 'cog1' (turned with it), or 'gun'."""
    part = ob_name.rsplit('.', 1)[-1]
    if part.startswith(BALL_PARTS):
        return 'ball'
    if part.startswith(COG_PARTS):
        return f'cog{part[-1]}'
    if part.startswith(CHAIN_PARTS) and part != 'linkband':
        return 'chain'
    return 'gun'
