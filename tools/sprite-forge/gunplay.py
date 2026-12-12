"""The guns' moves (guns3p.py): the Thunderlock in both fists, the Pistolet in the right, and a brace of Pistolets, one
in each. Daggerfall has no gun, so each move is keyed in body space, as the idle and the walk are, the same in every
view.

- The Thunderlock is carried at port arms, across the body, its muzzle up past the left shoulder (`gunready`,
  `gunwalk`). The shot (`gunshot`) brings it down to the right shoulder, aims, fires, kicks back and up, and settles.
  The reload (`gunreload`) brings it across the hip on the left fist while the right winds the coil, as the lore says.
- The Pistolet is held out before the chest, the forearm all but level, the muzzle up and ahead (`pistolready`,
  `pistolwalk`). The shot (`pistolshot`) turns the right shoulder to the foe, aims down the straight arm, fires, flips
  up to the shoulder and comes back. The reload (`pistolreload`) brings it before the chest while the left fist rams
  the pellet home.
- A brace is held out before the chest in both fists (`braceready`, `bracewalk`) and fired right then left
  (`braceshot`), the chest turning to each shot.
- The Chainbell (chainbell3p.py) is carried as the Thunderlock is, in the Thunderlock's own moves (`gunready`,
  `gunwalk`, `gunrun`): its butt and forestock are the Thunderlock's. Its fire is its own (`bellshot`): brought down
  to the shoulder and held there, leant into, firing and firing again while the trigger is held, each shot a short
  kick; frames 2 to 5 are two shots and go round. Its reload is its own too (`bellreload`): the gun held across the
  body on the right fist while the left draws the spent ball off by the boss at its foot, takes a full one at the
  left hip and seats it.
- At a sprint each is carried as it is held at the ready, on the captured run (poses.py `captured`): the Thunderlock at
  port arms (`gunrun`), a Pistolet up by the right shoulder with the left arm pumping (`pistolrun`), a brace up by both
  (`bracerun`), each Pistolet held out clear of the body. The hold rides the chest, a Pistolet taking half its lean
  and turn, the Thunderlock all of it, so its barrel lies across the chest as at the ready, as it does at the walk;
  with the Thunderlock in both fists the sprinter's shoulders are held square and the gun rides higher on the chest,
  clear of the knees driven up under it. A crossbow is carried at
  port arms in its own sprint (`xbowrun`): its stock through the right fist behind the lock, its butt by the right
  hip, its prod up by the left shoulder over the left fist (`xbow`).

A key is where the gun's grip is, the way its muzzle points and the way its top faces. The fist is solved onto the
grip, closed round it (guns3p.py `RAKE`), and the gun is laid where the fist holds it, so it never floats off
the hand. A Pistolet held up (at rest, walking, at a sprint) is keyed by the arm instead (`arm_hold`): the upper
arm's way, the muzzle's and the top's, the fist square to the grip, the wrist cocked a little toward the thumb and the
forearm running on from it, so the hand is never bent to the gun. The left fist holds the Thunderlock's forestock.
A shot's flash at the muzzle goes to the gear as `flash` (guns3p.py `gunner`), what the left hand holds as `off`.

Points and ways are in body space, as poses.py's: the ground under the body, +X its left, -Y ahead, +Z up."""
import math

from mathutils import Matrix, Quaternion, Vector

import guns3p
import poses
import rig

RIFLE = {'gunready': 1, 'gunwalk': 4, 'gunshot': 6, 'gunreload': 4, 'gunrun': 4}
BELL = {'bellshot': 6, 'bellreload': 6}   # the Chainbell's own; it is carried in the Thunderlock's
CARRIED = ('gunready', 'gunwalk', 'gunrun')   # a rifle's carry, the Thunderlock's and the Chainbell's
PISTOL = {'pistolready': 1, 'pistolwalk': 4, 'pistolshot': 6, 'pistolreload': 4, 'pistolrun': 4}
BRACE = {'braceready': 1, 'bracewalk': 4, 'braceshot': 6, 'bracerun': 4}
XBOW = {'xbowrun': 4}   # the crossbow's sprint: a gun's move, so no other weapon is drawn in it
RUNS = ('gunrun', 'pistolrun', 'bracerun', 'xbowrun')   # the sprints
GUNPLAY = {**RIFLE, **PISTOL, **BRACE, **XBOW, **BELL}
FLASH = {'thunderlock': 2, 'pistolet': 1, 'chainbell': 1}   # the flash's size at each gun's muzzle (gear.py SPARKS)
POLE_R, POLE_L = (-1.0, 0.4, -0.6), (1.0, 0.4, -0.6)

# the stances: an alert stand, the left foot a little ahead; the rifleman bladed to the shot, the right shoulder back
# and the cheek down on the stock; the duellist side on, the right shoulder to the foe
READY = {'pelvis': (0, 0, -6), 'spine': (4, 0, -2), 'chest': (2, 0, -6), 'neck': (4, 0, 4), 'head': (-6, 2, 4),
         'thigh_L': (-10, -6, -8), 'shin_L': (8, 0, 0), 'foot_L': (2, 0, 8),
         'thigh_R': (8, 8, 12), 'shin_R': (10, 0, 0), 'foot_R': (2, 0, -10)}
AIM = {'pelvis': (0, 0, -16), 'spine': (6, 0, -10), 'chest': (4, 0, -16), 'neck': (10, 0, 18), 'head': (2, 10, 20),
       'thigh_L': (-20, -8, -14), 'shin_L': (14, 0, 0), 'foot_L': (6, 0, 12),
       'thigh_R': (14, 10, 22), 'shin_R': (12, 0, 0), 'foot_R': (2, 0, -16), 'clav_R': (0, 0, 6)}
DUEL = {'pelvis': (0, 0, 14), 'spine': (2, 0, 8), 'chest': (2, 0, 12), 'neck': (4, 0, -14), 'head': (-6, 0, -16),
        'thigh_R': (-18, 8, 10), 'shin_R': (10, 0, 0), 'foot_R': (4, 0, -6),
        'thigh_L': (12, -8, -16), 'shin_L': (8, 0, 0), 'foot_L': (2, 0, 14)}
FREE_L = {'clav_L': (0, -6, 0), 'uarm_L': (4, -12, 0), 'farm_L': (-12, 0, 8)}   # the left arm hanging, as the idle's
HIP_L = {'clav_L': (0, -4, 0), 'uarm_L': (16, -30, -10), 'farm_L': (-70, 0, 10)}   # the duellist's, back off the hip

# the Thunderlock: (the grip, the muzzle's way, the top's way). Port arms: the right fist low before the right hip, the
# muzzle up past the left shoulder and a little ahead, the top toward the chest: its trigger to the front, as drill's
PORT = ((-0.13, -0.24, 1.04), (0.55, -0.22, 0.81), (0.0, 1.0, -0.1))
# the shot: lowered toward the aim, aimed with the butt in the right shoulder's pocket, fired, kicked back and up,
# steadied and lowered again. An aimed key is (None, how far the muzzle is raised in degrees, how far the gun is
# thrust back in metres); its grip follows from the pocket
SHOT = [((-0.16, -0.37, 1.22), (0.22, -0.90, 0.38), (0.0, -0.4, 1.0)), (None, 1.0, 0.0), (None, 1.0, 0.03),
        (None, 14.0, 0.06), (None, 4.0, 0.01), ((-0.18, -0.36, 1.16), (0.35, -0.75, 0.56), (0.0, -0.6, 1.0))]
SHOT_LEAN = [0, 0, -2, -6, -2, 0]   # the chest rocked back by the kick, degrees
AIM_WAY = (0.08, -1.0, 0.0)   # the aim, a little across the body so the barrel is never quite end on
POCKET = (0.05, -0.07, -0.02)   # the butt's place in the chest's frame from the right shoulder: in, ahead, down
# the reload: the gun brought across the body from the right hip, its muzzle up toward the left shoulder, on the left
# fist; the right fist on the grip, then on the coil's crank above and below its middle (the gun's own frame), then
# back to the grip
RELOAD = ((-0.12, -0.28, 1.04), (0.75, -0.40, 0.52), (0.0, 0.2, 1.0))
CRANK = [None, (-0.17, -0.06, 0.22), (-0.045, -0.06, 0.245), None]
RELOAD_LIFT = [0.0, 0.03, 0.03, 0.06]
# the Pistolet up by the right shoulder, its muzzle to the sky, its hammer toward the face: where a shot and a reload
# raise it, and its sprint's carry
HIGH = ((-0.31, -0.16, 1.30), (-0.12, -0.22, 0.97), (0.0, 1.0, 0.1))
# a Pistolet held up (at rest, walking, at a sprint) is keyed by the arm that holds it: (the upper arm's way from the
# shoulder, the muzzle's way, the top's way), body space on the standing chest. The fist lies square to the grip as the
# rake sets it, the wrist cocked a little toward the thumb (`WRIST_COCK`), the forearm running on from it, so the elbow
# is where the upper arm puts it and the hand is never bent to the gun (`arm_hold`).
# At rest and walking: out before the chest at its height, the elbow by the ribs and a little ahead, the forearm all
# but level, the muzzle up and ahead
HELD_ARM = ((-0.35, -0.35, -0.87), (-0.06, -0.74, 0.67), (0.0, 1.0, 0.1))
# the duellist's shot: brought down, aimed down the straight arm (None: the grip at the arm's reach from the shoulder),
# fired, flipped up by the kick, steadied and raised again. Each: (the key, how far the muzzle is raised, degrees)
PISTOL_SHOT = [(((-0.30, -0.36, 1.40), (-0.05, -0.62, 0.78), (0.0, 0.8, 0.6)), 0.0), (None, 2.0), (None, 4.0),
               (None, 34.0), (None, 6.0), (HIGH, 0.0)]
REACH = (0.03, -0.62, -0.02)   # the aimed grip from the right shoulder, in body space: the arm all but straight
PISTOL_SPLAY = 0.06   # the aimed muzzle's way out past its own shoulder, so the barrel is never quite end on
# the reload: before the chest, the muzzle up; the left fist above the muzzle with the rod, down onto it, and away
LOADING = ((-0.14, -0.22, 1.02), (0.10, -0.45, 0.89), (0.0, 1.0, 0.0))
RAM = [0.16, 0.10, 0.02, None]   # the left fist this far over the muzzle, or let go
# a brace: the right up by its shoulder, the left by its own a little lower and further out, so the two are not
# mirrors; the shot fires the right and then the left, the chest turning to each
HIGH_L = ((0.33, -0.20, 1.26), (0.16, -0.26, 0.95), (0.0, 1.0, 0.1))
# a brace's left, at rest and walking: further out than the right, so the two are not mirrors
HELD_ARM_L = ((0.42, -0.34, -0.84), (0.12, -0.76, 0.64), (0.0, 1.0, 0.1))
BRACE_SHOT = [('aim', 'high', 14), ('fire', 'high', 16), ('kick', 'down', 2), ('high', 'fire', -16),
              ('high', 'kick', -14), ('high', 'high', 0)]
BRACE_SWAY = (0.03, 0.0, -0.03, 0.0)   # each fist's sway fore (-Y) and aft through the walk, against the stride
WALK_LIFT = (0.0, 0.015, 0.0, 0.015)   # and its rise on each passing step


def _stance(extra, yaw, turn=0.0, lean=0.0):
    rot = dict(extra)
    c = rot.get('chest', (0, 0, 0))
    rot['chest'] = (c[0] + lean, c[1], c[2] + turn)
    return poses.stance(rot, yaw)


def _walk_legs(frame):
    legs = poses.WALK_LEGS[frame % 2] if frame < 2 else poses._mirror_legs(poses.WALK_LEGS[frame % 2])
    lead_left = frame in (0, 1)
    return {**legs, 'pelvis': (0, 0, -5 if lead_left else 5), 'spine': (8, 0, 0),
            'chest': (3, 0, 3 if lead_left else -3), 'neck': (6, 0, 0), 'head': (-8, 0, 0)}


def _swing_l(frame):
    """The free left arm through the walk, as poses.py's walk swings it."""
    swing = (16 if frame == 0 else -16 if frame == 2 else 0)
    return {'clav_L': (0, -6, 0), 'uarm_L': (swing, -15, 0), 'farm_L': (-16, 0, 8)}


def _ways(aim, top):
    aim = Vector(aim).normalized()
    top = Vector(top)
    return aim, (top - top.project(aim)).normalized()


def gun_at(p, side, at, aim, top, pole, hold=True, kind='thunderlock', thumb_up=False):
    """The gun with its grip at `at` (body space), its muzzle along `aim` and its top toward `top`, as the gear's
    frame; the `side` fist closed round its grip (`hold`), the grip held where the fist holds it, its thumb up the
    grip toward the barrel with `thumb_up` (poses.py `grip`)."""
    aim, top = _ways(aim, top)
    r = math.radians(guns3p.rake(kind))
    up_grip = top * math.cos(r) + aim * math.sin(r)   # up the raked grip, toward the barrel
    R = poses.root_matrix(p)
    if hold:
        at_w, _, _ = poses.grip(p, side, tuple(at), tuple(up_grip), pole, knuckles=tuple(aim), thumb_up=thumb_up)
    else:
        at_w = R @ Vector(at)
    rot = R.to_3x3()
    return poses.frame_matrix(at_w, rot @ aim, rot @ -top)


def to_body(p, w):
    """A world point in body space."""
    return poses.root_matrix(p).inverted() @ Vector(w)


FORE_SLIDE = (0.0, -0.03, -0.06, -0.09)   # how far back along the forestock the left fist may slide to reach it


STRAIGHTEN = 6   # rounds of turning the left fist onto its forearm and solving the arm again


def _hold_forestock(p, M, port=False):
    """The left fist on the Thunderlock's forestock, its wrist under it: as far out along it as the arm reaches. At
    port arms the fist turns about the forestock onto its forearm's line, so the wrist does not fold back."""
    rot = poses.root_matrix(p).inverted().to_3x3()
    aim, belly = Vector(M.col[2][:3]), Vector(M.col[0][:3])
    shoulder = p.world()['uarm_L'].translation
    for back in FORE_SLIDE:
        at = M @ (Vector(guns3p.FORESTOCK) + Vector((0.0, 0.0, back)))
        if (at + belly * poses.FIST - shoulder).length <= rig.reach('L'):
            break
    knuckles, haft = rot @ -belly, rot @ aim
    for _ in range(STRAIGHTEN if port else 1):
        poses.grip(p, 'L', tuple(to_body(p, at)), tuple(haft), POLE_L, knuckles=tuple(knuckles))
        W = p.world()
        fore = rot @ (W['hand_L'].translation - W['farm_L'].translation)
        fore -= fore.project(haft)
        if fore.length < 1e-6:
            break
        knuckles = fore.normalized()
    return at


def _flash(M, kind, yaw):
    """The flash at the muzzle, a little out ahead of it."""
    at = M @ Vector(guns3p.MUZZLE[kind]) + Vector(M.col[2][:3]) * 0.06
    return Matrix.Translation(at) @ Matrix.Rotation(math.radians(yaw), 4, 'Z'), FLASH[kind]


def _raised(aim, top, deg):
    """The muzzle raised `deg` degrees about the gun's own across."""
    aim, top = _ways(aim, top)
    R = Matrix.Rotation(math.radians(deg), 3, aim.cross(top))
    return R @ aim, R @ top


def _in_chest(p, joint, off):
    """A point `off` from `joint`, in the chest's frame, in body space."""
    W = p.world()
    return to_body(p, W[joint].translation + W['chest'].to_3x3() @ Vector(off))


FISTS = {'L': True, 'R': True}


WRIST_COCK = 15.0   # degrees a held-up Pistolet's fist is cocked toward the thumb off the forearm's line, to raise it
CHEST_TURN = 0.5   # the share of the chest's lean and turn a pistol takes: the muzzle stays up as the body leans in
# the Thunderlock takes all of it: its long barrel kept up as the sprint's chest leans in would pass back through it
RIFLE_TURN = 1.0


def _on_chest(p, key, yaw, share=CHEST_TURN):
    """A ready hold (grip, muzzle's way, top's way, body space) carried by the chest: where it sits on the standing
    chest (READY), laid on `p`'s; its ways turned `share` of the chest's own turn."""
    q = _stance(READY, yaw)
    Rp, Rq = poses.root_matrix(p), poses.root_matrix(q)
    move = Rp.inverted() @ p.world()['chest'] @ q.world()['chest'].inverted() @ Rq
    at, aim, top = key
    rot = Quaternion().slerp(move.to_quaternion(), share).to_matrix()
    return tuple(move @ Vector(at)), tuple(rot @ Vector(aim)), tuple(rot @ Vector(top))


def arm_hold(p, side, arm, yaw, share=CHEST_TURN, sway=0.0, lift=0.0):
    """A Pistolet up in the `side` fist, keyed by the arm (`HELD_ARM`): its ways turned `share` of the chest's turn
    from the standing chest's, as `_on_chest`'s, laid from wherever the move carries the shoulder; the elbow carried
    `sway` metres fore and `lift` up (a walk's). The fist lies square to the grip as the rake (guns3p.RAKE) sets it
    under the muzzle, the forearm runs on from it bent `WRIST_COCK` back from the thumb, and the elbow and the wrist
    follow from the arm's own lengths. Gives the gun's key (grip, muzzle's way, top's way) and the pole that bends
    the elbow where the arm puts it, for `pistol_at`."""
    q = _stance(READY, yaw)
    Rp, Rq = poses.root_matrix(p), poses.root_matrix(q)
    move = Rp.inverted() @ p.world()['chest'] @ q.world()['chest'].inverted() @ Rq
    rot = Quaternion().slerp(move.to_quaternion(), share).to_matrix()
    upper, aim, top = (rot @ Vector(v) for v in arm)
    a, b = rig.offset(f'farm_{side}').length, rig.offset(f'hand_{side}').length
    upper = (upper.normalized() + Vector((0.0, -sway / a, lift / a))).normalized()
    aim = aim.normalized()
    top = (top - top.project(aim)).normalized()
    r, c = math.radians(guns3p.rake('pistolet')), math.radians(WRIST_COCK)
    fist = aim * math.cos(r) - top * math.sin(r)
    fore = aim * math.cos(r + c) - top * math.sin(r + c)
    shoulder = Rp.inverted() @ p.world()[f'uarm_{side}'].translation
    elbow = shoulder + upper * a
    wrist = elbow + fore * b
    line = (wrist - shoulder).normalized()
    pole = (elbow - shoulder) - (elbow - shoulder).project(line)
    return (tuple(wrist + fist * poses.FIST), tuple(aim), tuple(top)), tuple(pole)


def pistol_at(p, side, arm, yaw, share=CHEST_TURN, sway=0.0, lift=0.0):
    """The Pistolet in the `side` fist as `arm_hold` keys it, its thumb up the grip."""
    key, pole = arm_hold(p, side, arm, yaw, share, sway, lift)
    return gun_at(p, side, *key, pole, kind='pistolet', thumb_up=True)


# ---- the Thunderlock

def gunready(frame, view, yaw):
    p = _stance(READY, yaw)
    M = gun_at(p, 'R', *PORT, POLE_R)
    _hold_forestock(p, M, port=True)
    return p, {'axe': M, 'fist': dict(FISTS)}


RIFLE_SWAY = (0.0, 0.0, -0.03, 0.0)   # the Thunderlock's sway through the walk: out ahead on a stride, never back


def gunwalk(frame, view, yaw):
    """The walk at port arms, the gun carried on the chest as it turns with the stride, so it lies as clear of it as
    at the ready."""
    p = _stance(_walk_legs(frame), yaw)
    (x, y, z), aim, top = PORT
    lift, sway = (0.0, 0.015, 0.0, 0.015)[frame], RIFLE_SWAY[frame]
    M = gun_at(p, 'R', *_on_chest(p, ((x, y + sway, z + lift), aim, top), yaw, RIFLE_TURN), POLE_R)
    _hold_forestock(p, M, port=True)
    return p, {'axe': M, 'fist': dict(FISTS)}


def aimed(p, raise_deg, back):
    """The Thunderlock's grip, muzzle and top aimed: its butt in the right shoulder's pocket, its muzzle `raise_deg`
    up, thrust back `back` metres by the kick."""
    aim, top = _raised(AIM_WAY, (0.0, 0.0, 1.0), raise_deg)
    butt = _in_chest(p, 'uarm_R', POCKET) - aim * back
    bx, _, bz = guns3p.BUTT
    at = butt + aim * -bz + top * bx
    return tuple(at), tuple(aim), tuple(top)


def gunshot(frame, view, yaw):
    p = _stance(AIM, yaw, lean=SHOT_LEAN[frame])
    key = SHOT[frame]
    if key[0] is None:
        key = aimed(p, key[1], key[2])
    M = gun_at(p, 'R', *key, POLE_R)
    _hold_forestock(p, M)
    gear = {'axe': M, 'fist': dict(FISTS)}
    if frame == 2:
        gear['flash'] = _flash(M, 'thunderlock', yaw)
    return p, gear


def gunreload(frame, view, yaw):
    p = _stance({**READY, 'spine': (8, 0, -2), 'chest': (6, 0, -10), 'neck': (14, 0, 12), 'head': (6, 4, 10)}, yaw)
    (x, y, z), aim, top = RELOAD
    lift = RELOAD_LIFT[frame]
    crank = CRANK[frame]
    M = gun_at(p, 'R', (x, y, z + lift), aim, top, POLE_R, hold=crank is None)
    _hold_forestock(p, M)
    if crank is not None:   # the right fist on the crank, the gun on the left
        side = Vector(M.col[1][:3])
        at = to_body(p, M @ Vector(crank))
        rot = poses.root_matrix(p).inverted().to_3x3()
        poses.grip(p, 'R', tuple(at), tuple(rot @ -side), POLE_R)
    return p, {'axe': M, 'fist': dict(FISTS)}


# the sprint with the Thunderlock in both fists: the shoulders kept square, as a rifleman's are, so the gun across the
# chest rides the stride and never swings with it. Each frame's chest keeps this share of its own roll and twist off
# the sprint's mean, the rest taken out at the spine; the head keeps its captured gaze
RUN_SWAY = 0.35
_RUN_MEAN = []
# and it rides higher on the chest than at the ready, the right fist up by the lower ribs and a little out, so the
# knee driven up under it never meets the stock
RUN_PORT = ((-0.13, -0.28, 1.26), PORT[1], PORT[2])


def _run_mean():
    """The captured sprint's chest (body space), its turns averaged over the sprint's frames."""
    if not _RUN_MEAN:
        qs = []
        for f in range(RIFLE['gunrun']):
            p = poses.captured('run', f, 0.0)
            q = (poses.root_matrix(p).to_3x3().inverted() @ p.world()['chest'].to_3x3()).to_quaternion()
            qs.append(q if not qs or q.dot(qs[0]) >= 0 else -q)
        mean = Quaternion((sum(q.w for q in qs), sum(q.x for q in qs), sum(q.y for q in qs), sum(q.z for q in qs)))
        mean.normalize()
        _RUN_MEAN.append(mean)
    return _RUN_MEAN[0]


def _squared(p, keep=RUN_SWAY):
    """`p`'s chest brought `1 - keep` of the way to the sprint's mean, turned at the spine, the head's gaze kept."""
    W = p.world()
    R = poses.root_matrix(p).to_3x3()
    chest = (R.inverted() @ W['chest'].to_3x3()).to_quaternion()
    mean = _run_mean()
    target = mean.slerp(chest if chest.dot(mean) >= 0 else -chest, keep)
    turn = R @ (target @ chest.inverted()).to_matrix() @ R.inverted()
    head = W['head'].to_3x3()
    p.quat['spine'] = (W['pelvis'].to_3x3().inverted() @ turn @ W['spine'].to_3x3()).to_quaternion()
    p.quat['head'] = (p.world()['neck'].to_3x3().inverted() @ head).to_quaternion()
    return p


def gunrun(frame, view, yaw):
    """The sprint at port arms, the shoulders square."""
    p = _squared(poses.captured('run', frame, yaw))
    M = gun_at(p, 'R', *_on_chest(p, RUN_PORT, yaw, RIFLE_TURN), POLE_R)
    _hold_forestock(p, M, port=True)
    return p, {'axe': M, 'fist': dict(FISTS)}


# ---- the Chainbell

# its fire: brought down toward the aim, then held in the shoulder: (None, the muzzle's rise in degrees, how far it is
# thrust back in metres), as the Thunderlock's aimed keys. Frames 2 to 5 fire twice and go round while the trigger is
# held: a shot, its kick, a shot, its kick, each kick a short one
BELL_SHOT = [SHOT[0], (None, 0.5, 0.0), (None, 1.5, 0.012), (None, 3.5, 0.028), (None, 1.0, 0.010),
             (None, 3.0, 0.024)]
BELL_LEAN = [2, 6, 5, 3, 5, 3]   # the chest leant into the fire, degrees, rocked a little by each kick
BELL_FIRES = (2, 4)   # the frames a pellet leaves on
# its reload: across the body on the right fist, the muzzle up toward the left shoulder and well out ahead, the belly
# down so the ball hangs where the left hand finds it
BELL_RELOAD = ((-0.13, -0.27, 1.06), (0.66, -0.52, 0.54), (0.0, 0.15, 1.0))
# where the ball is, frame by frame: seated (None), or its middle moved off its seat (body space, metres: to the
# left, ahead, up), or at the left hip where a full one is taken (`BELL_POUCH`, its middle in body space)
BELL_POUCH = (0.25, -0.13, 0.99)
BELL_BALL = [None, None, (0.05, 0.0, -0.13), 'pouch', (0.02, 0.0, -0.07), None]
BELL_RELOAD_LIFT = [0.0, 0.0, 0.01, 0.01, 0.0, 0.03]


def _ball_seat():
    """The ball's middle and the boss at its foot, in the gun's own frame (chainbell3p.py)."""
    import chainbell3p
    y, z = chainbell3p.BALL_AT
    return Vector((-z, 0.0, y)), Vector((-z + chainbell3p.BALL_R + 0.011, 0.0, y))


def bellshot(frame, view, yaw):
    p = _stance(AIM, yaw, lean=BELL_LEAN[frame])
    key = BELL_SHOT[frame]
    if key[0] is None:
        key = aimed(p, key[1], key[2])
    M = gun_at(p, 'R', *key, POLE_R, kind='chainbell')
    _hold_forestock(p, M)
    gear = {'axe': M, 'fist': dict(FISTS)}
    if frame in BELL_FIRES:
        gear['flash'] = _flash(M, 'chainbell', yaw)
    return p, gear


def bellreload(frame, view, yaw):
    """The ball swapped: the gear's `off` is the ball's own frame, the gun's while it is seated."""
    p = _stance({**READY, 'spine': (8, 0, -2), 'chest': (6, 0, -8), 'neck': (16, 0, 10), 'head': (8, 4, 8)}, yaw)
    (x, y, z), aim, top = BELL_RELOAD
    M = gun_at(p, 'R', (x, y, z + BELL_RELOAD_LIFT[frame]), aim, top, POLE_R, kind='chainbell')
    if frame == 0:   # still on the forestock
        _hold_forestock(p, M)
        return p, {'axe': M, 'off': M.copy(), 'fist': dict(FISTS)}
    middle, boss = _ball_seat()
    where = BELL_BALL[frame]
    R = poses.root_matrix(p)
    if where is None:
        move = Vector((0.0, 0.0, 0.0))
    elif where == 'pouch':
        move = R @ Vector(BELL_POUCH) - M @ middle
    else:
        move = R.to_3x3() @ Vector(where)
    ball = Matrix.Translation(move) @ M
    rot = R.inverted().to_3x3()
    poses.grip(p, 'L', tuple(to_body(p, ball @ boss)), tuple(rot @ Vector(M.col[0][:3])), POLE_L)
    return p, {'axe': M, 'off': ball, 'fist': dict(FISTS)}


# ---- the crossbow

# its port arms: the right fist on the stock's wrist before the right hip (grip, the bolt's way, the top's way, body
# space), the prod up toward the left shoulder, the top out from the body
XPORT = ((-0.10, -0.26, 1.26), (0.50, -0.18, 0.85), (0.0, -1.0, 0.1))
XBOW_GRIP = 0.55   # the right fist this share of the crossbow's length back from the prod's front: behind the lock
XBOW_FORE = (0.03, -0.03)   # the left fist under the forestock: the model's metres ahead of its origin and up


def xbowrun(frame, view, yaw):
    """The sprint with a crossbow at port arms: its stock through the right fist, its butt by the right hip, its prod
    up by the left shoulder, the left fist under the forestock."""
    import gear
    p = poses.captured('run', frame, yaw)
    at, aim, top = _on_chest(p, XPORT, yaw)
    rot = poses.root_matrix(p).to_3x3()
    aim_b, top_b = _ways(aim, top)
    held, _, _ = poses.grip(p, 'R', at, tuple(aim_b), POLE_R, knuckles=tuple(top_b))
    aim_w, top_w = rot @ aim_b, rot @ top_b
    X = gear.crossbow_frame(held, aim_w, top_w, hold=XBOW_GRIP, rise=0.0)
    fore = to_body(p, X @ Vector((XBOW_FORE[0], 0.0, XBOW_FORE[1])))
    poses.grip(p, 'L', tuple(fore), tuple(aim_b), POLE_L, knuckles=tuple(top_b))
    return p, {'xbow': (held, aim_w, top_w, XBOW_GRIP, 0.0), 'fist': dict(FISTS)}


# ---- the Pistolet

def pistolready(frame, view, yaw):
    p = _stance({**READY, **FREE_L}, yaw)
    return p, {'axe': pistol_at(p, 'R', HELD_ARM, yaw), 'fist': {'L': False, 'R': True}}


def pistolwalk(frame, view, yaw):
    p = _stance({**_walk_legs(frame), **_swing_l(frame)}, yaw)
    return p, {'axe': pistol_at(p, 'R', HELD_ARM, yaw, sway=BRACE_SWAY[frame], lift=WALK_LIFT[frame]),
               'fist': {'L': False, 'R': True}}


def pistolrun(frame, view, yaw):
    """The sprint with the Pistolet up by the right shoulder, held out clear of the body as a brace's right is
    (`RUN_ARM`), the left arm pumping as captured."""
    p = poses.captured('run', frame, yaw)
    return p, {'axe': pistol_at(p, 'R', RUN_ARM, yaw),
               'fist': {'L': True, 'R': True}}


def pistol_aimed(p, deg, side='R'):
    """The Pistolet aimed straight ahead down the `side` arm: the grip at the arm's reach from its shoulder along the
    body's own forward, its muzzle splayed a little out past that shoulder and raised `deg` degrees by the kick, the
    arm rising with it. Reached along the side-on chest's forward, the arm and the muzzle swung in across the body to
    point at its middle in the front and the back views."""
    x, y, z = REACH
    s = 1.0 if side == 'R' else -1.0
    aim, top = _raised((-PISTOL_SPLAY * s, -1.0, 0.0), (0.0, 0.0, 1.0), deg)
    at = to_body(p, p.world()[f'uarm_{side}'].translation) + Vector((x * s, y, z + 0.004 * deg))
    return tuple(at), tuple(aim), tuple(top)


def pistolshot(frame, view, yaw):
    p = _stance({**DUEL, **HIP_L}, yaw)
    key, deg = PISTOL_SHOT[frame]
    M = gun_at(p, 'R', *(key or pistol_aimed(p, deg)), POLE_R, kind='pistolet')
    gear = {'axe': M, 'fist': {'L': False, 'R': True}}
    if frame == 2:
        gear['flash'] = _flash(M, 'pistolet', yaw)
    return p, gear


def pistolreload(frame, view, yaw):
    p = _stance({**READY, 'chest': (8, 0, 0), 'neck': (14, 0, 0), 'head': (8, 0, 0)}, yaw)
    if RAM[frame] is None:   # put up again, the left hand let go
        p = _stance({**READY, **FREE_L}, yaw)
        return p, {'axe': gun_at(p, 'R', *HIGH, POLE_R, kind='pistolet'), 'fist': {'L': False, 'R': True}}
    M = gun_at(p, 'R', *LOADING, POLE_R, kind='pistolet')
    rot = poses.root_matrix(p).inverted().to_3x3()
    aim = Vector(M.col[2][:3])
    muzzle = M @ Vector(guns3p.MUZZLE['pistolet'])
    poses.grip(p, 'L', tuple(to_body(p, muzzle + aim * RAM[frame])), tuple(rot @ aim), POLE_L)
    return p, {'axe': M, 'fist': dict(FISTS)}


# ---- a brace of Pistolets

def braceready(frame, view, yaw):
    p = _stance(READY, yaw)
    return p, {'axe': pistol_at(p, 'R', HELD_ARM, yaw), 'off': pistol_at(p, 'L', HELD_ARM_L, yaw),
               'fist': dict(FISTS)}


def bracewalk(frame, view, yaw):
    p = _stance(_walk_legs(frame), yaw)
    sway, lift = BRACE_SWAY[frame], WALK_LIFT[frame]
    return p, {'axe': pistol_at(p, 'R', HELD_ARM, yaw, sway=sway, lift=lift),
               'off': pistol_at(p, 'L', HELD_ARM_L, yaw, sway=-sway, lift=lift), 'fist': dict(FISTS)}


def _brace_key(p, side, state):
    """A hand's key in the brace's shot: up by its shoulder, aimed, firing, kicked up, or coming down to aim."""
    if state == 'high':
        return HIGH if side == 'R' else HIGH_L
    deg = {'aim': 2.0, 'fire': 4.0, 'kick': 34.0, 'down': 20.0}[state]
    return pistol_aimed(p, deg, side)


def braceshot(frame, view, yaw):
    right, left, turn = BRACE_SHOT[frame]
    p = _stance({**READY, 'pelvis': (0, 0, turn * 0.4), 'neck': (4, 0, -turn * 0.6), 'head': (-6, 2, -turn * 0.4)},
                yaw, turn=turn * 0.6)
    gear = {'axe': gun_at(p, 'R', *_brace_key(p, 'R', right), POLE_R, kind='pistolet'),
            'off': gun_at(p, 'L', *_brace_key(p, 'L', left), POLE_L, kind='pistolet'), 'fist': dict(FISTS)}
    if 'fire' in (right, left):
        gear['flash'] = _flash(gear['axe'] if right == 'fire' else gear['off'], 'pistolet', yaw)
    return p, gear


def anims_of(layer):
    """The animations a gun's layer (guns3p.py `HELD`, `OFF`) is drawn in: the right fist's in its own moves, a
    Pistolet in a brace's too, and in the hurt, the spell and the forge's own as the class weapon is held there; the
    left fist's in a brace's alone."""
    if layer in guns3p.OFF:
        return list(BRACE)
    own = (RIFLE if layer.startswith('thunderlock') else [*CARRIED, *BELL] if layer.startswith('chainbell')
           else {**PISTOL, **BRACE})
    return [*own, 'hurt', 'spell', *poses.OWN]


# a Pistolet up at a sprint, alone or in a brace: by its shoulder, held out clear of the body and a little ahead, its
# muzzle splayed out with it (the owner's): the elbow out and ahead of the ribs
RUN_ARM = ((-0.61, -0.41, -0.68), (-0.22, -0.24, 0.94), (0.0, 1.0, 0.1))
RUN_ARM_L = ((0.61, -0.41, -0.68), (0.26, -0.28, 0.92), (0.0, 1.0, 0.1))


def bracerun(frame, view, yaw):
    """The sprint with a Pistolet up by each shoulder, held out clear of the body."""
    p = poses.captured('run', frame, yaw)
    return p, {'axe': pistol_at(p, 'R', RUN_ARM, yaw), 'off': pistol_at(p, 'L', RUN_ARM_L, yaw), 'fist': dict(FISTS)}


ANIMS = {'gunready': gunready, 'gunwalk': gunwalk, 'gunshot': gunshot, 'gunreload': gunreload, 'gunrun': gunrun,
         'pistolready': pistolready, 'pistolwalk': pistolwalk, 'pistolshot': pistolshot,
         'pistolreload': pistolreload, 'pistolrun': pistolrun, 'braceready': braceready, 'bracewalk': bracewalk,
         'braceshot': braceshot, 'bracerun': bracerun, 'xbowrun': xbowrun, 'bellshot': bellshot,
         'bellreload': bellreload}
assert set(ANIMS) == set(GUNPLAY)
poses.ANIMS.update(ANIMS)
poses.FISTS.update({a: 'LR' for a in ANIMS})
