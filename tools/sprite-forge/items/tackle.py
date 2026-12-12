"""The fishing line's float (the game's `fishWorld.ts`): a turned float, its white body under a cap in the rod's skin's
colour, standing as a billboard where the line's act puts it on the water (`floatCards.ts`). Drawn at the size the
game draws it, 0.2 m from its foot to its cap's tip, large as Daggerfall draws a small thing. One picture for each
skin (tools/sprite-forge/specs/pictures/tackle.json), its cap the `cap` word's colour."""
import numpy as np

from . import kit, shapes
from .kit import Mat
from .models import model

# The float's turned profile, (radius, height) in metres from the top down: the cap a dome over the body's widest, the
# body an egg tapering from it to the stem the line runs to.
SEAM, WIDEST = 0.122, 0.034
CAP = [(WIDEST * np.cos(a), SEAM + (0.2 - SEAM) * np.sin(a)) for a in np.linspace(np.pi / 2, 0.0, 9)]
BODY = [(WIDEST, SEAM), (0.035, 0.11), (0.034, 0.095), (0.031, 0.078), (0.026, 0.06), (0.019, 0.042), (0.011, 0.025),
        (0.005, 0.012), (0.003, 0.004), (0.0, 0.0)]
# A cap's ramp from its colour: darkened to its shadow, lifted toward white at its shine.
CAP_STEPS = (0.42, 0.62, 0.82, 1.0)
CAP_SHINE = 0.35


def cap_ramp(colour):
    """The ramp a cap of `colour` ('#rrggbb') is shaded along, registered under `float~<colour>`; gives its name."""
    key = f'float~{colour}'
    if key not in kit.RAMPS:
        rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64)
        kit.RAMPS[key] = np.array([rgb * s for s in CAP_STEPS] + [rgb + (255 - rgb) * CAP_SHINE])
    return key


@model
def fishingFloat(item, words, seed):
    """The float, upright: its painted cap in `cap`'s colour over its painted white body."""
    item.add(shapes.lathe(CAP, 24, top=True, foot=True), Mat(cap_ramp(words['cap']), rough=0.35, spec=0.6))
    item.add(shapes.lathe(BODY, 24, top=True, foot=True), Mat('silkWhite', rough=0.35, spec=0.6))
