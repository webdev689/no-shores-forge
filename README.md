# No Shores sprite forge

The sprite forge of No Shores: the Blender-driven renderer that draws the game's figures, their clothes, armour and
weapons, as strips of frames. It is published here so its renders can run on GitHub Actions (`.github/workflows/
redraw.yml`, one job per chunk of `redraw-jobs.json`). The Lattice's armour and weapons are drawn by `.github/workflows/lattice.yml`, one job per chunk of
`lattice-jobs.json`, with the Lattice's own tools in `lattice/`; each job's strips are a tar on the run's release. `src/systems/studioArt` holds the forge's tables as published,
and `bodies/` the bare body's published strips in the moves redrawn, which every layer drawn is fitted to.

All rights reserved. No licence is granted to use, copy, modify or distribute any part of this repository, beyond
what GitHub's terms of service allow for viewing and forking on GitHub. The motion capture in
`tools/sprite-forge/specs/moves.json` is Quaternius's Universal Animation Library (CC0 1.0).
