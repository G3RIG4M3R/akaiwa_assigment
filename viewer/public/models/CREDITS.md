# 3D models

The `.glb` files in this folder come from Kenney's **Space Kit**
(<https://kenney.nl/assets/space-kit>), released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) - public domain,
no attribution required. Credited here anyway, because Kenney deserves it.

| file | used for |
| --- | --- |
| `rover.glb` | rovers |
| `hangar_roundA.glb` | habitats |
| `hangar_roundGlass.glb` | greenhouses |
| `chimney_detailed.glb` | atmosphere processors |
| `rock_crystals.glb` | ice deposits |
| `rock_largeA.glb` | ore deposits |
| `rocks_smallA.glb` | dust fields |
| `crater.glb` | craters |

The models ship untextured, as a handful of named PBR materials. The viewer
recolors them at load: `metalRed` becomes the owning team's color, and the
rock materials are retinted to the terrain palette in
`src/episode/parse.ts`. Solar arrays have no counterpart in the kit and stay
procedural.

Only the 3D board loads these; the 2D canvas board does not fetch them.
