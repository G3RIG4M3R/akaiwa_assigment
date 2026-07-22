# Changelog

Rule changes that affect agents get a version bump and a note here.
The engine version is `akaiwa.__version__` / `pyproject.toml`; replays embed
the version they were recorded with. `v0.1.0` will be tagged when the SPEC
freezes for the semester (roadmap phase 7) - until then everything below is
pre-release and may change without a bump.

## [Unreleased]

### Rule changes (affect agents)

- **Enemy units can no longer swap through each other**: a cross-team
  position swap bounces both movers, so a rover can body-block an
  attacker. Same-team swaps remain legal.
- **Storms now last exactly `storm_duration` observed steps** (was one
  step short - misleading, since the parameter is revealed).
- **Protocol version 2**: responses must echo the step number
  ({"actions": ..., "step": n}); the runner freezes desynchronized bots
  instead of letting them play one step behind. Kits from before this
  change fail the handshake and must be updated from the current starter.
- Malformed action payloads (wrong shapes, strings, overflow) are treated
  as noops for that agent; they previously crashed the match.

- **Colonization victory is now judged at step 1024**, not raced to: the
  early-end TP threshold (`colonization_tp`) is removed and matches always
  run the full length unless a team is wiped out (domination). At the limit
  the better colony wins: highest stage, then terraform points, then stored
  resources. Terraforming stages and their unlock thresholds are unchanged.

- **Beams no longer damage the firing team.** Blast overlap with your own
  units and buildings is safe; only rival teams take damage.
- **Movement energy priority rotates** each step when the team energy pool
  cannot fund every requested move, so no rover permanently outranks its
  teammates. Same-tile collision ties remain unit-id based.
- The first protocol message now carries a `protocol` version; current kits
  hard-fail on mismatch (protocol version 1).

### Added

- Engine: 32×32 4-fold-symmetric maps, fog of war, day/night + global dust
  storms, mining/refining, three terraforming stages, beams, colonization /
  domination / timeout endings, 10 hidden randomized parameters with a
  revealed whitelist.
- `RulesBot` scripted sparring bot (`akaiwa.bots`).
- Stdio match runner + `akaiwa` CLI (best-of-N with seat rotation), Python
  starter kit, per-step 3 s soft limit + 60 s overage bank.
- `akaiwa bracket`: single-elimination tournament over a folder of kit
  folders/zips; best-of-3 on three different map seeds per pairing;
  live-updating `tournament.json`.
- Replay viewer (React/TS/Vite): board, scrubber, TP chart, tile inspector,
  bracket strip, tournament grid view with shared clock + stage progression.
- Debug annotation channel: agents return `annotations` (line / circle /
  mark / text); sanitized, capped, rendered in team color.
- Delta-compressed replays (~4-5x smaller); `akaiwa.replay.load_replay`
  transparently decompresses.
- PPO baseline + Colab notebook + submission kit template.
- `akaiwa validate` submission checker (structure, protocol, both seats,
  timing, zip size limit, forbidden-import scan) and an eval Docker image
  (`Dockerfile`, run with `--network none`) so participants test against the
  exact tournament environment.
- Golden replay regression test: the engine must reproduce a recorded game
  bit-for-bit; rule changes now require consciously regenerating it.
- Viewer: record playback to a video file; per-agent stderr logs capped.
- Sample tournament bundled with the viewer
  (`?tournament=demo-tournament/tournament.json`).

### Balance

- Habitat RTG 2→8 energy/step, solar efficiency 3/4/5, start energy 150,
  `tp_per_habitat = 1` trickle (stage 2 was unreachable without it).

### Fixed

- Team energy could go negative via simultaneous move overdraft; movement now
  reserves energy per team in unit-id order.
- Map symmetry broke under floating-point rotation averaging; symmetrized
  noise now uses an order-independent max.
