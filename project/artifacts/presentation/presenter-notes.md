# Akaiwa presenter notes

The six slides have timed speaker notes in the PPTX. A full pass is about 5:30. Open the PPTX from a local folder with the standalone clip in the same folder. On slide 4, click the board or open `replay_clip.mp4` in a local player. The 28.76-second excerpt shows ticks 0–721 of a real 1,024-step game on held-out seed 343731577. The learner is seat 1. The proof records first construction at tick 0, movement at 1, mining at 6, transfer at 59 and spawn at 60. The full game ended 9,748–4,552 TP.

1. **0:40 — Economy.** Rovers gather ore and ice, deliver to habitats and use refined resources to construct. Fog and wrapping matter because deposits can be out of sight or across an edge.
2. **1:05 — Design.** Walk through the 28 planes and the circular convolutions. Point out the rover coordinate gather, shared actor and pooled team critic. Explain how current terrain stays separate from retained terrain.
3. **1:00 — Training.** The PPO-only pilot rarely constructed. A teacher on training seeds demonstrated logistics for both variants. Each then learned with the same PPO budget. Point to the shape of the curves and the early checkpoint choices.
4. **0:55 — Replay.** Start the clip and point out the first delivery and spawn around 2.4 s. The replay audit follows stable engine entity IDs across steps. Show the final TP from the full game.
5. **1:15 — Results.** Explain 24 maps, 12 per seat, full matches and greedy actions. Read both W/L/D values and the uncertainty intervals. The ablation won two more games and had higher mean TP. The run used one training seed pair and one opponent.
6. **0:35 — Declaration and takeaway.** Say “Tournament: I do not enter.” The network demonstrated the complete action interface. Replay proof and the result of the memory comparison address different questions.

## Questions to practice

- **What does an agent know?** Its public observation contains current fog-masked terrain, reported entities, public team scores and its own stocks. The [encoder](../../kit/core/obs.py) keeps the public seat order straight and remembers only static terrain. The match clock resets memory.
- **Why circular convolution?** A 3×3 kernel at a map edge sees the opposite edge, just as a rover may move across it. The [policy](../../kit/core/policy.py) gathers spatial features at each live rover and shares the actor weights.
- **Do the macros make the agent scripted?** The network chooses one masked intent per live slot. The [planner](../../kit/core/planner.py) and [resolver](../../kit/core/actions.py) map its choice to one primitive. A heuristic requests spawns under the same resource and capacity constraints for both variants.
- **How did training assign credit?** The [reward](../../training/reward.py) counts observed mining, delivery, extra TP, stage advances and official terminal placement. [GAE and PPO](../../training/ppo.py) stop bootstrapping on official match endings, using the next value only at an active collector cutoff.
- **Why retrain the ablation?** Removing persistent planes and remembered routes changes the policy's inputs and choices. Both variants needed an opportunity to fit their own input distribution. The comparison evaluates the combined subsystem.
- **Which model is in the kit?** Development wins, then mean TP and earliest step, selected the memory checkpoint at 16,384 transitions. The [freeze manifest](../frozen/manifest.json) links the CPU weights to the optimizer state and official held-out match records. The no-memory model is the comparator.
- **What explains the result?** This pair cannot isolate a cause. The curves declined after early training, and the evaluation used a single scripted opponent. More independent training seed pairs and a new test partition would test whether the same pattern repeats.

Rehearse both embedded and standalone video playback. Have the two-page report and held-out table available for questions. The timed notes are preparation for the student's own presentation.
