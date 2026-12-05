"""Render the two-page report and matching, editable presentation from verified results."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from project.scripts.evaluate_held_out import PROJECT, read_json
from project.training.train import sha256, write_json

ARTIFACTS = PROJECT / "artifacts"
INK, MUTED, ACCENT = "#152634", "#465968", "#006B62"
PAPER, PANEL, LINE, RUST = "#F7F9F9", "#E6F2EE", "#CFDCDD", "#A4401B"
SLIDE = (960, 540)
DECLARATIONS = {"enter": "Tournament: I enter", "decline": "Tournament: I do not enter"}


def fonts() -> tuple[str, str, str]:
    directory = Path("/usr/share/fonts/truetype/lato")
    if all((directory / f"Lato-{weight}.ttf").is_file() for weight in ("Regular", "Bold")):
        for weight in ("Regular", "Bold"):
            pdfmetrics.registerFont(TTFont(f"Lato-{weight}", str(directory / f"Lato-{weight}.ttf")))
        return "Lato-Regular", "Lato-Bold", "Lato"
    return "Helvetica", "Helvetica-Bold", "Arial"


class Page:
    """Draw the same sized elements to PDF and, when supplied, a native slide."""

    def __init__(self, pdf, size, family, slide=None):
        self.pdf, self.width, self.height = pdf, *size
        self.normal, self.bold, self.face = family
        self.slide = slide

    def rect(self, x, y, w, h, color=PANEL):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, self.height - y - h, w, h, fill=1, stroke=0)
        if self.slide is not None:
            shape = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
            shape.line.fill.background()
            shape.fill.solid()
            shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])

    def text(self, value, x, y, width, size=13, *, bold=False, color=INK, spacing=1.30):
        font = self.bold if bold else self.normal
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        lines = [line for p in value.split("\n") for line in (simpleSplit(p, font, size, width) or [""])]
        for i, line in enumerate(lines):
            top = y + i * size * spacing
            self.pdf.drawString(x, self.height - top - size, line)
            if self.slide is not None:
                box = self.slide.shapes.add_textbox(Pt(x), Pt(top + size * 0.06), Pt(width + 4), Pt(size * 1.26))
                frame = box.text_frame
                frame.word_wrap = False
                frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Pt(0)
                par = frame.paragraphs[0]
                par.text = line
                par.space_before = par.space_after = Pt(0)
                par.font.name = self.face
                par.font.size = Pt(size)
                par.font.bold = bold
                par.font.color.rgb = RGBColor.from_string(color[1:])
        return y + len(lines) * size * spacing

    def image(self, path, x, y, w, h, *, movie=None):
        with Image.open(path) as img:
            width, height = img.size
        scale = min(w / width, h / height)
        fitted_w, fitted_h = width * scale, height * scale
        x, y = x + (w - fitted_w) / 2, y + (h - fitted_h) / 2
        self.pdf.drawImage(ImageReader(str(path)), x, self.height - y - fitted_h, fitted_w, fitted_h,
                           mask="auto")
        if self.slide is not None:
            if movie:
                self.slide.shapes.add_movie(str(movie), Pt(x), Pt(y), Pt(fitted_w), Pt(fitted_h),
                                            poster_frame_image=str(path), mime_type="video/mp4")
            else:
                self.slide.shapes.add_picture(str(path), Pt(x), Pt(y), Pt(fitted_w), Pt(fitted_h))

    def link(self, title, url, x, y, width):
        self.text(title, x, y, width, 9.5, color=ACCENT)
        self.pdf.linkURL(url, (x, self.height - y - 14, x + width, self.height - y),
                         relative=0, thickness=0)


class Results:
    def __init__(self):
        raw = read_json(ARTIFACTS / "evaluation/summary.json")
        self.memory, self.ablation = (raw["variants"][key] for key in ("memory", "no_memory"))
        self.paired = raw["paired"]
        self.proof = read_json(ARTIFACTS / "evaluation/action-proof.json")
        self.selected = read_json(ARTIFACTS / "frozen/manifest.json")["variants"]
        self.train = read_json(ARTIFACTS / "experiments/memory/config_resolved.json")
        self.curves = ARTIFACTS / "experiments/learning-curves.png"
        self.plot = ARTIFACTS / "evaluation/held-out-results.png"

    @staticmethod
    def rate(stats):
        return f'{stats["win_rate"]:.2%}'

    def result_rows(self):
        for label, stats in (("Memory", self.memory), ("No memory", self.ablation)):
            lo, hi = stats["wilson_95"]
            yield (label, f'{stats["wins"]}/{stats["losses"]}/{stats["draws"]}', self.rate(stats),
                   f"{lo:.2%}–{hi:.2%}", f'{stats["mean_tp"]:,.2f}')


def architecture(page, x, y, width, scale=1):
    cards = (
        ("Observed map", "28 × 32 × 32\nCurrent + terrain memory"),
        ("Circular CNN", "28 → 12 → 16 → 16\n3 × 3, stride one"),
        ("Rover + team", "Gather at rover (x, y)\nFuse routes and context"),
        ("Actor + critic", "9 masked macro logits\nOne team value"),
    )
    gap = 14 * scale
    card = (width - 3 * gap) / 4
    for i, (title, body) in enumerate(cards):
        left = x + i * (card + gap)
        page.rect(left, y, card, 72 * scale)
        page.text(title, left + 8 * scale, y + 9 * scale, card - 14 * scale, 12 * scale, bold=True)
        page.text(body, left + 8 * scale, y + 32 * scale, card - 14 * scale, 9.5 * scale)
        if i < len(cards) - 1:
            page.text("→", left + card + scale, y + 26 * scale, gap, 11 * scale, color=ACCENT)


def result_table(page, results, x, y, widths, font):
    columns = ("Variant", "W/L/D", "Win rate", "Wilson 95%", "Mean TP")
    offsets = [sum(widths[:i]) for i in range(len(widths))]
    line = 2.05 * font
    page.rect(x, y, sum(widths), line, PANEL)
    for offset, w, title in zip(offsets, widths, columns, strict=True):
        page.text(title, x + offset + 5, y + 3, w - 9, font, bold=True)
    for i, values in enumerate(results.result_rows(), start=1):
        for offset, w, value in zip(offsets, widths, values, strict=True):
            page.text(value, x + offset + 5, y + i * line + 3, w - 9, font)
        page.rect(x, y + (i + 1) * line - 1, sum(widths), 0.6, LINE)


def report(out, results, family, docker_pass):
    pdf = Canvas(str(out / "mini_report.pdf"), pagesize=A4, invariant=True)
    pdf.setTitle("Akaiwa: learning rover logistics")
    x, w = 42, A4[0] - 84
    page = Page(pdf, A4, family)
    page.text("Akaiwa", x, 38, w, 34, bold=True)
    page.text("Learning rover logistics under fog of war", x, 84, w, 17, color=ACCENT)
    page.text("Collective Intelligence · Assignment 2", x, 111, w, 10.5, color=MUTED)
    page.text("On a 32 × 32 toroidal map, rovers must mine ice and ore, haul cargo to habitats, "
              "and build recurring terraforming income while opponents act under the same fog.",
              x, 145, w, 11.5)
    architecture(page, x, 208, w)
    sections = [
        ("Public observations and memory",
         "The 28 float32 planes encode six current terrain classes, sensor coverage, rover and cargo "
         "information, building footprints, and seven memory channels. Per match, visible terrain "
         "updates last-known type, ever-seen status and last-seen age. Fog never overwrites terrain "
         "memory. Rival positions are current only. The encoder resets at each new match."),
        ("Learned intentions and legal execution",
         "The shared actor combines location features, global context and masked route candidates. Its "
         "nine choices include mining, delivery, four constructions, exploration and idle. The planner "
         "translates each selected intention into one engine action. Joint reservations resolve blocked "
         "destinations and shared costs. Spawning uses a constrained heuristic. Beam use is omitted."),
        ("Observable shaping and team value",
         "Reward = 0.01M + 0.02D + 0.02 max(0, ΔTP − habitat trickle) + 0.5Δstage + 10R. "
         "M and D are cargo units mined and delivered, confirmed from public transitions. "
         "R is official placement reward on match completion. The critic pools live rover embeddings."),
        ("Changes from the official PPO baseline",
         "The baseline already uses a spatial CNN, PPO and scripted spawn. This model retains full "
         "map resolution with circular padding, shares actor weights across slots, and learns economic "
         "intentions through toroidal route candidates. The matched ablation removes memory channels "
         "and remembered terrain routing, preserving network shape and training budget."),
    ]
    y = 309
    for title, body in sections:
        page.text(title, x, y, w, 14, bold=True)
        y = page.text(body, x, y + 23, w, 11.1) + 17
    page.link("Akaiwa upstream and MIT license", "https://github.com/tamastheactual/akaiwa", x, 758, 240)
    page.link("Official participant guide", "https://github.com/tamastheactual/akaiwa/blob/main/docs/STUDENT_GUIDE.md",
              x + 250, 758, 235)
    page.text("Codex assisted implementation, verification and document preparation.", x, 780, w, 9.5, color=MUTED)
    page.text("1 / 2", x, 811, w, 9, color=MUTED)
    pdf.showPage()

    page = Page(pdf, A4, family)
    page.text("Training and held-out results", x, 34, w, 25, bold=True)
    page.text("Both variants started with 10,240 demonstration transitions and 10 imitation epochs. "
              "Each then ran 24,576 PPO transitions against RulesBot on CPU, using four environments, "
              "64-step rollouts, 96 updates and 384 optimizer steps. One paired seed was used. "
              "Learning rate 7.5e−5, γ 0.995, GAE λ 0.95 and clip 0.20.",
              x, 81, w, 11)
    page.image(results.curves, x + 13, 153, w - 26, 277)
    page.text("Points represent completed training episodes. Lines are trailing eight-episode means.",
              x, 436, w, 9.8, color=MUTED)
    page.text("Greedy official matches on 24 fresh paired seeds", x, 467, w, 14, bold=True)
    page.text("One full game per variant and map, with 12 seeds per learner seat. "
              "Development wins, then mean TP and earliest step, selected memory at 16,384 "
              "and no memory at 8,192 transitions.", x, 493, w, 10.8)
    result_table(page, results, x, 547, (90, 75, 76, 128, 136), 10.5)
    page.text(f'Memory minus no memory was {results.paired["win_rate_difference_pp"]:.2f} percentage points '
              f'and {results.paired["mean_tp_difference"]:.2f} mean TP. The paired 95% bootstrap win interval '
              f'was {results.paired["win_difference_bootstrap_95_pp"][0]:.2f} to '
              f'{results.paired["win_difference_bootstrap_95_pp"][1]:.2f} percentage points. '
              "The ablation scored better in this comparison. Both training curves declined after early episodes. "
              "A single training-seed pair, a limited CPU budget and one opponent constrain the conclusion.",
              x, 626, w, 10.6)
    page.text("The frozen memory model won the action-proof match and successfully moved, mined, "
              "transferred, constructed and spawned. The source export includes training entry points, "
              "resolved settings and weight lineage.", x, 705, w, 10.6)
    validation = ("The exact agent archive passed local and official Docker validation."
                  if docker_pass else "The exact agent archive passed local validation. Docker validation is pending.")
    page.text(validation, x, 777, w, 9.5, color=MUTED)
    page.text("2 / 2", x, 811, w, 9, color=MUTED)
    pdf.showPage()
    pdf.save()


def presentation(out, results, family, decision):
    pdf = Canvas(str(out / "presentation.pdf"), pagesize=SLIDE, invariant=True)
    pdf.setTitle("Akaiwa: learned macro actions")
    ppt = Presentation()
    ppt.slide_width, ppt.slide_height = map(Pt, SLIDE)

    def start(title, subtitle):
        slide = ppt.slides.add_slide(ppt.slide_layouts[6])
        page = Page(pdf, SLIDE, family, slide)
        page.rect(0, 0, *SLIDE, PAPER)
        page.rect(0, 0, 960, 8, ACCENT)
        page.text(title, 48, 34, 862, 32, bold=True)
        page.text(subtitle, 49, 85, 858, 15, color=MUTED)
        page.text("AKAIWA · COLLECTIVE INTELLIGENCE", 48, 507, 500, 9, color=MUTED)
        return page, slide

    def finish(slide, notes):
        slide.notes_slide.notes_text_frame.text = notes
        pdf.showPage()

    p, s = start("Learning to terraform Mars", "A memory-aware rover policy for Akaiwa")
    p.text("The colony wins by turning local actions into recurring terraform points.", 50, 153, 790, 26, bold=True)
    for i, (title, detail) in enumerate((
        ("Mine", "Gather ore and ice under sensor fog."),
        ("Haul", "Deliver cargo to a habitat for refining."),
        ("Build", "Spend refined resources on the colony."),
    )):
        left = 51 + i * 292
        p.rect(left, 276, 270, 109)
        p.text(title, left + 17, 290, 236, 23, bold=True)
        p.text(detail, left + 17, 330, 236, 15)
    p.text("A learned policy selects intentions. A route planner executes one step at a time.",
           51, 429, 825, 17, color=ACCENT)
    finish(s, "0:40. Describe a full mine-haul-build cycle and the 32×32 torus. Explain that "
              "economic intentions make the decision space useful while the network still owns the choice.")

    p, s = start("One shared actor for every rover", "Full-resolution spatial encoding and match-local terrain memory")
    architecture(p, 48, 149, 864, 1.45)
    p.text("Sense and remember", 50, 306, 391, 20, bold=True)
    p.text("Current sensor, terrain, units and buildings stay distinct from last-known terrain. "
           "Each match starts with an empty map memory.", 50, 343, 380, 15.5)
    p.text("Select and resolve", 501, 306, 400, 20, bold=True)
    p.text("Each live slot picks one legal macro. Joint reservations handle movement and shared costs. "
           "The team critic pools rover embeddings.", 501, 343, 385, 15.5)
    p.text("28,102 parameters · circular convolutions · CPU greedy inference", 50, 454, 855, 15, color=ACCENT)
    finish(s, "1:05. Point at the remembered terrain planes and age. Explain circular padding with an edge "
              "neighbor, location gather and actor symmetry. The spawn rule is separate from the nine macros.")

    p, s = start("Train with demonstrations, then PPO", "One matched CPU seed pair, with the same maps and budgets")
    p.image(results.curves, 398, 127, 514, 354)
    p.text("Per variant", 50, 150, 320, 21, bold=True)
    p.text("10,240 demonstration transitions\n24,576 PPO transitions\n4 environments × 64-step rollout\n384 optimizer steps",
           50, 195, 335, 16, spacing=1.52)
    p.text("Mining, delivery, extra TP, stage advances and terminal placement drive the reward.",
           50, 332, 322, 16)
    p.text("Development wins selected the checkpoints, with mean TP and earliest step as tie-breaks.",
           50, 419, 329, 15, color=MUTED)
    finish(s, "1:00. Explain why the pure PPO pilot motivated supervised demonstrations. The teacher was used "
              "only before PPO. Point out the decline in trailing return and TP and explain checkpoint selection.")

    p, s = start("A full delivery cycle in the held-out win", f'Official viewer · seed {results.proof["map_seed"]} · learner seat {results.proof["seat"]}')
    p.image(out / "replay_still.png", 45, 122, 368, 368, movie=out / "replay_clip.mp4")
    p.text(f'{results.proof["learner_tp"]:,} to {results.proof["opponent_tp"]:,} TP', 462, 137, 428, 28, bold=True)
    p.text("First independently confirmed actions", 462, 205, 427, 18, bold=True)
    rows = (("Construct", "build"), ("Move", "move"), ("Mine", "mine"),
            ("Transfer", "transfer"), ("Spawn", "spawn"))
    for i, (label, key) in enumerate(rows):
        p.text(label, 463, 242 + 28 * i, 172, 16)
        p.text(f'Tick {results.proof["first"][key]["step"]}', 655, 242 + 28 * i, 198, 16, color=ACCENT)
    p.text("28.76-second excerpt, ticks 0–721\nOffline clip replay_clip.mp4", 463, 415, 420, 14, color=MUTED)
    finish(s, "0:55, including 29 seconds of playback. Click the board. First delivery and spawn occur near "
              "2.4 s. The clip covers ticks 0–721 of the 1,024-step win. The replay audit proves full-match "
              "counts by stable entity IDs. Use the included standalone MP4 if embedded playback is unavailable.")

    p, s = start("Memory scored lower on fresh seeds", "24 official greedy games per variant · 12 in each learner seat")
    result_table(p, results, 49, 151, (123, 86, 101, 139, 120), 13)
    p.image(results.plot, 455, 244, 448, 201)
    p.text(f'{results.paired["win_rate_difference_pp"]:.2f} pp', 54, 275, 365, 31, bold=True, color=RUST)
    p.text(f'{results.paired["mean_tp_difference"]:.2f} mean TP', 54, 329, 365, 20, bold=True)
    p.text("Memory minus no memory. One matched training seed and one scripted opponent.",
           54, 388, 357, 16)
    finish(s, "1:15. Explain the denominator, unchanged opponent and balanced seats. Identify both Wilson "
              "intervals, the matched seed pairs and the negative difference. The win bootstrap interval "
              "reaches zero. The test compares memory plus remembered routing, with limited compute and one training seed.")

    p, s = start("Takeaway and tournament choice", "What the learned policy demonstrated")
    p.rect(48, 162, 864, 106)
    p.text(DECLARATIONS[decision], 70, 182, 815, 32, bold=True, color=ACCENT)
    p.text("The agent completed the full rover economy in real play. The memory-enabled variant "
           "won fewer held-out matches in this paired run.", 50, 310, 830, 23)
    p.text("Upstream Akaiwa engine and PPO baseline · MIT license · Codex-assisted implementation and verification",
           50, 451, 850, 12, color=MUTED)
    finish(s, "0:35. State the confirmed tournament choice aloud. Summarize the learning and action proof, "
              "and note the practical limitations. Be ready to describe an alternative experiment with several matched training seeds.")
    pdf.save()
    ppt.save(str(out / "presentation.pptx"))


def build(out: Path, decision: str, validation: Path) -> dict:
    results = Results()
    family = fonts()
    status = read_json(validation)
    report(out, results, family, status["docker_pass"])
    presentation(out, results, family, decision)
    outputs = ("mini_report.pdf", "presentation.pdf", "presentation.pptx", "replay_clip.mp4", "replay_still.png")
    evidence = {"files_sha256": {name: sha256(out / name) for name in outputs},
                "source_summary_sha256": sha256(ARTIFACTS / "evaluation/summary.json"),
                "proof_replay_sha256": results.proof["replay_sha256"],
                "tournament": DECLARATIONS[decision], "docker_pass_at_render": status["docker_pass"]}
    write_json(out / "documents.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decision", choices=tuple(DECLARATIONS), required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.decision, args.validation)
