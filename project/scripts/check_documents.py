"""Open and cross-check both document formats and the offline replay clip."""

import argparse
import re
from pathlib import Path
import tempfile
from zipfile import ZipFile

import imageio_ffmpeg
from pypdf import PdfReader
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from project.scripts.build_documents import Results
from project.scripts.evaluate_held_out import read_json
from project.training.train import sha256, write_json


def _space(text):
    return " ".join(text.split())


def verify(directory: Path) -> dict:
    document_hashes = read_json(directory / "documents.json")
    for name, digest in document_hashes["files_sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Document digest changed: {name}")
    report = PdfReader(directory / "mini_report.pdf")
    pdf = PdfReader(directory / "presentation.pdf")
    ppt = Presentation(directory / "presentation.pptx")
    if len(report.pages) != 2 or len(pdf.pages) != len(ppt.slides) or len(ppt.slides) != 6:
        raise ValueError("Unexpected report or presentation page count")
    r = Results()
    if document_hashes["proof_replay_sha256"] != r.proof["replay_sha256"]:
        raise ValueError("Presentation uses a different proof replay")
    report_pages = [_space(page.extract_text()) for page in report.pages]
    for term in ("Circular CNN", "Public observations and memory", "Changes from the official PPO baseline"):
        if term not in report_pages[0]:
            raise ValueError(f"Missing report architecture content: {term}")
    for _, record, win_rate, interval, mean_tp in r.result_rows():
        if not all(token in report_pages[1] for token in (record, win_rate, interval, mean_tp)):
            raise ValueError("Report results differ from the raw summary")

    notes = []
    video_shapes = 0
    for i, (slide, page) in enumerate(zip(ppt.slides, pdf.pages, strict=True), start=1):
        visible_pdf = _space(page.extract_text())
        ppt_strings = [_space(shape.text) for shape in slide.shapes if shape.has_text_frame and shape.text.strip()]
        if any(text not in visible_pdf for text in ppt_strings):
            raise ValueError(f"PDF/PPTX text differs on slide {i}")
        notes.append(slide.notes_slide.notes_text_frame.text)
        video_shapes += sum(shape.shape_type == MSO_SHAPE_TYPE.MEDIA for shape in slide.shapes)
    if video_shapes != 1 or any(re.match(r"^\d:\d{2}", n) is None for n in notes):
        raise ValueError("Missing video shape or timed speaker notes")
    if document_hashes["tournament"] not in _space(pdf.pages[-1].extract_text()):
        raise ValueError("Missing student-confirmed tournament declaration")
    with ZipFile(directory / "presentation.pptx") as archive:
        movies = [name for name in archive.namelist() if name.startswith("ppt/media/") and name.endswith(".mp4")]
        if len(movies) != 1 or archive.read(movies[0]) != (directory / "replay_clip.mp4").read_bytes():
            raise ValueError("Embedded movie differs from the verified standalone file")
    with tempfile.TemporaryDirectory(prefix="akaiwa-video-") as work:
        clip = Path(work) / "offline.mp4"
        clip.write_bytes((directory / "replay_clip.mp4").read_bytes())
        frames = imageio_ffmpeg.read_frames(str(clip), pix_fmt="rgb24")
        metadata = next(frames)
        frame_count = sum(1 for _ in frames)
    duration = frame_count / metadata["fps"]
    if not 20 <= duration <= 35 or not frame_count:
        raise ValueError("Unexpected offline clip duration or decode")
    return {"report_pages": len(report.pages), "presentation_slides": len(ppt.slides),
            "pptx_pdf_text_agrees": True, "timed_slide_notes": len(notes),
            "embedded_video_exact": True, "decoded_video_frames": frame_count,
            "decoded_video_duration_s": round(duration, 2),
            "tournament": document_hashes["tournament"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    evidence = verify(args.documents)
    write_json(args.evidence, evidence)
    print(evidence)
