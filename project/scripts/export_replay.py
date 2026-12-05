"""Export a real board clip with the official Akaiwa viewer and local replay."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--replay", type=Path, required=True)
parser.add_argument("--proof", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
data = gzip.decompress(args.replay.read_bytes())
proof = json.loads(args.proof.read_text())
assert hashlib.sha256(data).hexdigest() == proof["replay_sha256"]
with tempfile.TemporaryDirectory() as work, sync_playwright() as playwright:
    replay = Path(work) / f"held-out-{proof['map_seed']}.json"
    replay.write_bytes(data)
    browser = playwright.chromium.launch()
    page = browser.new_page(accept_downloads=True, service_workers="block",
                            viewport={"width": 1510, "height": 1060})
    page.goto("https://tamastheactual.github.io/akaiwa/", wait_until="networkidle")
    file_input = page.locator("input[type=file]").first
    file_input.wait_for(state="attached")
    page.route("**/*", lambda route: route.abort())
    # The replay is processed by the viewer locally, with further network requests blocked.
    file_input.set_input_files(replay)
    board = page.locator("canvas#board")
    board.wait_for(state="visible")
    assert str(proof["map_seed"]) in page.locator("#match-info").inner_text()
    page.locator('select[title*="playback speed"]').select_option("25")
    page.locator('button[title^="record playback"]').click()
    label = page.locator("#step-label")
    page.wait_for_function(
        "Number(document.querySelector('#step-label').textContent.split('/')[0]) >= 720",
        timeout=45000,
    )
    with page.expect_download(timeout=10000) as downloaded:
        page.locator('button[title="stop and save the video"]').click()
    downloaded.value.save_as(args.out)
    print(json.dumps({"viewer_url": page.url, "chromium": browser.version,
                      "selected_replay_sha256": proof["replay_sha256"], "seed": proof["map_seed"],
                      "steps_per_second": 25, "first_step": 0, "stop_label": label.inner_text().strip(),
                      "webm_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                      "webm_bytes": args.out.stat().st_size}, indent=2))
