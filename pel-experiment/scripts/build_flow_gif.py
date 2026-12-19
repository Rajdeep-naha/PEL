from pathlib import Path
from PIL import Image
import math, subprocess, tempfile, os

project = Path(__file__).resolve().parents[1]
svg_path = project / "docs" / "figures" / "transfer_learning_mechanism.svg"
out_path = svg_path.with_name("transfer_learning_mechanism.gif")
edge_candidates = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]
edge = next((candidate for candidate in edge_candidates if candidate.exists()), None)
if edge is None:
    raise RuntimeError("Install Microsoft Edge or Google Chrome to render the animated SVG.")
base = svg_path.read_text(encoding="utf-8")
frames = []
n = 20

with tempfile.TemporaryDirectory(prefix="pel-flow-") as td:
    td = Path(td)
    for i in range(n):
        phase = 2 * math.pi * i / n
        # Gentle dash drift along the two transfer branches, and sub-pixel
        # movement in the encoder stack. First and last frame meet seamlessly.
        dash = 17 * (i / n)
        dx = 1.1 * math.sin(phase)
        dy = 0.7 * math.sin(phase)
        svg = base.replace(
            '<style>',
            '<style>\n    .flow{stroke-dasharray:7 10;stroke-dashoffset:-%.3fpx;}' % dash
        )
        svg = svg.replace(
            '<path d="M624 300H680C705 300 705 222 738 222H770" class="line" marker-end="url(#arrow)"/>',
            '<path d="M624 300H680C705 300 705 222 738 222H770" class="line flow" marker-end="url(#arrow)"/>'
        )
        svg = svg.replace(
            '<path d="M680 300C705 300 705 397 738 397H770" class="line" marker-end="url(#arrow)"/>',
            '<path d="M680 300C705 300 705 397 738 397H770" class="line flow" marker-end="url(#arrow)"/>'
        )
        svg = svg.replace('transform="translate(388 205)"',
                          'transform="translate(%.3f %.3f)"' % (388 + dx, 205 + dy))
        frame_svg = td / ("frame_%02d.svg" % i)
        frame_png = td / ("frame_%02d.png" % i)
        frame_svg.write_text(svg, encoding="utf-8")
        url = frame_svg.resolve().as_uri()
        cmd = [
            str(edge), "--headless=new", "--disable-gpu",
            "--hide-scrollbars", "--force-device-scale-factor=1",
            "--window-size=1520,560", "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=100", "--screenshot=" + str(frame_png), url
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not frame_png.exists():
            raise RuntimeError("Edge failed to render frame %d" % i)
        im = Image.open(frame_png).convert("RGB")
        if im.size != (1520, 560):
            im = im.resize((1520, 560), Image.Resampling.LANCZOS)
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

frames[0].save(
    out_path, save_all=True, append_images=frames[1:],
    duration=85, loop=0, optimize=True, disposal=2
)
print("Created", out_path, "frames=", len(frames), "size=", out_path.stat().st_size)
