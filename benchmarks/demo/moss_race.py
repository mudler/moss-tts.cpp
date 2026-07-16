#!/usr/bin/env python3
r"""moss_race - a two-pane TTS "speed race" rendered from frames with Pillow, then
encoded with ffmpeg. Adapted from locate-anything.cpp's image_race.py for
text-to-speech: instead of detection boxes popping in, each pane reveals the
SAME synthesized waveform left to right, at each engine's REAL measured speed.
moss-tts.cpp (ggml) fills first; the identical waveform reinforces that the output
is bit-for-bit the same. Ends on the LocalAI CTA card.

Honest timing: the seconds on screen are the real measured numbers; --dilate only
sets PLAYBACK speed, so the race is watchable without faking anything.

  python3 moss_race.py --wav out.wav --layout cols   --gif   # 16:9 hero
  python3 moss_race.py --wav out.wav --layout square --gif    # 1:1 social
"""
import argparse, subprocess, tempfile, wave
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BG, INK, DIM, GOLD = (13, 17, 23), (215, 221, 229), (110, 118, 129), (240, 200, 90)
TEAL, SLATE = (62, 200, 224), (148, 163, 178)
LAYOUTS = {"cols": (1280, 720, "h"), "square": (1080, 1080, "v"), "vertical": (1080, 1920, "v")}
FPS = 20
LOGO = HERE.parent.parent / "assets" / "localai_logo.png"

# the two engines: real measured per-frame latency x the frame count of the clip.
ENGINES = [
    {"label": "moss-tts.cpp", "device": "ggml CPU", "proc_s": 10.5, "rate": "526 ms/frame", "c": TEAL},
    {"label": "PyTorch",      "device": "sdpa CPU", "proc_s": 20.3, "rate": "1016 ms/frame", "c": SLATE},
]
TEXT = "Hello, this is a test."
NOTE = "identical 48 kHz stereo output"
LINKS = ["localai.io", "github.com/mudler/LocalAI", "github.com/mudler/moss-tts.cpp"]


def fontp(bold):
    return f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"
def font(sz, bold=True):
    try: return ImageFont.truetype(fontp(bold), sz)
    except Exception: return ImageFont.load_default()


def load_envelope(wav_path, cols):
    """Downsample a wav (mono-mix) into `cols` min/max pairs for waveform drawing."""
    if wav_path and Path(wav_path).exists():
        with wave.open(str(wav_path), "rb") as w:
            n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(n)
        dt = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
        a = np.frombuffer(raw, dtype=dt).astype(np.float32)
        if ch > 1: a = a.reshape(-1, ch).mean(axis=1)
        if a.size: a = a / (np.abs(a).max() + 1e-9)
    else:
        t = np.linspace(0, 1, 48000)
        a = np.sin(2*np.pi*3*t) * np.hanning(t.size) * (0.4 + 0.6*np.abs(np.sin(2*np.pi*11*t)))
    step = max(1, a.size // cols)
    mn, mx = [], []
    for i in range(cols):
        seg = a[i*step:(i+1)*step]
        if seg.size == 0: seg = np.zeros(1)
        mn.append(float(seg.min())); mx.append(float(seg.max()))
    return np.array(mn), np.array(mx)


def draw_wave(d, rect, env, accent, frac):
    ox, oy, pw, ph = rect
    mn, mx = env; cols = len(mn)
    cy = oy + ph // 2; amp = ph * 0.42
    reveal = int(cols * min(1.0, frac))
    for i in range(cols):
        x = ox + int(i / cols * pw)
        col = accent if i < reveal else (34, 41, 50)
        y1 = cy - int(mx[i] * amp); y2 = cy - int(mn[i] * amp)
        d.line([(x, y1), (x, y2)], fill=col, width=2)


def pane(cv, rect, eng, env, t_real, winner):
    d = ImageDraw.Draw(cv); ox, oy, pw, ph = rect; accent = eng["c"]
    frac = min(1.0, t_real / eng["proc_s"]); done = frac >= 1.0
    # framed waveform box
    wave_h = ph - 96
    d.rounded_rectangle([ox, oy, ox+pw, oy+wave_h], 8, outline=accent, width=2, fill=(18, 22, 30))
    draw_wave(d, (ox+10, oy+8, pw-20, wave_h-16), env, accent, frac)
    # label + device
    cy = oy + wave_h + 12; fs = font(22); ft = font(15, False)
    d.text((ox, cy), eng["label"], fill=accent, font=fs)
    d.text((ox + d.textlength(eng["label"], font=fs) + 10, cy+3), eng["device"], fill=DIM, font=ft)
    # progress bar
    by = cy + 32; d.rounded_rectangle([ox, by, ox+pw, by+8], 4, fill=(34, 41, 50))
    d.rounded_rectangle([ox, by, ox+int(pw*frac), by+8], 4, fill=accent)
    # timing line
    sy = by + 16; fs2 = font(20)
    if done:
        s = f"✓ {eng['proc_s']:.1f} s    {eng['rate']}"
        d.text((ox, sy), s, fill=INK, font=fs2)
        if winner:
            d.text((ox + d.textlength(s, font=fs2) + 16, sy), "★ fastest", fill=GOLD, font=fs2)
    else:
        d.text((ox, sy), f"▸ {min(t_real, eng['proc_s']):.1f} s", fill=accent, font=fs2)


def query_bar(cv, W, y, text, accent):
    d = ImageDraw.Draw(cv); fq = font(18); fl = font(15, False)
    lab = "say"; lw = d.textlength(lab + "  ", font=fl); qw = d.textlength('"'+text+'"', font=fq)
    pw = lw + qw + 40; x = 40
    d.rounded_rectangle([x, y, x+pw, y+34], 8, fill=(22, 28, 36), outline=(40, 50, 60), width=1)
    d.text((x+16, y+9), lab, fill=accent, font=fl)
    d.text((x+16+lw, y+8), '"'+text+'"', fill=INK, font=fq)


def panes(W, H, orient, top):
    if orient == "h":
        pw = (W - 120)//2; return [(50, top, pw, H-top-40), (70+pw, top, pw, H-top-40)]
    ph = (H - top - 40)//2; return [(60, top, W-120, ph-20), (60, top+ph, W-120, ph-20)]


def frame(W, H, orient, envs, w_elapsed, dilate, top):
    cv = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(cv)
    fh = font(max(24, W//42)); ft = font(16, False)
    a, b = ENGINES
    d.text((40, 26), a["label"], fill=a["c"], font=fh)
    x = 40 + d.textlength(a["label"], font=fh)
    d.text((x+12, 32), "vs", fill=DIM, font=ft)
    d.text((x+46, 26), b["label"], fill=INK, font=fh)
    d.text((W-40-d.textlength(NOTE, font=ft), 33), NOTE, fill=DIM, font=ft)
    d.line([40, 74, W-40, 74], fill=(34, 43, 52), width=1)
    query_bar(cv, W, 86, TEXT, a["c"])
    t_real = w_elapsed / dilate
    fastest = min(ENGINES, key=lambda e: e["proc_s"])
    for r, e, env in zip(panes(W, H, orient, top), ENGINES, envs):
        pane(cv, r, e, env, t_real, e is fastest)
    return cv


def end_card(W, H):
    cv = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(cv)
    a, b = sorted(ENGINES, key=lambda e: e["proc_s"])
    ratio = b["proc_s"]/a["proc_s"]
    cx = int(W*0.5)
    # logo, centered
    y = int(H*0.07)
    if LOGO.exists():
        logo = Image.open(LOGO).convert("RGBA")
        lw = int(W*0.22); lh = int(logo.height * lw / logo.width)
        logo = logo.resize((lw, lh), Image.LANCZOS)
        cv.paste(logo, (cx - lw//2, y), logo); y += lh + 16
    def ctext(txt, fnt, fill, dy):
        w = d.textlength(txt, font=fnt); d.text((cx - w/2, dy), txt, fill=fill, font=fnt); return dy + fnt.size + 10
    y = ctext("from the LocalAI team", font(22, False), DIM, y) + 6
    y = ctext(f"{ratio:.1f}x faster than PyTorch on CPU", font(max(38, W//26)), TEAL, y) + 4
    y = ctext("identical output, no Python, self-contained GGUF", font(20, False), INK, y) + 18
    for ln in LINKS:
        y = ctext(ln, font(18, False), (120, 170, 200), y - 4)
    return cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="")
    ap.add_argument("--out", default=str(HERE.parent / "media" / "moss_tts_race.mp4"))
    ap.add_argument("--layout", choices=list(LAYOUTS), default="cols")
    ap.add_argument("--dilate", type=float, default=0.0, help="playback factor; 0 = auto-fit ~9 s")
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    W, H, orient = LAYOUTS[a.layout]
    top = 140
    rects = panes(W, H, orient, top)
    cols = max(120, (rects[0][2]-20)//2)
    envs = [load_envelope(a.wav, cols) for _ in ENGINES]
    proc_max = max(e["proc_s"] for e in ENGINES)
    dilate = a.dilate if a.dilate > 0 else max(0.02, 9.0 / proc_max)
    wall = proc_max * dilate
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); k = 0
        for i in range(int(wall*FPS)+1):
            frame(W, H, orient, envs, i/FPS, dilate, top).save(tmp/f"f{k:05d}.png"); k += 1
        last = frame(W, H, orient, envs, wall, dilate, top)
        for _ in range(int(1.0*FPS)): last.save(tmp/f"f{k:05d}.png"); k += 1
        card = end_card(W, H)
        for _ in range(int(3.4*FPS)): card.save(tmp/f"f{k:05d}.png"); k += 1
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", str(tmp/"f%05d.png"), "-pix_fmt", "yuv420p", str(out)], check=True)
        if a.gif:
            pal = tmp/"pal.png"; gw = 780 if orient == "h" else 620
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
                            "-vf", f"fps=13,scale={gw}:-1:flags=lanczos,palettegen=stats_mode=diff", str(pal)], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-i", str(pal),
                            "-lavfi", f"fps=13,scale={gw}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                            str(out.with_suffix(".gif"))], check=True)
    print("wrote", out, ("+ gif" if a.gif else ""))


if __name__ == "__main__":
    main()
