import numpy as np, subprocess, wave, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

W, H, FPS = 1080, 1920, 30
IMG = '/tmp/wv/img/'
BOLD = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
REG = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
BPM = 92; BEAT = 60 / BPM

# Each shot: image, duration in beats, crop box start/end as (cx, cy, h) fractions of source, text, credit
LOC = 'Photo: John T. Daniels, 1903 / Library of Congress'
JPL = 'Photo: NASA/JPL-Caltech'
shots = [
    dict(img='9248164.jpg', beats=6, a=(0.30, 0.50, 0.80), b=(0.42, 0.50, 0.72),
         text='The first airplane was covered in underwear fabric.', credit=LOC, big=True),
    dict(img='9248164.jpg', beats=6, fit=True,
         kicker='DEC. 17, 1903  ·  KILL DEVIL HILLS, N.C.', text='Flight one: 12 seconds.\n120 feet.', credit=LOC),
    dict(img='9248164.jpg', beats=5, a=(0.88, 0.46, 0.55), b=(0.89, 0.46, 0.48),
         text='Orville is flying it.\nThat’s Wilbur, running alongside.', credit=LOC),
    dict(img='PIA24434.jpg', beats=6, fit=True,
         text='The man who took this photo had never seen a camera before that day.', credit=LOC),
    dict(img='9248164.jpg', beats=6, a=(0.70, 0.55, 0.9), b=(0.35, 0.55, 0.9), dim=0.55,
         text='Their 4th flight went 852 feet.\nThen a gust flipped the plane.\nIt never flew again.', credit=LOC),
    dict(img='PIA24438.jpg', beats=6, a=(0.50, 0.40, 0.62), b=(0.50, 0.40, 0.48),
         kicker='THE ACTUAL WING FABRIC', text='A cotton muslin from a Dayton store, sold mostly for women’s underwear.', credit=JPL),
    dict(img='PIA24550.jpg', beats=6, a=(0.47, 0.41, 0.50), b=(0.47, 0.43, 0.40),
         text='In 2021, a scrap of it rode to Mars on NASA’s Ingenuity helicopter.', credit='Photo: NASA/JPL-Caltech/ASU/MSSS'),
    dict(img='PIA24593.jpg', beats=7, fit=True,
         text='Its first airstrip on Mars is called Wright Brothers Field.', sub='Airport code: JZRO', credit=JPL),
]

def fit_font(text, size, maxw, path=BOLD):
    while True:
        f = ImageFont.truetype(path, size)
        lines = []
        for para in text.split('\n'):
            cur = ''
            for w in para.split():
                t = (cur + ' ' + w).strip()
                if f.getlength(t) <= maxw: cur = t
                else: lines.append(cur); cur = w
            lines.append(cur)
        if len(lines) <= 5 or size < 50: return f, lines
        size -= 4

def text_layer(s):
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    size = 92 if s.get('big') else 78
    f, lines = fit_font(s['text'], size, 880)
    lh = int(f.size * 1.18)
    blocks = []
    y = 330 if s.get('fit') else 560
    if s.get('kicker'):
        kf = ImageFont.truetype(BOLD, 36)
        blocks.append((s['kicker'], kf, y, (255, 214, 120))); y += 70
    for ln in lines:
        blocks.append((ln, f, y, (255, 255, 255))); y += lh
    if s.get('sub'):
        y += 20; sf = ImageFont.truetype(BOLD, 64)
        blocks.append((s['sub'], sf, y, (255, 214, 120))); y += 80
    # shadow pass
    sh = Image.new('RGBA', (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(sh)
    for t, ff, yy, c in blocks:
        x = (W - ff.getlength(t)) / 2
        sd.text((x, yy + 4), t, font=ff, fill=(0, 0, 0, 230), stroke_width=10, stroke_fill=(0, 0, 0, 230))
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    L = Image.alpha_composite(L, sh); d = ImageDraw.Draw(L)
    for t, ff, yy, c in blocks:
        x = (W - ff.getlength(t)) / 2
        d.text((x, yy), t, font=ff, fill=c + (255,), stroke_width=3, stroke_fill=(0, 0, 0, 255))
    cf = ImageFont.truetype(REG, 26)
    d.text((60, 200), s["credit"], font=cf, fill=(255, 255, 255, 170), stroke_width=2, stroke_fill=(0, 0, 0, 160))
    return L

src = {}
def load(name):
    if name not in src:
        im = Image.open(IMG + name).convert('RGB')
        if im.height > 2400: im = im.resize((int(im.width * 2400 / im.height), 2400), Image.LANCZOS)
        if name == 'PIA24434.jpg':  # trim black scanner borders
            im = im.crop((int(im.width * 0.14), 0, int(im.width * 0.86), im.height))
        if name == '9248164.jpg' or name == 'PIA24434.jpg':
            im = ImageOps.autocontrast(im, cutoff=0.5)
        src[name] = im
    return src[name]

def ease(t): return t * t * (3 - 2 * t)

def frame_from(s, t):
    im = load(s['img'])
    if s.get('fit'):
        key = s['img'] + '_bg'
        if key not in src:
            bg = ImageOps.fit(im, (W // 4, H // 4)).filter(ImageFilter.GaussianBlur(10)).resize((W, H))
            src[key] = Image.blend(bg, Image.new('RGB', (W, H), 'black'), 0.55)
        fr = src[key].copy()
        z = 1.0 + 0.07 * ease(t)
        fw = int(W * 0.98 * z); fh = int(im.height * fw / im.width)
        fg = im.resize((fw, fh), Image.BICUBIC)
        fr.paste(fg, ((W - fw) // 2, 1130 - fh // 2))
        return fr
    cx = s['a'][0] + (s['b'][0] - s['a'][0]) * ease(t)
    cy = s['a'][1] + (s['b'][1] - s['a'][1]) * ease(t)
    hf = s['a'][2] + (s['b'][2] - s['a'][2]) * ease(t)
    ch = hf * im.height; cw = ch * W / H
    if cw > im.width: cw = im.width; ch = cw * H / W
    x0 = min(max(cx * im.width - cw / 2, 0), im.width - cw)
    y0 = min(max(cy * im.height - ch / 2, 0), im.height - ch)
    fr = im.transform((W, H), Image.EXTENT, (x0, y0, x0 + cw, y0 + ch), Image.BICUBIC)
    return fr

rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:H, 0:W]
vig = (1 - 0.22 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) ** 1.2).clip(0.6, 1)[..., None]
# darken band behind text for legibility
band_fill = 1 - 0.35 * np.exp(-((yy - 760) / 360.0) ** 2)[..., None]
band_fit = np.ones_like(band_fill)

out = '/tmp/wv/video_noaudio.mp4'
p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                      '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
cuts = []; tcur = 0.0
for s in shots:
    dur = s['beats'] * BEAT; n = round(dur * FPS); cuts.append(tcur); tcur += n / FPS
    tl = text_layer(s); tla = np.asarray(tl).astype(np.float32) / 255
    for i in range(n):
        t = i / max(n - 1, 1)
        fr = np.asarray(frame_from(s, t)).astype(np.float32) / 255
        fr = fr * vig * (band_fit if s.get('fit') else band_fill) * s.get('dim', 1.0)
        fr = fr + rng.normal(0, 0.018, fr.shape[:2])[..., None]  # film grain
        # text pop-in: fade + slight scale over first 5 frames
        k = min(i / 5, 1.0)
        a = tla[..., 3:4] * k
        fr = fr * (1 - a) + tla[..., :3] * a
        if i < 2: fr = fr * 0.6 + 0.4  # brief flash on cut
        p.stdin.write((fr.clip(0, 1) * 255).astype(np.uint8).tobytes())
p.stdin.close(); p.wait()
total = tcur
print('video seconds', total, 'cuts', [round(c, 2) for c in cuts])
np.save('/tmp/wv/cuts.npy', np.array(cuts + [total]))
