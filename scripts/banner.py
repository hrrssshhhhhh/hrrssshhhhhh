"""Renders the animated sunrise-valley banner for this profile README (assets/sunrise-valley.webp)."""
import math, numpy as np, cv2, cairocffi as cairo
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1280, 448
rng = np.random.default_rng(11)
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)

def col(*c): return np.array(c, np.float32) / 255.0
def lerp(a, b, t): return a + (b - a) * t
def smooth(e0, e1, x): t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def fbm1(x, seed, oct=5, base=1/260):
    r = np.random.default_rng(seed); out = np.zeros_like(x, np.float32); amp = 1.0; f = base
    for _ in range(oct):
        ph = r.uniform(0, 6.28, 3)
        out += amp * (np.sin(x * f * 6.28 + ph[0]) * 0.6 + np.sin(x * f * 6.28 * 1.73 + ph[1]) * 0.4)
        amp *= 0.5; f *= 2.1
    return out
def noise2(seed, scales=(8, 16, 32, 64, 128), w=W, h=H):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for s in scales:
        g = r.standard_normal((max(2, h // s + 2), max(2, w // s + 2))).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= 0.55
    return out / tot
def mask_below(top): return np.clip(Y - top[None, :] + 0.5, 0, 1)

xs = np.arange(W, dtype=np.float32)
SUN = (962, 66)
HAZE = col(255, 200, 196)

# ---------------- sky ----------------
t_sky = (Y / H)
sky = np.zeros((H, W, 3), np.float32)
stops = [(0.0, col(28, 34, 86)), (0.22, col(70, 62, 140)), (0.42, col(158, 104, 170)), (0.58, col(240, 150, 170)), (0.72, col(255, 196, 160)), (1.0, col(255, 222, 180))]
for (a, ca), (b, cb) in zip(stops, stops[1:]):
    m = (t_sky >= a) & (t_sky <= b); u = ((t_sky - a) / (b - a))[..., None]
    sky = np.where(m[..., None], lerp(ca, cb, u), sky)
d = np.sqrt((X - SUN[0]) ** 2 + ((Y - SUN[1]) * 1.15) ** 2)
sky += (np.exp(-d / 120) * 0.55)[..., None] * col(255, 214, 150) + (np.exp(-d / 420) * 0.25)[..., None] * col(255, 170, 150)
# stars fading towards the horizon
for _ in range(120):
    sx, sy = rng.uniform(0, W), rng.uniform(0, 150)
    a = (1 - sy / 150) ** 2 * rng.uniform(0.3, 0.9) * (1 - np.exp(-((sx - SUN[0]) ** 2 + (sy - SUN[1]) ** 2) / 90000))
    cv2.circle(sky, (int(sx), int(sy)), 1 if rng.random() < .85 else 2, (1, 1, 1), -1) if a > 0.45 else None
star_pts = [(rng.uniform(0, W), rng.uniform(0, 140), rng.uniform(0, 6.28)) for _ in range(40)]

img = sky.copy()
def paint(img, mask, color):
    return img * (1 - mask[..., None]) + color * mask[..., None]

# moon (crescent) upper-left
mx, my, mr = 312, 58, 17
moon = np.clip(mr - np.sqrt((X - mx) ** 2 + (Y - my) ** 2) + .5, 0, 1) * (1 - np.clip(mr - 1 - np.sqrt((X - mx - 7) ** 2 + (Y - my + 4) ** 2) + .5, 0, 1))
img = paint(img, moon * 0.92, col(255, 248, 235))
img += (np.exp(-np.sqrt((X - mx) ** 2 + (Y - my) ** 2) / 40) * 0.18)[..., None] * col(220, 220, 255)
# sun disc
sund = np.sqrt((X - SUN[0]) ** 2 + (Y - SUN[1]) ** 2)
img = paint(img, np.clip(22 - sund + .5, 0, 1), col(255, 246, 214))

# ---------------- mountain layers ----------------
rock_n = noise2(3, (24, 48, 96, 192))
streak = noise2(5, (12, 24, 48))
def rock_layer(img, top, base_lit, base_shadow, haze, snow_depth=None, snow_line=None, seed=0, lit_from_right=True):
    m = mask_below(top)
    slope = np.gradient(top)[None, :] * np.ones((H, 1), np.float32)
    # faces that rise towards the sun (right) are lit
    face = np.clip(0.5 - slope * (1.2 if lit_from_right else -1.2), 0, 1)
    face = cv2.GaussianBlur(face, (0, 0), 6)
    r_ = np.random.default_rng(200 + seed)
    gully = cv2.resize(r_.standard_normal((H // 46 + 2, W // 26 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    gully += 0.5 * cv2.resize(r_.standard_normal((H // 24 + 2, W // 13 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    # shear the gullies so they run down the slope
    shear = np.float32([[1, -0.35, 0], [0, 1, 0]])
    gully = cv2.warpAffine(gully, shear, (W, H), borderMode=cv2.BORDER_REFLECT)
    raw = np.clip(face * 0.75 + gully * 0.22 + 0.12, 0, 1)
    # anime cel bands: three tones with soft 2px edges
    light = (smooth(0.33, 0.37, raw) * 0.5 + smooth(0.62, 0.66, raw) * 0.5)[..., None]
    c = lerp(base_shadow, base_lit, light)
    depth = smooth(0, 160, Y - top[None, :])[..., None]
    c = lerp(c, c * 0.82, depth)
    if snow_depth is not None:
        sn = (Y - top[None, :]) < (snow_depth + rock_n * 40)
        sn &= Y < snow_line
        sm = cv2.GaussianBlur(sn.astype(np.float32), (0, 0), 1.2)[..., None]
        snow_c = lerp(col(176, 170, 222), col(255, 236, 240), light)
        c = lerp(c, snow_c, sm)
    c = lerp(c, HAZE, haze)
    # warm rim light along the ridge edge
    rim = np.exp(-np.clip(Y - top[None, :], 0, None) / 3.0) * face * 0.6
    c = c + rim[..., None] * col(255, 190, 150)
    return paint(img, m, c)

# distant ridges behind the waterfall (the "more mountains behind it")
for i, (base, amp, haze, seed) in enumerate([(206, 34, 0.62, 21), (232, 28, 0.48, 22), (252, 22, 0.36, 23)]):
    top = base + amp * fbm1(xs, seed) - 26 * np.exp(-((xs - 640 - (i - 1) * 140) / 150) ** 2)
    img = rock_layer(img, top, col(196, 160, 214), col(120, 100, 170), haze, snow_depth=10 + 6 * i, snow_line=base + 18, seed=seed)

# mist band between distant ridges and the big peaks
def soft_band(y0, thick, alpha, seed):
    n = noise2(seed, (64, 128, 256))
    return np.clip(np.exp(-((Y - y0 - n * 18) / thick) ** 2) * alpha * (0.8 + 0.4 * n), 0, 1)
img = paint(img, soft_band(268, 22, 0.55, 31), col(255, 220, 226))

# big peaks from the sketch (left apex ~x235, right apex ~x1110), steep inner faces down to the valley
nl = fbm1(xs, 41, base=1/150) * 14; nr = fbm1(xs, 42, base=1/150) * 14
left_peak = np.where(xs < 235, -24 + (235 - xs) * 0.42, -24 + (xs - 235) * 1.12) + nl
right_peak = np.where(xs > 1110, -36 + (xs - 1110) * 0.5, -36 + (1110 - xs) * 1.2) + nr
sub_peak = np.where(xs < 70, 30 + (70 - xs) * 0.3, 30 + (xs - 70) * 0.9) + nl * 0.6
big = np.minimum(np.minimum(left_peak, right_peak), sub_peak)
big = np.minimum(big, 340)
img = rock_layer(img, big, col(150, 132, 200), col(62, 58, 120), 0.12, snow_depth=70, snow_line=190, seed=43)

# central cliff that holds the waterfall: stepped basalt columns, a notch for the water
FALL_X0, FALL_X1, FALL_TOP, FALL_BOT = 622, 658, 246, 392
ridge = 234 + fbm1(xs, 51, base=1/60) * 7
ridge = ridge + 10 * np.exp(-((xs - 640) / 20) ** 2)                      # notch the water pours through
cliff_top = np.where(xs < 545, ridge + (545 - xs) * 2.4, ridge)
cliff_top = np.where(xs > 735, ridge + (xs - 735) * 2.4, cliff_top)
cliff_top = np.where((xs > 470) & (xs < 810), cliff_top, 999).astype(np.float32)
cm = mask_below(cliff_top)
r_ = np.random.default_rng(52)
cols_n = cv2.resize(r_.standard_normal((H // 70 + 2, W // 9 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
ledges = sum(np.exp(-((Y - (cliff_top[None, :] + d0 + 6 * noise2(300 + i, (32, 64)))) / 4.0) ** 2) for i, d0 in enumerate((30, 72, 118)))
side = np.clip((X - 640) / 120, -1, 1)
raw = np.clip(0.45 + side * 0.32 + cols_n * 0.22 - ledges * 0.25, 0, 1)
band = (smooth(0.36, 0.40, raw) * 0.5 + smooth(0.62, 0.66, raw) * 0.5)[..., None]
rc = lerp(col(34, 40, 76), col(128, 120, 170), band)
wet = np.exp(-((X - 640) / 46) ** 2)[..., None]
rc = lerp(rc, rc * 0.62 + col(20, 40, 70) * 0.38, wet * 0.8)
rc = lerp(rc, rc * 0.75, smooth(0, 150, Y - cliff_top[None, :])[..., None])
moss = np.clip(ledges * 1.4, 0, 1) * (1 - wet[..., 0] * 0.7)
rc = lerp(rc, col(76, 122, 104), (cv2.GaussianBlur(moss, (0, 0), 1.5) * 0.5)[..., None])
rim = np.exp(-np.clip(Y - cliff_top[None, :], 0, None) / 2.5) * 0.9
rc = rc + rim[..., None] * col(255, 186, 150) * 0.7
rc = lerp(rc, HAZE, 0.06)
img = paint(img, cm, rc)


# near slopes (dark blue in the sketch): V shape
nn1 = fbm1(xs, 61, base=1/120) * 10; nn2 = fbm1(xs, 62, base=1/120) * 10
near = np.minimum(140 + xs * 0.70 + nn1, 448 - (xs - 920) * 1.36 + nn2)
near_back = np.minimum(200 + xs * 0.55 + nn2, 448 - (xs - 860) * 1.05 + nn1)    # slightly hazier ridge just behind
img = rock_layer(img, near_back, col(90, 110, 150), col(40, 54, 92), 0.18, seed=63)
img = rock_layer(img, near, col(56, 92, 120), col(20, 34, 60), 0.0, seed=64)

# river/pool at the bottom of the valley
river_top = 384
water_m = ((Y > river_top) & (Y > near[None, :] - 400) & (Y < near[None, :])).astype(np.float32)
water_m = cv2.GaussianBlur(water_m, (5, 5), 0)
wy = np.clip(2 * river_top - Y, 0, H - 1).astype(np.int32)
refl_src = cv2.GaussianBlur(img, (0, 0), 2.5)
wcol = refl_src[wy, X.astype(np.int32)] * 0.7 + col(40, 80, 130) * 0.3
wcol = lerp(wcol, col(30, 50, 90), smooth(river_top, H, Y)[..., None] * 0.45)
fr = np.exp(-((X - 639) / 26) ** 2) * smooth(H, river_top, Y)
wcol = wcol + (fr * 0.45)[..., None] * col(255, 250, 250)
img = paint(img, water_m, wcol)

# ---------------- pines ----------------
def draw_pine(cr, x, y, h, dark, lit, hl, crh=None):
    w = h * 0.46; tiers = 8
    if crh is not None:
        g = cairo.LinearGradient(0, y - h, 0, y); g.add_color_stop_rgba(0, 1, 1, 1, 1); g.add_color_stop_rgba(1, 0, 0, 0, 1)
        crh.move_to(x, y - h); crh.line_to(x - w, y - h * 0.05); crh.line_to(x + w, y - h * 0.05); crh.close_path(); crh.set_source(g); crh.fill()
    cr.set_source_rgb(0.20, 0.13, 0.12); cr.rectangle(x - h * 0.025, y - h * 0.12, h * 0.05, h * 0.14); cr.fill()
    rr = np.random.default_rng(int(x * 7 + y))
    for k in range(tiers):
        f = k / (tiers - 1)
        ty = y - h + f * h * 0.74; th = h * (0.20 + 0.08 * f); tw = w * (0.22 + 0.78 * f)
        jag = [(rr.uniform(0.88, 1.0), rr.uniform(0.0, 0.08)) for _ in range(4)]
        for sgn, colr in ((-1, dark), (1, lit)):
            cr.move_to(x, ty)
            for j, (rx, dy) in enumerate(jag):
                u = (j + 1) / 4
                cr.line_to(x + sgn * tw * u * rx, ty + th * (0.55 + 0.5 * u) + dy * th)
                cr.line_to(x + sgn * tw * u * 0.86, ty + th * (0.5 + 0.45 * u))
            cr.line_to(x, ty + th * 0.85); cr.close_path()
            cr.set_source_rgb(*colr); cr.fill()
        cr.move_to(x + tw * 0.25, ty + th * 0.55); cr.line_to(x + tw * 0.95, ty + th * 1.0); cr.line_to(x + tw * 0.6, ty + th * 0.92); cr.close_path()
        cr.set_source_rgba(*hl, 0.28); cr.fill()
TREE_SURF = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); TREE_H = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
def forest(img, region, n, seed, scale):
    cr = cairo.Context(TREE_SURF); crh = cairo.Context(TREE_H)
    r = np.random.default_rng(seed); pts = []
    while len(pts) < n:
        x, y = r.uniform(*region[0]), r.uniform(*region[1])
        if y > near[int(np.clip(x, 0, W - 1))] + 10: pts.append((x, y))
    pts.sort(key=lambda p: p[1])
    for x, y in pts:
        k = np.clip((y - 180) / (H - 180), 0, 1)               # 0 = far up the slope, 1 = closest
        h = scale * (0.45 + 0.9 * k) * r.uniform(0.8, 1.2)
        hz = (1 - k) * 0.55
        mix = lambda c: tuple(float(v) for v in (np.array(c) * (1 - hz) + np.array([0.62, 0.55, 0.75]) * hz))
        draw_pine(cr, x, y, h, mix((0.04, 0.16, 0.17)), mix((0.10, 0.30, 0.26)), mix((1.0, 0.78, 0.62)), crh)
    return img
def cliff_pines(img):
    cr = cairo.Context(TREE_SURF); crh = cairo.Context(TREE_H)
    r = np.random.default_rng(9)
    for x in list(np.arange(552, 612, 7.5)) + list(np.arange(670, 735, 7.5)):
        x += r.uniform(-2, 2); y = cliff_top[int(x)] + 4
        draw_pine(cr, x, y, r.uniform(16, 28), (0.10, 0.20, 0.26), (0.20, 0.36, 0.36), (1.0, 0.78, 0.66), crh)
    return img
img = cliff_pines(img)
img = forest(img, ((0, 380), (190, 480)), 150, 71, 54)
img = forest(img, ((950, 1280), (110, 480)), 170, 72, 56)
# light green grass glow at the very bottom corners
gl = np.exp(-((X / 300) ** 2 + ((H - Y) / 70) ** 2)) + np.exp(-(((W - X) / 260) ** 2 + ((H - Y) / 80) ** 2))
GLOW = (gl * 0.22)[..., None] * col(150, 220, 110)

STATIC = np.clip(img, 0, 1)
_t = np.frombuffer(TREE_SURF.get_data(), np.uint8).reshape(H, W, 4).astype(np.float32) / 255
TREES = np.dstack([_t[..., [2, 1, 0]], _t[..., 3:4]])            # premultiplied rgb + alpha
TREE_HT = np.frombuffer(TREE_H.get_data(), np.uint8).reshape(H, W, 4)[..., 1].astype(np.float32) / 255
TREE_HT = cv2.GaussianBlur(TREE_HT, (0, 0), 1.5)

# ---------------- title layer ----------------
import os
FONT = os.environ.get("BANNER_FONT", "Montserrat.ttf")
def font(sz, wght):
    f = ImageFont.truetype(FONT, sz)
    try: f.set_variation_by_axes([wght])
    except Exception: pass
    return f
title = Image.new('RGBA', (W, H), (0, 0, 0, 0)); td = ImageDraw.Draw(title)
name = "Harsh Jogani"; fT = font(86, 650)
tw_ = td.textlength(name, font=fT); tx = (W - tw_) / 2; ty = 42
glow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
gd.text((tx, ty), name, font=fT, fill=(255, 170, 200, 210))
glow = glow.filter(ImageFilter.GaussianBlur(14))
shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(shadow)
sd.text((tx + 2, ty + 4), name, font=fT, fill=(40, 20, 70, 150)); shadow = shadow.filter(ImageFilter.GaussianBlur(4))
fill = Image.new('RGBA', (W, H), (0, 0, 0, 0)); fd = ImageDraw.Draw(fill); fd.text((tx, ty), name, font=fT, fill=(255, 255, 255, 255))
grad = np.zeros((H, W, 4), np.uint8)
gy = np.clip((Y - ty) / 100, 0, 1)
grad[..., 0] = 255; grad[..., 1] = (255 - 30 * gy).astype(np.uint8); grad[..., 2] = (255 - 10 * gy).astype(np.uint8)
grad[..., 3] = np.array(fill)[..., 3]
title = Image.alpha_composite(Image.alpha_composite(glow, shadow), Image.fromarray(grad))
td = ImageDraw.Draw(title)
sub = "ML Systems  ·  Full-stack  ·  Build, then measure"; fS = font(21, 500)
sw = td.textlength(sub, font=fS)
sh = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(sh).text(((W - sw) / 2 + 1, 148), sub, font=fS, fill=(40, 20, 70, 170))
title = Image.alpha_composite(title, sh.filter(ImageFilter.GaussianBlur(2)))
ImageDraw.Draw(title).text(((W - sw) / 2, 146), sub, font=fS, fill=(255, 244, 250, 255))
TITLE = np.array(title).astype(np.float32) / 255

# ---------------- animated parts ----------------
FR = 120; DUR = 50                         # 120 frames x 50 ms = 6 s seamless loop
FW = 80; V = 5; TEXH = FR * V
r9 = np.random.default_rng(81)
ft = cv2.resize(r9.standard_normal((TEXH // 10, FW // 3)).astype(np.float32), (FW, TEXH), interpolation=cv2.INTER_CUBIC)
ft2 = cv2.resize(r9.standard_normal((TEXH // 4, FW // 2)).astype(np.float32), (FW, TEXH), interpolation=cv2.INTER_CUBIC)
ft = np.vstack([ft, ft]); ft2 = np.vstack([ft2, ft2])
fog = [cv2.GaussianBlur(noise2(90 + k, (64, 128, 256)), (0, 0), 6) for k in range(3)]
def wisps(seed):
    r = np.random.default_rng(seed)
    a = cv2.resize(r.standard_normal((H // 9 + 2, W // 90 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(r.standard_normal((H // 4 + 2, W // 34 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    m = a * 0.7 + b * 0.35
    return cv2.GaussianBlur(smooth(-0.2, 1.0, m), (0, 0), 2.5)
WISP = [wisps(700 + k) for k in range(4)]
def fogcol(yc, spread):
    k = np.clip((Y - (yc - spread)) / (2 * spread), 0, 1)[..., None]
    return lerp(col(255, 238, 236), col(214, 210, 238), k)
FC = [fogcol(262, 20), fogcol(350, 30), fogcol(418, 28)]
billows = [(np.random.default_rng(400 + i).uniform(0, 1), np.random.default_rng(500 + i).uniform(-1, 1), np.random.default_rng(600 + i).uniform(0.6, 1.2)) for i in range(40)]
PLUME_N = cv2.GaussianBlur(noise2(820, (8, 16, 32), w=W // 2, h=H // 2), (0, 0), 1.5)
motes = [(rng.uniform(380, 900), rng.uniform(200, 420), rng.uniform(1.0, 2.2), rng.uniform(0, 6.28), rng.uniform(8, 26)) for _ in range(40)]
clouds = []
for k, (cx, cy, cw, ch) in enumerate([(150, 150, 260, 40), (470, 200, 300, 26), (820, 192, 280, 30), (1160, 120, 220, 36), (640, 226, 520, 22)]):
    n = noise2(100 + k, (32, 64), w=cw * 2, h=ch * 4)
    yy, xx = np.mgrid[0:ch * 4, 0:cw * 2].astype(np.float32)
    shape = np.exp(-(((xx - cw) / cw) ** 2 + ((yy - ch * 2) / ch) ** 2) * 1.6) * (0.65 + 0.7 * n)
    shape = cv2.GaussianBlur(np.clip(shape * 1.5 - 0.3, 0, 1), (0, 0), 3)
    shade = np.clip((yy - ch * 1.4) / (ch * 1.6), 0, 1)
    c = lerp(col(255, 236, 240), col(250, 160, 170), shade[..., None])
    clouds.append((cx - cw, cy - ch * 2, shape, c, rng.uniform(0, 6.28)))
def shift(a, dx, dy=0.0):
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def blit(img, x, y, a, c):
    h_, w_ = a.shape; x0, y0 = int(round(x)), int(round(y))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w_), min(H, y0 + h_)
    if xa >= xb or ya >= yb: return img
    aa = a[ya - y0:yb - y0, xa - x0:xb - x0][..., None]; cc = c[ya - y0:yb - y0, xa - x0:xb - x0] if c.ndim == 3 else c
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - aa) + cc * aa
    return img
near_mask = mask_below(near)
behind_near = 1 - near_mask
cliff_mask = cm
ang = np.arctan2(Y - SUN[1], X - SUN[0]); rr = np.sqrt((X - SUN[0]) ** 2 + (Y - SUN[1]) ** 2)
hh = FALL_BOT - FALL_TOP
fy, fx = np.mgrid[0:hh, 0:FW].astype(np.float32)
widen = 1 + (fy / hh) ** 1.3 * 0.7
half = (FALL_X1 - FALL_X0) / 2 * widen
dist = np.abs(fx - FW / 2)
veil = np.clip((half - dist) / 5, 0, 1)
spray_edge = np.clip(1 - np.abs(dist - half) / 5, 0, 1)
frames = []
for f in range(FR):
    t = f / FR; s2 = 2 * math.pi * t
    img = STATIC.copy()
    for sx, sy, ph in star_pts:
        a = 0.5 + 0.5 * math.sin(s2 * 2 + ph)
        yi, xi = int(sy), int(sx)
        if img[yi, xi].mean() < 0.75:
            img[yi, xi] = lerp(img[yi, xi], np.ones(3, np.float32), a * 0.8 * (1 - sy / 140))
    rays = (0.5 + 0.5 * np.sin(ang * 16 + 0.6 * math.sin(s2))) ** 12 * np.exp(-rr / 340) * behind_near * (0.09 + 0.03 * math.sin(s2))
    img = img + rays[..., None] * col(255, 220, 180)
    for (cx, cy, a, c, ph) in clouds:
        img = blit(img, cx + 12 * math.sin(s2 + ph), cy, a * 0.85, c)
    # far fog between the distant ridges and the cliff
    fb = np.exp(-((Y - 262) / 20) ** 2) * shift(WISP[0], 22 * math.sin(s2))
    img = paint(img, np.clip(fb * 0.42, 0, 1) * behind_near, FC[0])
    # waterfall: veil + fast streaks + side threads
    off = (f * V) % TEXH
    st1 = ft[TEXH - off: TEXH - off + hh]; st2 = ft2[TEXH - (off * 2) % TEXH: TEXH - (off * 2) % TEXH + hh]
    streak = np.clip(0.5 + st1 * 0.35 + st2 * 0.25, 0, 1)
    fc = lerp(col(150, 196, 236), col(255, 255, 255), (streak ** 1.4)[..., None])
    fa = veil * (0.7 + 0.3 * streak) + spray_edge * 0.25 * streak
    img = blit(img, FALL_X0 + (FALL_X1 - FALL_X0) / 2 - FW / 2, FALL_TOP, np.clip(fa, 0, 1), fc)
    for (tx_, ty0, ty1) in ((566, 272, 336), (714, 262, 324)):
        th_ = ty1 - ty0
        thread = ft[TEXH - off: TEXH - off + th_, 10:13]
        ta = np.clip(0.55 + thread * 0.4, 0, 1) * 0.85
        img = blit(img, tx_, ty0, ta, col(235, 245, 255))
        img = blit(img, tx_ - 6, ty1 - 4, np.exp(-((np.mgrid[0:8, 0:16][1] - 8) / 5.0) ** 2 - ((np.mgrid[0:8, 0:16][0] - 4) / 3.0) ** 2).astype(np.float32) * 0.6, col(255, 255, 255))
    img[FALL_TOP - 1:FALL_TOP + 2, FALL_X0 - 2:FALL_X1 + 2] = lerp(img[FALL_TOP - 1:FALL_TOP + 2, FALL_X0 - 2:FALL_X1 + 2], col(255, 255, 255), 0.85)
    # plunge foam
    foam = np.exp(-(((X - 640) / 52) ** 2 + ((Y - 393) / 7) ** 2)) * (0.75 + 0.35 * shift(fog[2], 30 * math.sin(s2 * 2)))
    img = paint(img, np.clip(foam, 0, 1) * behind_near, col(255, 255, 255))
    # rising mist plume (billows loop seamlessly)
    pl = np.zeros((H // 2, W // 2), np.float32)
    for ph, drift, sc in billows:
        u = (t + ph) % 1.0
        bx = (640 + drift * 70 * u + 8 * math.sin(s2 + ph * 6)) / 2
        by = (392 - 120 * u) / 2
        rad = (10 + 40 * u) * sc / 2
        alpha = math.sin(math.pi * u) ** 1.6 * 0.32
        cv2.circle(pl, (int(bx), int(by)), int(rad), alpha, -1, lineType=cv2.LINE_AA)
    pl = cv2.GaussianBlur(pl, (0, 0), 5) * (0.75 + 0.5 * shift(PLUME_N, 0, -60 * t % (H // 2)))
    pl = cv2.resize(pl, (W, H), interpolation=cv2.INTER_LINEAR)
    img = paint(img, np.clip(pl, 0, 0.7) * behind_near, col(255, 244, 248))
    # trees sway in the wind (premultiplied remap)
    sway = TREE_HT * (1.6 * np.sin(s2 + X * 0.011 + Y * 0.004) + 0.5 * np.sin(2 * s2 + X * 0.043))
    tr = cv2.remap(TREES, X - sway, Y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    img = img * (1 - tr[..., 3:4]) + tr[..., :3]
    img = img + GLOW
    # low valley fog over the lake, drifting both ways
    lf = np.exp(-((Y - 350) / 30) ** 2) * shift(WISP[1], -30 * math.sin(s2 + 1))
    img = paint(img, np.clip(lf * 0.5, 0, 1) * (1 - near_mask * 0.5), FC[1])
    lf2 = np.exp(-((Y - 418) / 28) ** 2) * shift(WISP[2], 38 * math.sin(s2 + 2))
    img = paint(img, np.clip(lf2 * 0.38, 0, 1), FC[2])
    # lake shimmer + waterfall reflection ripple
    rs = np.random.default_rng(7)
    for k in range(70):
        x0, y0 = rs.uniform(430, 900), rs.uniform(398, 446); ln = rs.uniform(6, 20); ph = rs.uniform(0, 6.28)
        a = max(0.0, math.sin(s2 * 2 + ph)) * 0.6
        xi = int(round(x0 + 5 * math.sin(s2 + ph))); yi = int(y0)
        if water_m[yi, min(W - 1, max(0, xi))] > 0.5:
            img[yi, max(0, xi):min(W, xi + int(ln))] = lerp(img[yi, max(0, xi):min(W, xi + int(ln))], col(255, 236, 222), a)
    ov = np.zeros((H, W), np.float32)
    for mx_, my_, r_m, ph, amp in motes:
        cv2.circle(ov, (int(mx_ + amp * math.sin(s2 + ph)), int(my_ - 10 * math.sin(s2 * 2 + ph))), int(r_m), 1.0, -1, lineType=cv2.LINE_AA)
    img = img + (cv2.GaussianBlur(ov, (0, 0), 2.0) * (0.55 + 0.35 * math.sin(s2 * 2)))[..., None] * col(255, 222, 204) * 0.8
    bright = np.clip(img - 0.8, 0, 1)
    img = img + cv2.GaussianBlur(bright, (0, 0), 12) * 0.55
    img = img * (1 - TITLE[..., 3:4]) + TITLE[..., :3] * TITLE[..., 3:4]
    frames.append(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)))

os.makedirs('assets', exist_ok=True)
frames[0].save('assets/sunrise-valley.webp', save_all=True, append_images=frames[1:], duration=DUR, loop=0, quality=80, method=4)
print('wrote assets/sunrise-valley.webp')
