"""Draws the demo input picture: "Lantern Bot", an original character made for this repository.
Run: python draw_lantern_bot.py  ->  lantern_bot.png (1024x1024). Needs Pillow only."""
from PIL import Image, ImageDraw, ImageFilter

S = 4                      # supersample factor
W = 1024 * S
img = Image.new("RGB", (W, W), (236, 238, 240))
d = ImageDraw.Draw(img)
def P(*v): return [int(x * S) for x in v]
OUT = (38, 42, 52); TEAL = (46, 150, 160); TEAL_D = (30, 108, 120); TEAL_L = (96, 196, 200)
CREAM = (244, 236, 214); AMBER = (255, 184, 60); AMBER_L = (255, 226, 150); GREY = (120, 128, 140); GREY_D = (84, 90, 102)
LW = 7 * S
def rr(box, r, fill): d.rounded_rectangle(P(*box), radius=r * S, fill=fill, outline=OUT, width=LW)
def el(box, fill, w=LW): d.ellipse(P(*box), fill=fill, outline=OUT, width=w)

# ground shadow
sh = Image.new("L", (W, W), 0); ImageDraw.Draw(sh).ellipse(P(300, 905, 724, 965), fill=110)
sh = sh.filter(ImageFilter.GaussianBlur(14 * S)); img.paste((170, 174, 180), mask=sh); d = ImageDraw.Draw(img)

# legs and feet
for x in (410, 560):
    rr((x, 720, x + 54, 880), 18, GREY)
    rr((x - 26, 862, x + 80, 925), 26, TEAL_D)
# arms (behind body)
for x0, x1 in ((258, 318), (706, 766)):
    rr((x0, 500, x1, 700), 26, GREY)
    el((x0 - 12, 680, x1 + 12, 764), TEAL)
# shoulders
el((286, 462, 366, 542), GREY_D); el((658, 462, 738, 542), GREY_D)
# body
rr((330, 440, 694, 760), 70, TEAL)
d.rounded_rectangle(P(352, 462, 430, 730), radius=40 * S, fill=TEAL_L)          # highlight strip
rr((420, 520, 604, 680), 30, CREAM)                                            # chest panel
el((468, 556, 556, 644), AMBER)                                                # chest lamp
el((492, 580, 532, 620), AMBER_L, w=0)
for i in range(3): d.rounded_rectangle(P(444, 700 + i * 0, 444, 700), radius=1, fill=OUT)
# neck
rr((478, 400, 546, 452), 10, GREY_D)
# head: a lantern
rr((352, 150, 672, 412), 60, CREAM)
rr((392, 196, 632, 366), 40, (44, 50, 64))                                     # face glass
for cx in (462, 562):                                                          # eyes
    el((cx - 34, 236, cx + 34, 304), AMBER, w=5 * S)
    d.ellipse(P(cx - 14, 250, cx + 6, 270), fill=AMBER_L)
d.arc(P(482, 300, 542, 344), start=20, end=160, fill=AMBER, width=6 * S)        # smile
# lantern cap and handle
rr((402, 112, 622, 164), 22, TEAL_D)
d.arc(P(442, 40, 582, 190), start=180, end=360, fill=OUT, width=LW + 2 * S)
el((492, 22, 532, 62), AMBER)
# ear bolts
el((326, 258, 366, 318), GREY); el((658, 258, 698, 318), GREY)

img.resize((1024, 1024), Image.LANCZOS).save(__file__.replace("draw_lantern_bot.py", "lantern_bot.png"))
