"""Figure for the toy demo. Toy illustration on synthetic data only.

Uses matplotlib (Agg backend) when it is installed. If it is not, falls
back to a tiny standard-library PNG writer with a 5x7 bitmap font, so the
demo always runs end to end with a plain `python3`.
"""
import struct
import zlib

STYLES = [("o", "-", "0.0"), ("s", "--", "0.35"), ("^", "-.", "0.55"), ("D", ":", "0.2")]
XLABEL = "distractor instances per returned list (m)"


def save_figure(path, d):
    """Write the two-panel figure. Returns the name of the renderer used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        _fallback_png(path, d)
        return "stdlib fallback (matplotlib not installed)"
    _matplotlib_png(plt, path, d)
    return "matplotlib"


def _matplotlib_png(plt, path, d):
    ms, rhos = d["m_values"], d["rho_values"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.8), dpi=120)
    for k, rho in enumerate(rhos):
        mk, ls, col = STYLES[k % len(STYLES)]
        lab = "argument check reliability %.1f" % rho
        ax1.plot(ms, d["ana"][rho], linestyle=ls, color=col, lw=1.2)
        ax1.plot(ms, d["sim"][rho], linestyle="none", marker=mk, color=col,
                 mfc="white", label=lab)
        ax2.plot(ms, d["argfail"][rho], linestyle=ls, marker=mk, color=col,
                 mfc="white", lw=1.2, label=lab)
    ax1.set_ylabel("task success rate")
    ax1.set_title("(a) success. markers simulated, lines analytic", fontsize=9)
    ax2.set_ylabel("share of failures from a wrong argument")
    ax2.set_title("(b) what the failures are", fontsize=9)
    for ax in (ax1, ax2):
        ax.set_xlabel(XLABEL, fontsize=8)
        ax.set_xticks(ms)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=7, loc="lower left")
    fig.suptitle("Toy illustration on synthetic data. A type-level value scores "
                 "all argument bindings equally", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 5x7 bitmap font for the fallback renderer. Each row is 5 bits, left to right.
FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0), ".": (0, 0, 0, 0, 0, 0x0C, 0x0C),
    ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08), "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "=": (0, 0, 0x1F, 0, 0x1F, 0, 0), "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E), "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F), "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02), "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E), "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E), "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11), "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E), "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F), "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F), "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E), "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11), "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11), "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E), "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D), "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E), "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E), "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A), "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04), "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
}


class _Canvas:
    """Minimal 8-bit grayscale raster (255 is white, 0 is black)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0, r=0):
        for yy in range(y - r, y + r + 1):
            for xx in range(x - r, x + r + 1):
                if 0 <= xx < self.w and 0 <= yy < self.h:
                    self.px[yy * self.w + xx] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, r=0):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            if dash and (i // dash) % 2:
                continue
            self.dot(round(x0 + (x1 - x0) * i / n), round(y0 + (y1 - y0) * i / n), v, r)

    def text(self, x, y, s, scale=1, v=0):
        for ch in s.upper():
            for ry, bits in enumerate(FONT.get(ch, FONT[" "])):
                for rx in range(5):
                    if (bits >> (4 - rx)) & 1:
                        for sy in range(scale):
                            for sx in range(scale):
                                self.dot(x + rx * scale + sx, y + ry * scale + sy, v)
            x += 6 * scale

    def marker(self, x, y, kind, v=0):
        r = 4
        if kind == 0:
            self.dot(x, y, v, r)
        elif kind == 1:
            self.line(x - r, y - r, x + r, y - r, v)
            self.line(x + r, y - r, x + r, y + r, v)
            self.line(x + r, y + r, x - r, y + r, v)
            self.line(x - r, y + r, x - r, y - r, v)
        elif kind == 2:
            self.line(x - r, y - r, x + r, y + r, v, r=1)
            self.line(x - r, y + r, x + r, y - r, v, r=1)
        else:
            self.line(x - r, y, x + r, y, v, r=1)
            self.line(x, y - r, x, y + r, v, r=1)


def _xmap(m, ms, x0, x1, pad=15):
    span = (max(ms) - min(ms)) or 1
    return int(round(x0 + pad + (m - min(ms)) / span * (x1 - x0 - 2 * pad)))


def _ymap(v, y0, y1):
    v = min(max(v, 0.0), 1.0)
    return int(round(y1 - v * (y1 - y0)))


def _write_png(path, w, h, gray):
    raw = b"".join(b"\x00" + bytes(gray[y * w:(y + 1) * w]) for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def _fallback_png(path, d):
    """Same two panels as the matplotlib figure, drawn with the stdlib only."""
    w, h = 900, 600
    c = _Canvas(w, h)
    title = "TOY ILLUSTRATION ON SYNTHETIC DATA"
    c.text((w - len(title) * 12) // 2, 14, title, 2)
    ms, rhos = d["m_values"], d["rho_values"]
    grays = [0, 110, 160, 60]
    panels = [((80, 80, 420, 450), "sim", "(A) TASK SUCCESS. MARKERS SIM, DASHED ANALYTIC"),
              ((530, 80, 870, 450), "argfail", "(B) SHARE OF FAILURES FROM WRONG ARGUMENT")]
    for (x0, y0, x1, y1), key, label in panels:
        c.text(x0, y0 - 16, label)
        c.line(x0, y0, x1, y0)
        c.line(x1, y0, x1, y1)
        c.line(x1, y1, x0, y1)
        c.line(x0, y1, x0, y0)
        for i in range(6):
            py = _ymap(i / 5, y0, y1)
            c.line(x0 - 4, py, x0, py)
            c.text(x0 - 26, py - 3, "%.1f" % (i / 5))
        for m in ms:
            px = _xmap(m, ms, x0, x1)
            c.line(px, y1, px, y1 + 4)
            c.text(px - 2, y1 + 8, str(m))
        c.text(x0 + 40, y1 + 24, "DISTRACTOR INSTANCES PER LIST (M)")
        for k, rho in enumerate(rhos):
            g = grays[k % len(grays)]
            line_vals = d["ana"][rho] if key == "sim" else d[key][rho]
            lpts = [(_xmap(m, ms, x0, x1), _ymap(v, y0, y1)) for m, v in zip(ms, line_vals)]
            for a, b in zip(lpts, lpts[1:]):
                c.line(a[0], a[1], b[0], b[1], v=g, dash=5 if key == "sim" else 0)
            for m, v in zip(ms, d[key][rho]):
                c.marker(_xmap(m, ms, x0, x1), _ymap(v, y0, y1), k, g)
    for k, rho in enumerate(rhos):
        x = 80 + k * 200
        c.marker(x, 518, k, grays[k % len(grays)])
        c.text(x + 10, 515, "CHECK RELIABILITY %.1f" % rho)
    c.text(80, 560, "FALLBACK RENDERER (MATPLOTLIB NOT INSTALLED)")
    _write_png(path, w, h, c.px)
