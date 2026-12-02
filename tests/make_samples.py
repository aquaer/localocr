"""Membuat sampel uji sintetis + teks acuan (ground truth) di tests/samples.

Jalankan:  python tests/make_samples.py
Hasilnya sengaja deterministik (seed tetap). Sampel sintetis relatif MUDAH; angka CER pada
sampel ini bukan jaminan akurasi pada dokumen nyata (lihat README).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "samples"
FONTS = {
    "serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "sans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "libserif": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
}

ID_TEXT = [
    "Pada tahun 2023, produksi padi nasional mencapai 53,98 juta ton gabah kering giling (GKG), "
    "turun sekitar 1,4% dibandingkan tahun sebelumnya. Penurunan ini dipengaruhi oleh fenomena "
    "El Nino yang menyebabkan musim kemarau lebih panjang di sebagian besar wilayah Indonesia.",
    "Pemerintah kemudian menerbitkan kebijakan impor beras sebesar 3,5 juta ton untuk menjaga "
    "stabilitas harga. Menurut data Badan Pusat Statistik, harga rata-rata beras medium pada "
    "bulan Desember berada di kisaran Rp13.500 per kilogram.",
    "Para petani di Jawa Tengah, Jawa Timur, dan Sulawesi Selatan berharap curah hujan "
    "kembali normal pada awal 2024 sehingga masa tanam dapat dimulai tepat waktu.",
]
EN_TEXT = [
    "Optical character recognition converts images of printed text into machine-readable "
    "characters. Modern engines rely on recurrent neural networks that read a whole line of "
    "text at once, which makes them far more robust than older, glyph-by-glyph approaches.",
    "Accuracy depends strongly on the input: resolution of at least 300 DPI, good contrast, "
    "straight lines of text, and clean backgrounds all improve results. In 2019, a benchmark "
    "of 1,250 scanned pages reported an average word error rate below 3%.",
    "Pre-processing such as deskewing, denoising, and shadow removal is therefore an essential "
    "part of any serious document pipeline.",
]
SKEW_TEXT = [
    "Laporan keuangan semester pertama menunjukkan pendapatan sebesar Rp2,75 miliar, naik 12% "
    "dibandingkan periode yang sama tahun lalu. Kenaikan terutama berasal dari penjualan "
    "layanan digital di Jakarta, Bandung, dan Surabaya.",
    "Biaya operasional tercatat Rp1,98 miliar atau 72% dari pendapatan. Manajemen menargetkan "
    "efisiensi hingga 65% pada semester kedua melalui otomatisasi proses administrasi.",
]
COL_LEFT = [
    "Koperasi desa merupakan lembaga ekonomi yang dimiliki dan dikelola oleh anggotanya sendiri. "
    "Setiap anggota memiliki hak suara yang sama dalam rapat tahunan, tanpa memandang jumlah "
    "simpanan yang dimiliki.",
    "Keuntungan koperasi dibagikan sebagai sisa hasil usaha sesuai dengan besarnya jasa "
    "masing-masing anggota.",
]
COL_RIGHT = [
    "Di banyak daerah, koperasi membantu petani memperoleh pupuk, benih, dan pinjaman modal "
    "dengan bunga rendah. Pada tahun 2022 tercatat lebih dari 127.000 koperasi aktif di seluruh "
    "Indonesia.",
    "Tantangan utama saat ini adalah digitalisasi pembukuan dan peningkatan kemampuan pengurus.",
]


def font(name: str, pt: float, dpi: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTS[name], int(round(pt / 72 * dpi)))


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_page(paras, fname="serif", pt=11.0, dpi=300, size=(1748, 1500), margin=160, x0=None, width=None,
                canvas=None, y0=None):
    img = canvas or Image.new("L", size, 255)
    d = ImageDraw.Draw(img)
    f = font(fname, pt, dpi)
    lh = int(f.size * 1.45)
    x = margin if x0 is None else x0
    y = margin if y0 is None else y0
    max_w = (size[0] - 2 * margin) if width is None else width
    for p in paras:
        for ln in wrap(d, p, f, max_w):
            d.text((x, y), ln, font=f, fill=0)
            y += lh
        y += int(lh * 0.7)
    return img


def save_truth(name: str, paras) -> None:
    (OUT / f"{name}.txt").write_text("\n\n".join(paras) + "\n", encoding="utf-8")


def add_noise_shadow(img: Image.Image, sigma=14, seed=7) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 0.62 + 0.38 * (xx / w * 0.6 + (1 - yy / h) * 0.4)   # gradien cahaya/bayangan
    a = a * shade + rng.normal(0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def make_table() -> tuple[Image.Image, list[list[str]]]:
    rows = [["No", "Nama Barang", "Jumlah", "Harga"],
            ["1", "Beras Premium", "25 kg", "Rp350.000"],
            ["2", "Minyak Goreng", "12 liter", "Rp204.000"],
            ["3", "Gula Pasir", "10 kg", "Rp158.500"],
            ["4", "Telur Ayam", "5 kg", "Rp142.000"]]
    img = Image.new("L", (1500, 700), 255)
    d = ImageDraw.Draw(img)
    f = font("sans", 12, 300)
    col_w = [130, 520, 330, 420]
    x0, y0, rh = 40, 60, 110
    xs = [x0]
    for w in col_w:
        xs.append(xs[-1] + w)
    for r in range(len(rows) + 1):
        d.line([(x0, y0 + r * rh), (xs[-1], y0 + r * rh)], fill=0, width=4)
    for x in xs:
        d.line([(x, y0), (x, y0 + len(rows) * rh)], fill=0, width=4)
    for r, row in enumerate(rows):
        for c, txt in enumerate(row):
            d.text((xs[c] + 24, y0 + r * rh + 34), txt, font=f, fill=0)
    return img, rows


def make_photo(src: Image.Image) -> Image.Image:
    """Halaman difoto miring dengan latar gelap (uji koreksi perspektif)."""
    page = cv2.cvtColor(np.asarray(src.resize((1400, int(1400 * src.height / src.width)))), cv2.COLOR_GRAY2BGR)
    h, w = page.shape[:2]
    canvas = (60, 70, 80)
    out_w, out_h = w + 500, h + 500
    dst = np.float32([[170, 90], [w + 330, 190], [w + 250, h + 330], [120, h + 400]])
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    warped = cv2.warpPerspective(page, m, (out_w, out_h), borderValue=canvas)
    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Bersih (Indonesia, serif)
    im = render_page(ID_TEXT, "serif", 11)
    im.save(OUT / "clean_id.png", dpi=(300, 300)); save_truth("clean_id", ID_TEXT)
    # 2. Bersih (Inggris, sans)
    im2 = render_page(EN_TEXT, "sans", 11)
    im2.save(OUT / "clean_en.png", dpi=(300, 300)); save_truth("clean_en", EN_TEXT)
    # 3. Dua kolom
    size = (1748, 1100)
    canvas = Image.new("L", size, 255)
    render_page(COL_LEFT, "libserif", 11, size=size, margin=120, x0=120, width=700, canvas=canvas)
    render_page(COL_RIGHT, "libserif", 11, size=size, margin=120, x0=910, width=700, canvas=canvas)
    canvas.save(OUT / "two_col.png", dpi=(300, 300)); save_truth("two_col", COL_LEFT + COL_RIGHT)
    # 4. Miring + noise + bayangan
    base = render_page(SKEW_TEXT, "libserif", 12, size=(1748, 1100))
    base = base.rotate(3.5, resample=Image.BICUBIC, fillcolor=255, expand=False)
    add_noise_shadow(base).save(OUT / "skewed_noisy.png", dpi=(300, 300)); save_truth("skewed_noisy", SKEW_TEXT)
    # 4b. Scan miring + noise kuat + bayangan (regresi: dulu salah dideteksi sebagai 'foto berperspektif')
    nb = render_page(EN_TEXT[:2], "libserif", 12, size=(1748, 1100)).rotate(3.1209, resample=Image.BICUBIC, fillcolor=255)
    add_noise_shadow(nb, sigma=22.7735, seed=449).save(OUT / "noisy_shadow.png", dpi=(300, 300))
    save_truth("noisy_shadow", EN_TEXT[:2])
    # 5. Resolusi rendah (100 DPI)
    lo = render_page(EN_TEXT[:2], "sans", 11, dpi=100, size=(600, 420), margin=50)
    lo.save(OUT / "lowres.png", dpi=(100, 100)); save_truth("lowres", EN_TEXT[:2])
    # 6. Foto berperspektif (JPEG)
    photo = make_photo(render_page(ID_TEXT[:2], "serif", 11, size=(1748, 1000)))
    photo.save(OUT / "photo.jpg", quality=88); save_truth("photo", ID_TEXT[:2])
    # 7. Tabel
    tbl, rows = make_table()
    tbl.save(OUT / "table.png", dpi=(300, 300))
    (OUT / "table.tsv").write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    # 8. PDF hasil scan (2 halaman, hanya gambar) dan PDF dengan lapisan teks
    import pymupdf as fitz
    doc = fitz.open()
    for pth in ("clean_id.png", "clean_en.png"):
        pix = Image.open(OUT / pth)
        page = doc.new_page(width=pix.width * 72 / 300, height=pix.height * 72 / 300)
        page.insert_image(page.rect, filename=str(OUT / pth))
    doc.save(OUT / "scan.pdf"); doc.close()
    save_truth("scan", ID_TEXT + EN_TEXT)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 760), "\n\n".join(EN_TEXT), fontsize=11, fontname="helv")
    doc.save(OUT / "textlayer.pdf"); doc.close()
    save_truth("textlayer", EN_TEXT)
    print("Sampel dibuat di", OUT)


if __name__ == "__main__":
    main()
