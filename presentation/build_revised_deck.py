"""Build the complete 18-slide revised AI31203 presentation directly from verified 51-run CSVs & plots."""
import csv
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

RES_DIR = Path("results/polsar_sf/polsar_sf_60ep")
PLOT_DIR = RES_DIR / "plots"
ASSET_DIR = Path("presentation/assets")
OUT_PPTX = Path("presentation/AI31203_Revised_Project_Presentation.pptx")

NAVY = RGBColor(15, 41, 74)
TEAL = RGBColor(14, 124, 123)
BLUE = RGBColor(31, 97, 141)
CRIMSON = RGBColor(185, 28, 28)
AMBER = RGBColor(180, 83, 9)
SLATE = RGBColor(45, 55, 72)
MUTED = RGBColor(100, 116, 139)
ICE = RGBColor(244, 247, 250)
MINT = RGBColor(232, 248, 245)
WARM = RGBColor(254, 245, 231)
ROSE = RGBColor(254, 242, 242)
BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)
TOTAL_SLIDES = 18


def load_data():
    summary = {r["variant"]: {k: (float(v) if k not in ("variant", "label") else v) for k, v in r.items()}
               for r in csv.DictReader(open(RES_DIR / "summary.csv"))}
    noise = {}
    for r in csv.DictReader(open(RES_DIR / "noise_summary.csv")):
        noise[(r["variant"], r["snr_db"])] = (float(r["mse_mean"]), float(r["h_alpha_oa_mean"]))
    paired = list(csv.DictReader(open(RES_DIR / "paired_deltas.csv")))
    return summary, noise, paired


def add_fitted_image(slide, img_path, x, y, max_w, max_h):
    with Image.open(img_path) as im:
        pw, ph = im.size
    scale = min(max_w / pw, max_h / ph)
    w, h = pw * scale, ph * scale
    left = x + (max_w - w) / 2.0
    top = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def add_card(slide, x, y, w, h, title=None, bullets=None, fc=ICE, ec=BORDER, title_color=NAVY, font_size=10.5, title_size=12.2):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.04
    shape.fill.solid(); shape.fill.fore_color.rgb = fc
    shape.line.color.rgb = ec; shape.line.width = Pt(1.0)
    tf = shape.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.15); tf.margin_right = Inches(0.13)
    tf.margin_top = Inches(0.09); tf.margin_bottom = Inches(0.07)
    first = True
    if title:
        p = tf.paragraphs[0]
        r = p.add_run(); r.text = title
        r.font.name = "Calibri"; r.font.size = Pt(title_size); r.font.bold = True; r.font.color.rgb = title_color
        p.space_after = Pt(4.0)
        first = False
    if bullets:
        for b in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False; p.space_after = Pt(2.8)
            if isinstance(b, tuple):
                lead, body = b
                r1 = p.add_run(); r1.text = "• " + lead + " "
                r1.font.name = "Calibri"; r1.font.size = Pt(font_size); r1.font.bold = True; r1.font.color.rgb = NAVY
                r2 = p.add_run(); r2.text = body
                r2.font.name = "Calibri"; r2.font.size = Pt(font_size); r2.font.color.rgb = SLATE
            else:
                r = p.add_run(); r.text = "• " + b
                r.font.name = "Calibri"; r.font.size = Pt(font_size); r.font.color.rgb = SLATE
    return shape


def add_banner(slide, x, y, w, h, lead, text, fc=MINT, ec=TEAL, lead_col=TEAL, font_size=10.0):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.10
    shape.fill.solid(); shape.fill.fore_color.rgb = fc
    shape.line.color.rgb = ec; shape.line.width = Pt(1.1)
    tf = shape.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.15); tf.margin_right = Inches(0.13)
    tf.margin_top = Inches(0.04); tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    r1 = p.add_run(); r1.text = lead + " "
    r1.font.name = "Calibri"; r1.font.size = Pt(font_size); r1.font.bold = True; r1.font.color.rgb = lead_col
    r2 = p.add_run(); r2.text = text
    r2.font.name = "Calibri"; r2.font.size = Pt(font_size); r2.font.color.rgb = SLATE
    return shape


def add_header_footer(slide, num, title, subtitle=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.12), Inches(12.43), Inches(0.62))
    tf = tb.text_frame; tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.name = "Calibri"; r.font.size = Pt(21.0); r.font.bold = True; r.font.color.rgb = NAVY
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.name = "Calibri"; r2.font.size = Pt(10.0); r2.font.color.rgb = MUTED

    rule_y = 0.79 if subtitle else 0.70
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(rule_y), Inches(12.43), Inches(0.018))
    rule.fill.solid(); rule.fill.fore_color.rgb = TEAL; rule.line.fill.background()

    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(7.06), Inches(12.43), Inches(0.01))
    fline.fill.solid(); fline.fill.fore_color.rgb = BORDER; fline.line.fill.background()

    fl = slide.shapes.add_textbox(Inches(0.45), Inches(7.09), Inches(10.5), Inches(0.32))
    p = fl.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "AI31203: Signal Processing Foundations for AI & ML (IIT Kharagpur)  |  Revised Course Project"
    r.font.name = "Calibri"; r.font.size = Pt(9); r.font.color.rgb = MUTED

    fr = slide.shapes.add_textbox(Inches(11.3), Inches(7.09), Inches(1.58), Inches(0.32))
    p = fr.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = f"{num:02d} / {TOTAL_SLIDES:02d}"
    r.font.name = "Calibri"; r.font.size = Pt(9.5); r.font.bold = True; r.font.color.rgb = NAVY


def style_table(table, headers, rows, col_widths, font_size=9.0, highlight_rows=None, align_cols=None, row_height=None, pad_v=0.02):
    highlight_rows = highlight_rows or {}
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)
    if row_height:
        for r_i in range(len(rows) + 1):
            table.rows[r_i].height = Inches(row_height)
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05)
        cell.margin_top = Inches(pad_v); cell.margin_bottom = Inches(pad_v)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if (align_cols and align_cols[j] == "l") else PP_ALIGN.CENTER
        r = p.add_run(); r.text = h
        r.font.name = "Calibri"; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE
    for i, row in enumerate(rows, start=1):
        bg = highlight_rows.get(i - 1, WHITE if i % 2 == 1 else ICE)
        bold_row = (i - 1) in highlight_rows
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(pad_v); cell.margin_bottom = Inches(pad_v)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (align_cols and align_cols[j] == "l") else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name = "Calibri"; r.font.size = Pt(font_size)
            r.font.bold = bold_row or (j == 0)
            r.font.color.rgb = NAVY if j == 0 else SLATE


def build_deck():
    summary, noise, paired = load_data()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: TITLE ---
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid(); accent.fill.fore_color.rgb = TEAL; accent.line.fill.background()
    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(4.30), Inches(11.5), Inches(0.035))
    stripe.fill.solid(); stripe.fill.fore_color.rgb = TEAL; stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(0.98), Inches(11.6), Inches(3.15))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "AI31203: SIGNAL PROCESSING FOUNDATIONS FOR AI & ML  •  REVISED COURSE PROJECT"
    r.font.name = "Calibri"; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = RGBColor(94, 234, 212)
    p.space_after = Pt(14)

    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = "Shift-Equivariant Complex-Valued Autoencoders\nfor Polarimetric SAR Reconstruction"
    r2.font.name = "Calibri"; r2.font.size = Pt(34); r2.font.bold = True; r2.font.color.rgb = WHITE
    p2.space_after = Pt(12)

    p3 = tf.add_paragraph()
    r3 = p3.add_run(); r3.text = "Diagnosing Monomial Growth in PolyDec, Proposing Bounded ChebyPolyDec, and Analyzing Phase & 2D-FFT Multirate Behavior on Real RADARSAT-2 San Francisco PolSAR Data (51 GPU Runs, 107 Unit Tests)"
    r3.font.name = "Calibri"; r3.font.size = Pt(14.8); r3.font.color.rgb = RGBColor(203, 213, 225)

    meta_tb = s1.shapes.add_textbox(Inches(0.9), Inches(4.58), Inches(11.6), Inches(2.2))
    mtf = meta_tb.text_frame; mtf.word_wrap = True
    for idx, (k, v) in enumerate([
        ("Team Members:  ", "M B Thejesshwar  |  Ruthvik Devarakonda  |  Saichandan"),
        ("Course Instructor:  ", "Prof. Mahesh Mohan M R  •  Department of Artificial Intelligence, IIT Kharagpur"),
        ("Reference Paper:  ", "Gabot et al., Shift-Equivariant Complex-Valued Convolutional Neural Networks (WACV 2026)"),
        ("Code & Verified Results:  ", "https://github.com/ruthvik3105-netizen/PolyDec-Ablation-CVNN"),
    ]):
        p = mtf.paragraphs[0] if idx == 0 else mtf.add_paragraph(); p.space_after = Pt(7)
        rk = p.add_run(); rk.text = k; rk.font.name = "Calibri"; rk.font.size = Pt(12.5); rk.font.bold = True; rk.font.color.rgb = RGBColor(94, 234, 212)
        rv = p.add_run(); rv.text = v; rv.font.name = "Calibri"; rv.font.size = Pt(12.5); rv.font.color.rgb = WHITE

    # --- SLIDE 2: Q1 MOTIVATION & RESEARCH QUESTIONS ---
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, 2, "Motivation: Why Complex-Valued & Shift-Equivariant CNNs?", "Course Milestone Q1 — Problem Selection & Signal Processing Motivation")
    add_card(s2, 0.45, 0.94, 6.05, 2.82, "Why Complex-Valued Networks for PolSAR?", [
        ("Physical Complex Signals:", "Polarimetric SAR measures a 3×3 Hermitian coherency matrix T3 whose off-diagonal terms (T12, T13, T23) carry critical inter-channel phase."),
        ("Phase Sensitivity:", "Coherent phase helps separate surface (ocean), double-bounce (urban), and volume (vegetation) scattering mechanisms."),
        ("Dual-RVNN Representation:", "Stacking Re/Im into real channels with real ReLUs does not directly enforce complex phase coupling, which can hurt phase-sensitive reconstruction."),
    ])
    add_card(s2, 6.83, 0.94, 6.05, 2.82, "Why Shift Equivariance Matters in Reconstruction", [
        ("Circular Equivariance Law:", "Under circular boundary conditions, shifting the input by Δ should shift the reconstructed output identically: f(T_Δ x) = T_Δ f(x)."),
        ("Standard CNN Defect:", "Fixed stride-2 sampling D2(z)[n] = z[2n] grabs fixed indices regardless of shift, introducing >20% max translation error."),
        ("The Projection Bottleneck:", "Complex Learnable Polyphase Sampling (LPS) requires mapping complex logits ℂ⁴ → ℝ⁴ before Gumbel-Softmax / argmax."),
    ])
    add_card(s2, 0.45, 3.94, 12.43, 2.96, "Four Research Questions Investigated on Real RADARSAT-2 San Francisco PolSAR (51 GPU Runs)", [
        ("RQ1 (Complex & Equivariant Priors):", "How do full CVNNs + shift-equivariant sampling compare on complex MSE, off-diagonal Phase MAE, and Cloude-Pottier H–α metrics against Strided, LPF, APS, and parameter-matched Dual-RVNN baselines?"),
        ("RQ2 (PolyDec Degree Behavior & Bounded Basis):", "How does PolyDec degree (D1–D6) scale compared to Norm/MLP, why do higher degrees degrade accuracy, and does a bounded tensor-product Chebyshev basis (ChebyPolyDec, 0 extra params vs. same-degree PolyDec) improve stability?"),
        ("RQ3 (Controlled Complex AWGN Robustness):", "How do equivariant CVNNs, PolyDec degrees, Dual-RVNN, and anti-aliased LPF behave under matched 30, 20, 10, and 0 dB complex AWGN?"),
        ("RQ4 (AI31203 Signal Processing Ablations):", "What is the empirical effect of (a) phase-preserving modReLU vs. Split-ReLU, and (b) post-upsampling 2D low-pass filtering in the 2D-FFT spatial frequency domain?"),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=10.2)

    # --- SLIDE 3: Q2 LITERATURE REVIEW ---
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, 3, "Literature Review & Positioning of Our Study", "Course Milestone Q2 — From Anti-Aliasing & Real Polyphase Sampling to Bounded Complex Projections")
    t3 = s3.shapes.add_table(7, 6, Inches(0.45), Inches(0.96), Inches(12.43), Inches(4.52))
    style_table(t3.table,
                ["Work / Method", "Domain", "Shift Equiv.", "Sampling Rule", "ℂ → ℝ Projection", "Key Gap Addressed Here"],
                [
                    ["BlurPool / LPF (Zhang, ICML 2019)", "ℝ", "Approx. only", "Fixed LPF + stride-2", "N/A", "Attenuates HF SAR edges; still breaks shift"],
                    ["APS (Chaman & Dokmanić, CVPR 2021)", "ℝ", "Provable*", "Hardcoded max ℓp norm", "N/A", "Non-learnable; norm ties can break on smooth ocean"],
                    ["LPS (Rojas-Gomez et al., NeurIPS 2022)", "ℝ", "Provable*", "Learned CNN + Gumbel", "N/A", "Real-valued only; no complex phase coupling"],
                    ["Deep Complex Nets (Trabelsi, ICLR 2018)", "ℂ", "Broken", "Standard strided conv", "N/A", "No shift equivariance under downsampling"],
                    ["Gabot et al. (WACV 2026) [Ref. Paper]", "ℂ", "Provable*", "Complex LPS + Gumbel", "Norm, PolyDec, MLP", "Degree scaling & high-order growth unexamined"],
                    ["This Study (51 Real PolSAR Runs)", "ℂ (T3)", "Provable* (num. ≈0)", "17-variant benchmark", "Norm, D1–D6, Cheby, MLP", "Empirical ChebyPolyDec improvement + 2D-FFT & AWGN"],
                ], [2.75, 0.85, 1.48, 1.98, 1.95, 3.42], font_size=9.3, highlight_rows={5: MINT}, align_cols=["l", "c", "c", "l", "l", "l"])
    add_banner(s3, 0.45, 5.72, 12.43, 1.15, "Positioning & Scope (*Equivariance Condition):",
               "Theoretical circular shift equivariance holds assuming unique maximum phase scores (or an equivariant tie-breaking rule). Gabot et al. (WACV 2026) introduced PolyDec between Norm and MLP without examining degree scaling, Stage-2 logit growth, activation phase preservation, or 2D-FFT spectra. We diagnose 7-order Stage-2 monomial growth and demonstrate consistent empirical improvement using a bounded Chebyshev-based alternative (ChebyPolyDec, 12/12 paired wins).",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=9.9)

    # --- SLIDE 4: POLYPHASE FOUNDATIONS ---
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, 4, "Signal Processing Foundations: Polyphase Sampling (Claims 1–3)", "Why Fixed-Grid Sampling Breaks Shift Equivariance & Conditions for Restoring It")
    add_card(s4, 0.45, 0.94, 5.45, 5.92, "Exact 3-Step Equivariance Recipe & Conditions (Gabot et al. Sec. 3.2)", [
        ("Stride-1 Circular Conv is Equivariant:", "A sliding kernel with circular padding commutes with any circular shift T_Δ."),
        ("Fixed-Grid Subsampling Breaks It:", "D2(z)[n] = z[2n] maps [A,B,C,D]→[A,C], but shifted [D,A,B,C]→[D,B] (different samples!)."),
        ("Step 1 — Polyphase Split:", "Split 2D features into 4 coarse grids: (0,0), (0,1), (1,0), (1,1). Circular shifts permute the 4 phases and circularly roll their coarse grids."),
        ("Step 2 — Shift-Invariant Scorer (Claim 2):", "Apply one shared stride-1 circular CNN + global mean pool to all 4 phases → shifting x permutes the 4 scores identically."),
        ("Step 3 — Matched Down & Up Sampling (Claims 1 & 3):", "Select winning parity k* during downsampling (PD) and reinsert at that exact parity k* during upsampling (IPoly_k*)."),
        ("Full Equivariance Conditions:", "Equal encoder/decoder stages alone are insufficient—matched selection, matched reinsertion, shift-equivariant intermediate layers, AND unique max scores (or equivariant tie-breaking) are all required."),
    ], font_size=9.9, title_size=11.5)
    add_fitted_image(s4, ASSET_DIR / "diag_polyphase_2d.png", 6.05, 0.94, 6.83, 4.92)
    add_banner(s4, 6.05, 5.96, 6.83, 0.90, "APS vs. LPS (Tie-Breaking Note):",
               "APS hardcodes k* = argmax ||Poly_k(x)||₂ (0 params), while LPS learns a complex CNN scorer via Gumbel-Softmax. Both APS and LPS can theoretically encounter score ties under deterministic argmax, though no tie failures were observed across our 42 evaluated LPS runs.",
               fc=WARM, ec=AMBER, lead_col=AMBER, font_size=9.5)

    # --- SLIDE 5: COMPLEX SIGNAL PROCESSING ---
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, 5, "Complex Signal Processing: Activations, Wirtinger Calculus & Projections", "Connecting AI31203 Complex Signal Processing Theory to Shift-Equivariant CVNN Design")
    add_card(s5, 0.45, 0.94, 6.05, 5.94, "1. Phase-Preserving Activation & Non-Holomorphic Backprop", None)
    add_fitted_image(s5, ASSET_DIR / "eq_modrelu.png", 0.54, 1.44, 5.86, 0.66)
    add_fitted_image(s5, ASSET_DIR / "eq_splitrelu.png", 0.54, 2.18, 5.86, 0.66)
    tb_l = s5.shapes.add_textbox(Inches(0.60), Inches(2.94), Inches(5.74), Inches(1.62))
    tf = tb_l.text_frame; tf.word_wrap = True
    for idx, (k, v) in enumerate([
        ("Phase Geometry: ", "modReLU (Type B) thresholds magnitude radially and preserves phase wherever its output is nonzero (phase is undefined at zero); Split-ReLU (Type A) clips Re/Im separately."),
        ("Wirtinger Calculus (AI31203 Syllabus): ", "A nonconstant real-valued loss cannot be holomorphic, as follows from the Cauchy–Riemann equations. Complex backprop therefore uses the conjugate Wirtinger derivative:"),
    ]):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph(); p.space_after = Pt(4)
        r1 = p.add_run(); r1.text = "• " + k; r1.font.name = "Calibri"; r1.font.size = Pt(10.0); r1.font.bold = True; r1.font.color.rgb = NAVY
        r2 = p.add_run(); r2.text = v; r2.font.name = "Calibri"; r2.font.size = Pt(10.0); r2.font.color.rgb = SLATE
    add_fitted_image(s5, ASSET_DIR / "eq_wirtinger.png", 0.56, 4.64, 5.82, 0.72)
    add_banner(s5, 0.60, 5.56, 5.74, 1.12, "Numerical Stability Fix:",
               "Smoothed magnitude r = √(a² + b² + 10⁻¹²) and init_bias = 0.0 eliminate NaN Wirtinger gradients at z = 0 and prevent dead neurons under LPF attenuation (verified by unit tests).",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=9.5)

    add_card(s5, 6.80, 0.94, 6.08, 5.94, "2. Complex-to-Real Projection Bottleneck (ℂ⁴ → ℝ⁴)", None)
    tb_r = s5.shapes.add_textbox(Inches(6.95), Inches(1.42), Inches(5.78), Inches(0.78))
    tf = tb_r.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "Because ℂ lacks a total order, Gumbel-Softmax and argmax require real scores. Sharing ONE scalar map g: ℂ → ℝ across all 4 phases preserves Claim 2 permutation equivariance:"
    r.font.name = "Calibri"; r.font.size = Pt(10.0); r.font.color.rgb = SLATE
    add_fitted_image(s5, ASSET_DIR / "eq_polydec.png", 6.88, 2.26, 5.92, 0.76)
    add_fitted_image(s5, ASSET_DIR / "eq_mlp.png", 6.88, 3.10, 5.92, 0.76)
    t5 = s5.shapes.add_table(3, 8, Inches(6.95), Inches(4.06), Inches(5.78), Inches(1.22))
    style_table(t5.table,
                ["Proj.", "Norm", "D1", "D2", "D3", "D4", "D6", "MLP"],
                [["1 Stage", "0", "3", "6", "10", "15", "28", "65"],
                 ["2 Stages", "0", "6", "12", "20", "30", "56", "130"]],
                [1.18, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.70], font_size=9.1, highlight_rows={1: MINT})
    add_banner(s5, 6.95, 5.56, 5.78, 1.12, "Why D1 Captures Phase & Cheby Matches Params:",
               "PolyDec D1 computes β + θ₁a + θ₂b = β + ‖θ‖·|z|·cos(arg(z) − φ₀) (+6 params). Our ChebyPolyDec uses the EXACT same parameter table (12, 20, 30, 56) with bounded tensor-product Chebyshev bases!",
               fc=WARM, ec=AMBER, lead_col=AMBER, font_size=9.4)

    # --- SLIDE 6: REAL DATASET ---
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, 6, "Real Benchmark Dataset: RADARSAT-2 San Francisco PolSAR (T3)", "Full-Polarimetric C-Band Coherency Matrix (2.48M Pixels) & Spatially Disjoint Macro-Tile Splits")
    add_fitted_image(s6, PLOT_DIR / "fig0_dataset_overview.png", 0.45, 0.90, 12.43, 4.30)
    add_card(s6, 0.45, 5.30, 6.22, 1.62, "Numerically Invertible, Phase-Preserving Log-Compression", None, title_size=11.0)
    add_fitted_image(s6, ASSET_DIR / "eq_compress.png", 0.54, 5.72, 6.04, 0.66)
    tb6 = s6.shapes.add_textbox(Inches(0.58), Inches(6.44), Inches(5.98), Inches(0.42))
    tf6 = tb6.text_frame; tf6.word_wrap = True
    p = tf6.paragraphs[0]
    r = p.add_run(); r.text = "Train-calibrated s & RMS tame 4,300× range; round-trip rel. err = 1.22×10⁻⁷, H–α OA = 100.00%."
    r.font.name = "Calibri"; r.font.size = Pt(8.9); r.font.bold = True; r.font.color.rgb = TEAL
    add_card(s6, 6.84, 5.30, 6.04, 1.62, "Macro-Tile Split Design & Polarimetric Metrics", [
        ("6-Ch Complex T3:", "[T11, T22, T33, T12, T13, T23] ∈ ℂ⁶×³²×³²; 100% valid PSD pixels."),
        ("Patches & Split Scope:", "1,568 train / 352 val / 320 test (32×32) from disjoint 128×128 tiles. Leak-free = no patch overlap or norm leakage (same scene, not geographically independent)."),
        ("Metrics:", "Complex MSE, Recon. SNR (dB), Off-Diag Phase MAE (°), Cloude-Pottier H–α OA/F1."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=8.9, title_size=11.0)

    # --- SLIDE 7: Q3 ARCHITECTURE & PROTOCOL ---
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, 7, "Controlled 2-Stage Architecture & Experimental Protocol", "Course Milestone Q3 — 17-Variant Benchmark Matrix, Matched Initialization & 107 Passing Tests")
    add_fitted_image(s7, ASSET_DIR / "diag_arch_2stage.png", 0.42, 0.88, 12.50, 3.58)
    add_card(s7, 0.45, 4.58, 6.05, 2.34, "Training & Selection Protocol (All 51 Runs on RTX 3050 GPU)", [
        ("Total Scope:", "17 controlled variants × 3 seeds (42, 43, 44) = 51 runs, 0 failures (~76 min total)."),
        ("Optimization:", "AdamW (lr = 2×10⁻³, weight decay 10⁻⁴), CosineAnnealingLR (eta_min = 2×10⁻⁵) for 60 epochs, batch 64, grad clip 5.0."),
        ("Gumbel & Model Selection:", "Exponential τ annealing 1.0 → 0.2 (our modified schedule); deterministic argmax in eval; best validation-MSE checkpoint selected per run for test evaluation."),
        ("Paired Fairness:", "Shared backbone/scorer initial weights copied from Norm per seed; Dual-RVNN matched at 50.1k vs. 47.6k params."),
    ], font_size=9.4, title_size=11.5)
    add_card(s7, 6.80, 4.58, 6.08, 2.34, "17-Variant Matrix & Automated Verification (107/107 Pytest)", [
        ("Baselines (4):", "CVNN Strided (fixed D2), CVNN LPF (Zhang 2019), Dual-RVNN (LPS), CVNN APS."),
        ("Gabot et al. Projections (7):", "LPS Norm (+0), Raw PolyDec D1/D2/D3/D4/D6 (+6..+56), LPS MLP (+130)."),
        ("Proposed Alternative (4) & SP Ablations (2):", "ChebyPolyDec D2/D3/D4/D6 (0 extra params vs. same-degree PolyDec), D2 Split-ReLU, D2 +Post-LPF."),
        ("107 Passing Pytest Tests:", "Verifies complex conv, modReLU grads, Cheby basis bounds [-1,1], H–α invariants, & numerical shift equivariance."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=9.4, title_size=11.5)

    # --- SLIDE 8: MAIN RESULTS TABLE (ALL 17 VARIANTS INCLUDING CHEBY D4 + PAIRED STATS!) ---
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, 8, "Main Results: Complete 17-Variant Benchmark (51 Runs) & Paired Deltas", "Measured on 320 Held-Out RADARSAT-2 San Francisco Test Patches (3-Seed Mean ± Std)")

    show_vs = ["strided", "lpf", "dual_rvnn", "aps", "norm", "d1", "d2", "d3", "d4", "d6", "mlp",
               "d2_splitrelu", "d2_postlpf", "cheby_d2", "cheby_d3", "cheby_d4", "cheby_d6"]
    t8 = s8.shapes.add_table(len(show_vs) + 1, 7, Inches(0.42), Inches(0.85), Inches(8.62), Inches(5.16))
    r8 = []
    for v in show_vs:
        m = summary[v]
        if v == "aps":
            crs = "0.01% / 4.25%*"
        elif m["shift_err_max_pct_mean"] < 0.01:
            crs = "0.00%†"
        else:
            crs = f"{m['shift_err_mean_pct_mean']:.1f}% / {m['shift_err_max_pct_mean']:.1f}%"
        r8.append([
            m["label"].replace("LPS PolyDec ", "PolyDec ").replace("ChebyPolyDec ", "Cheby "),
            f"{int(m['total_params']):,}",
            f"{m['test_mse_mean']:.4f}±{m['test_mse_std']:.4f}",
            f"{m['phase_mae_deg_mean']:.2f}°",
            f"{m['h_alpha_oa_mean']:.2f}%",
            f"{m['h_alpha_f1_mean']:.2f}%",
            crs,
        ])
    style_table(t8.table, ["Model Variant", "Params", "Test MSE (↓)", "Phase", "H–α OA", "H–α F1", "Cr. S. Mean/Max†"],
                r8, [1.74, 0.78, 1.66, 0.84, 0.92, 0.92, 1.76], font_size=7.8,
                highlight_rows={2: ROSE, 5: ICE, 13: MINT, 14: MINT, 15: MINT, 16: MINT},
                align_cols=["l", "c", "c", "c", "c", "c", "c"], row_height=0.285, pad_v=0.012)

    # Right: Paired Per-Seed Deltas Table (Exact 2-decimal precision, consistent -9.55%!)
    t8p = s8.shapes.add_table(9, 3, Inches(9.16), Inches(0.85), Inches(3.74), Inches(3.38))
    p_rows = []
    for lbl, va, vb in [
        ("Cheby D3 vs Raw D3", "cheby_d3", "d3"),
        ("Cheby D4 vs Raw D4", "cheby_d4", "d4"),
        ("Cheby D2 vs Raw D2", "cheby_d2", "d2"),
        ("Cheby D6 vs Raw D6", "cheby_d6", "d6"),
        ("Cheby D3 vs Norm", "cheby_d3", "norm"),
        ("PolyDec D1 vs Norm", "d1", "norm"),
        ("modReLU vs Split", "d2", "d2_splitrelu"),
        ("Cheby D3 vs RVNN", "cheby_d3", "dual_rvnn"),
    ]:
        pr = next(x for x in paired if x["variant_a"] == va and x["variant_b"] == vb)
        p_rows.append([lbl, f"{float(pr['rel_mse_pct']):+.2f}%", f"{pr['wins_of_3']}/3"])
    style_table(t8p.table, ["Paired Comparison", "Rel ΔMSE", "Wins"], p_rows, [1.92, 1.08, 0.74],
                font_size=8.1, highlight_rows={0: MINT, 6: WARM, 7: ROSE}, align_cols=["l", "c", "c"], row_height=0.34, pad_v=0.015)

    add_card(s8, 9.16, 4.34, 3.74, 2.60, "Key Notes & Metric Definitions", [
        ("Clean MSE Ordering:", "Strided has lowest overall clean MSE (0.0560) but breaks equivariance; APS (0.0567) edges Cheby D3 (0.05697); Cheby D3, D1 (0.05702) & MLP (0.05716) perform very closely."),
        ("Cr. S. Metric:", "Mean / mean of per-seed maxima. *APS worst individual error = 12.75% (s42); †0.00% is rounded (max observed LPS numerical error = 0.0046%, not literally zero)."),
        ("H–α Context:", "~71.4% reflects compact 48k model on speckled C-band RS2 (vs. 500k ALOS-2 in Gabot et al.)."),
    ], fc=ICE, ec=BORDER, font_size=8.1, title_size=10.2)

    add_banner(s8, 0.42, 6.18, 8.62, 0.76, "Best Among Learnable LPS Models:",
               "Cheby D3 attains the lowest learnable LPS MSE (0.05697, very close to D1 & MLP) and Cheby D2 attains the lowest Phase MAE (28.10°) & highest H–α F1 (53.63%)—all with numerically near-zero circular shift error (max observed ≤ 0.0046%).",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=8.9)

    # --- SLIDE 9: BENCHMARK & VISUAL VERIFICATION OF SHIFT EQUIVARIANCE ---
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, 9, "Benchmark Comparison & Visual Verification of Circular Shift Equivariance", "Distinguishing Theoretical Equivariance from Finite-Precision Numerical Verification Across 51 Runs")
    add_fitted_image(s9, PLOT_DIR / "fig1_benchmark_comparison.png", 0.45, 0.88, 12.43, 3.12)
    add_fitted_image(s9, PLOT_DIR / "fig6_shift_equivariance_visual.png", 0.45, 4.04, 12.43, 2.00)
    add_banner(s9, 0.45, 6.10, 12.43, 0.84, "Theoretical vs. Numerical Equivariance Findings:",
               "Non-equivariant CVNN Strided yields 11.63% mean / 23.61% mean-of-max shift error; LPF halves it (5.61% / 10.47%) at ~2× MSE cost. Handcrafted APS exhibited a worst individual error of 12.75% on one smooth ocean patch in seed 42 (mean-of-max 4.25%). Across all 42 evaluated learnable LPS runs (80,640 shift checks), no near-tie failures were observed, with maximum finite-precision numerical shift error of 0.0046%.",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=9.2)

    # --- SLIDE 10: QUALITATIVE POLSAR RECONSTRUCTION (NOW WITH RAW D3 vs CHEBY D3!) ---
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, 10, "Qualitative PolSAR Reconstruction: Pauli RGB, RMSE & Phase", "Illustrative Urban/Coastal Test Patch #221 — Including Proposed ChebyPolyDec D3 vs. Raw PolyDec D3")
    add_fitted_image(s10, PLOT_DIR / "fig5_qualitative_polsar_recon.png", 0.45, 0.88, 12.43, 4.94)
    add_banner(s10, 0.45, 5.94, 12.43, 0.96, "Single-Patch Visual Observation (Consistent With Aggregate Metrics):",
               "On this representative urban/coastal patch (#221), Dual-RVNN and CVNN LPF show noticeable Pauli blurring, stronger urban RMSE hotspots, and smeared cross-polar phase arg(T12); Split-ReLU blurs fine phase transitions. Compared with Raw PolyDec D3, modReLU-based ChebyPolyDec D3 (Ours) and LPS MLP preserve sharper double-bounce structures and coherent phase patterns. (Qualitative visual check complementing 320-patch aggregate metrics on Slide 8.)",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=9.7)

    # --- SLIDE 11: RAW POLYDEC DEGREE SWEEP & CONVERGENCE ---
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, 11, "Raw PolyDec Degree Sweep (D1–D6) & Training Stabilization", "Course Milestone Q4 (Analysis #1) — Non-Monotonic Degradation in Gabot et al.'s Unnormalized PolyDec")
    add_fitted_image(s11, PLOT_DIR / "fig2_polydec_degree_tradeoff.png", 0.45, 0.90, 6.55, 4.44)
    add_fitted_image(s11, PLOT_DIR / "fig3_convergence_curves.png", 7.10, 0.90, 5.78, 4.44)
    add_card(s11, 0.45, 5.44, 6.10, 1.48, "Non-Monotonic Degradation in Raw PolyDec", [
        ("D1 Beats Norm Consistently:", "Paired ΔMSE = −0.00140 ± 0.00027 (−2.40%, 3/3 paired wins) using +6 projection params, closely matching MLP (+130 params)."),
        ("Non-Monotonic Higher-Degree Drop:", "Raw D2 (+6.2%), D3 (+15.7%), D4 (+10.7%), and D6 (+4.4%) degrade non-monotonically vs. D1; measured epoch times vary non-monotonically with substantial GPU variance."),
    ], fc=WARM, ec=AMBER, title_color=AMBER, font_size=9.3, title_size=11.1)
    add_card(s11, 6.75, 5.44, 6.13, 1.48, "Training & Validation Curves Stabilize by Epoch 60", [
        ("Stabilized 60-Epoch Curves:", "AdamW + CosineAnnealingLR + Gumbel annealing (τ: 1.0→0.2) stabilizes validation loss by epoch 60 (does not prove convergence to a global optimum)."),
        ("Early vs. Final Behavior:", "LPF & +Post-LPF drop faster in epochs 1–10 before unblurred modReLU LPS models reach 0.057–0.066 test MSE vs. 0.091 (+Post-LPF) and 0.111 (LPF)."),
    ], fc=ICE, ec=BORDER, title_color=NAVY, font_size=9.3, title_size=11.1)

    # --- SLIDE 12: DIAGNOSIS — MONOMIAL GROWTH & ORDER MASKING ---
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, 12, "Diagnosis: Stage-2 Monomial Growth & Order Masking in Raw PolyDec", "Course Milestone Q4 (Analysis #2) — Empirical Evidence for a Plausible Mechanism Behind Higher-Degree Degradation")
    add_fitted_image(s12, PLOT_DIR / "fig8_order_importance.png", 0.45, 0.88, 12.43, 4.30)
    add_card(s12, 0.45, 5.30, 6.08, 1.62, "Plausible Mechanism Identified (Panel A — Log Scale)", [
        ("7-Order Stage-2 Growth:", "In Stage 2 of Raw PolyDec D6, mean phase-centered contributions grow from O1 = 0.089 → O2 = 1.86 → O3 = 32.0 → O4 = 8,001 → O5 = 2.74×10⁵ → O6 = 1.90×10⁶."),
        ("Optimization Hypothesis:", "When |z| > 1, unnormalized monomials a^i b^(m−i) grow rapidly—providing empirical evidence for a plausible mechanism contributing to degraded training (rather than a conclusively isolated cause)."),
    ], fc=ROSE, ec=CRIMSON, title_color=CRIMSON, font_size=9.3, title_size=11.0)
    add_card(s12, 6.75, 5.30, 6.13, 1.62, "Inference-Time Order Masking Nuance (Panel B)", [
        ("Observed in D1–D3:", "Removing the highest order yields the largest ΔMSE spike in D1 (+3.74×10⁻⁴), D2 (+1.76×10⁻⁴), and D3 (+3.72×10⁻⁴)."),
        ("Weak / Seed-Dependent in D4 & D6:", "In D4, the highest-order effect is small (~2.8×10⁻⁵); in D6 (+1.21×10⁻⁴), the mean is driven largely by one seed while the other two are near zero."),
    ], fc=ICE, ec=BLUE, title_color=NAVY, font_size=9.3, title_size=11.0)

    # --- SLIDE 13: PROPOSED IMPROVEMENT — BOUNDED CHEBYPOLYDEC ---
    s13 = prs.slides.add_slide(blank)
    add_header_footer(s13, 13, "Proposed Improvement: Bounded ChebyPolyDec (0 Extra Params vs. PolyDec)", "Course Milestone Q4 (Original Contribution) — Bounded Tensor-Product Chebyshev Basis on Radially Compressed Logits")
    add_card(s13, 0.45, 0.86, 12.43, 1.16, None, None, fc=MINT, ec=TEAL)
    add_fitted_image(s13, ASSET_DIR / "eq_cheby.png", 0.50, 0.89, 12.33, 0.72)
    tb13 = s13.shapes.add_textbox(Inches(0.55), Inches(1.62), Inches(12.23), Inches(0.36))
    tf13 = tb13.text_frame; tf13.word_wrap = True
    p = tf13.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "Basis features T_i(a_tilde)·T_j(b_tilde) ∈ [−1, 1] (orthogonal on [−1, 1]² under Chebyshev product weight)  •  Same params as raw PolyDec (not Norm)  •  Learned linear weights unconstrained"
    r.font.name = "Calibri"; r.font.size = Pt(9.1); r.font.bold = True; r.font.color.rgb = TEAL

    add_fitted_image(s13, PLOT_DIR / "fig9_cheby_vs_polydec.png", 0.42, 2.06, 12.50, 3.82)

    add_banner(s13, 0.45, 5.96, 12.43, 0.98, "Proposed Improvement Summary (12/12 Paired Wins, 0 Extra Params vs. Same-Degree PolyDec):",
               "ChebyPolyDec lowers Stage-2 D6 peak contribution from 1.90×10⁶ to 0.186 and beats raw PolyDec in all 12/12 paired runs (D2: −5.83%, D3: −13.67%, D4: −9.55%, D6: −4.23% MSE), achieving comparable reconstruction performance across degrees (~0.0570 MSE, close to D1 & MLP; best among learnable LPS models: Cheby D3 MSE 0.05697, Cheby D2 Phase MAE 28.10° & H–α F1 53.63%) with max observed shift error ≤ 0.0046%. (Because learned weights remain unconstrained, bounding basis features does not theoretically rule out every form of instability.)",
               fc=ICE, ec=NAVY, lead_col=NAVY, font_size=9.1)

    # --- SLIDE 14: MEASURED MULTI-SNR NOISE ROBUSTNESS (CORRECTED 0 dB & 10 dB!) ---
    s14 = prs.slides.add_slide(blank)
    add_header_footer(s14, 14, "Measured Multi-SNR Noise Robustness (Controlled Complex AWGN)", "Evaluated Across All 51 Trained Checkpoints Under Identical Seeded Synthetic Complex AWGN")
    add_fitted_image(s14, PLOT_DIR / "fig4_noise_robustness_real.png", 0.42, 0.88, 8.15, 4.60)
    t14 = s14.shapes.add_table(10, 4, Inches(8.68), Inches(0.90), Inches(4.20), Inches(4.52))
    n_rows = []
    for v in ["strided", "lpf", "dual_rvnn", "norm", "d1", "d3", "cheby_d3", "cheby_d6", "mlp"]:
        cm, co = noise[(v, "clean")]; m10, o10 = noise[(v, "10")]; m0, o0 = noise[(v, "0")]
        nm = summary[v]["label"].replace("LPS PolyDec ", "Raw ").replace("ChebyPolyDec ", "Cheby ")
        n_rows.append([nm, f"{cm:.3f} ({co:.1f}%)", f"{m10:.3f} ({o10:.1f}%)", f"{m0:.3f} ({o0:.1f}%)"])
    style_table(t14.table, ["Model", "Clean", "10 dB", "0 dB"], n_rows, [1.35, 0.95, 0.95, 0.95],
                font_size=8.1, highlight_rows={1: WARM, 2: ROSE, 6: MINT, 7: MINT}, align_cols=["l", "c", "c", "c"])
    add_banner(s14, 0.45, 5.62, 12.43, 1.30, "Metric-Specific Noise Findings (Controlled Synthetic AWGN ≠ Physical SAR Speckle):",
               "(1) Reconstruction MSE: Among evaluated learnable equivariant models, complex LPS (Cheby D3/D6, D1, MLP) achieves the lowest MSE from Clean to 10 dB (0.057→0.078 vs. LPF/RVNN 0.111→0.119; non-equivariant Strided attains lower absolute MSE: 0.056→0.077), but at severe 0 dB Dual-RVNN achieves the lowest MSE (0.170), followed by CVNN LPF (0.186), vs. Cheby D3 (0.263).  "
               "(2) Polarimetric H–α OA: Among learnable equivariant models, complex LPS leads at Clean–20 dB, whereas CVNN LPF edges Cheby D3 at 10 dB (68.6% vs. 67.9%) and achieves the highest H–α OA at 0 dB (60.2% vs. Dual-RVNN 56.2% and Cheby D3 51.9%).  "
               "(3) Projection degree had limited influence on AWGN robustness in our experiments; severe-noise behavior is governed more by spatial smoothing/regularization.",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=9.1)

    # --- SLIDE 15: SIGNAL PROCESSING DEEP DIVE (ALIASING vs SPECTRAL IMAGING!) ---
    s15 = prs.slides.add_slide(blank)
    add_header_footer(s15, 15, "Signal Processing Deep Dive: Phase Activations & 2D-FFT Analysis", "Course Milestone Q4 (Analysis #3) — Direct Bridge to AI31203 Complex Signals, Fourier & Multirate Theory")
    add_fitted_image(s15, PLOT_DIR / "fig7_signal_processing_ablations.png", 0.42, 0.88, 12.50, 4.24)
    add_card(s15, 0.45, 5.24, 6.08, 1.68, "Phase Preservation Confirmed: modReLU vs. Split-ReLU", [
        ("−37.87% Complex MSE (3/3 Paired Wins):", "D2 (modReLU) reaches 0.0606 vs. 0.0975 for D2 (Split-ReLU); modReLU preserves phase for all nonzero outputs (phase undefined at zero)."),
        ("−13.59° Phase MAE & +4.46 pp H–α F1:", "Off-diagonal phase error drops from 42.84° to 29.25° and H–α Macro F1 increases from 48.35% to 52.81%."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=9.4, title_size=11.1)
    add_card(s15, 6.75, 5.24, 6.13, 1.68, "2D-FFT Empirical Evidence on Post-LPF (Gabot et al. Sec. 4.4)", [
        ("Aliasing vs. Spectral Imaging:", "Downsampling causes spectral aliasing, while zero-insertion upsampling (IPoly) creates spectral imaging replicas; fixed post-LPF suppresses replicas but strongly attenuates true HF SAR energy."),
        ("Empirical High-Frequency Attenuation:", "Above ω = π/2, GT log-power is 2.02; D1 retains 1.33 and D2 retains 1.25, whereas D2 +Post-LPF drops to 0.47 (L1 err 0.85) and BlurPool LPF to 0.18 (err 1.12)—consistent with Gabot et al. Sec. 4.4."),
    ], fc=WARM, ec=AMBER, title_color=AMBER, font_size=9.2, title_size=11.1)

    # --- SLIDE 16: CONCLUSIONS, LIMITATIONS & FUTURE WORK ---
    s16 = prs.slides.add_slide(blank)
    add_header_footer(s16, 16, "Conclusions, Limitations & Signal-Processing Future Directions", "Disciplined Synthesis of All 4 Research Questions Across 51 Verified GPU Runs")
    t16 = s16.shapes.add_table(5, 2, Inches(0.45), Inches(0.90), Inches(12.43), Inches(3.16))
    style_table(t16.table,
                ["Research Question", "Verified Empirical Conclusion (320 Real San Francisco PolSAR Test Patches, 3 Matched Seeds)"],
                [
                    ["RQ1: Complex & Equivariant Priors", "Cheby D3 cuts MSE by 49.41%, Phase MAE by 21.33°, and raises H–α F1 by +8.31 pp vs. Dual-RVNN (fewer params). LPS achieves numerically near-zero shift error (max 0.0046%) vs. Strided (23.6% mean-of-max) & LPF (10.5% mean-of-max), with no tie failures observed."],
                    ["RQ2: PolyDec Growth & ChebyPolyDec", "Raw PolyDec D2–D6 degrades non-monotonically alongside 7-order Stage-2 growth. Bounded ChebyPolyDec (0 extra params vs. raw PolyDec) wins 12/12 paired runs (up to −13.67% MSE), beats Norm by 2.49% (3/3), and matches D1 & MLP closely (−0.34% vs. MLP, 2/3, not statistically significant)."],
                    ["RQ3: Controlled AWGN Robustness", "Among evaluated learnable equivariant models, complex LPS performs best at Clean–20 dB (Strided attains lower absolute MSE); at 10 dB LPF edges OA (68.6% vs. 67.9%); at 0 dB Dual-RVNN gets lowest MSE (0.170) & LPF gets best OA (60.2%). Projection degree had limited impact on AWGN robustness."],
                    ["RQ4: AI31203 SP Ablations", "modReLU cuts MSE by 37.87% & Phase MAE by 13.59° vs. Split-ReLU. 2D-FFT analysis provides empirical evidence that fixed post-LPF strongly attenuates high-frequency SAR scatterers (D2 → D2 +Post-LPF HF log-power: 1.25 → 0.47; GT: 2.02), supporting Gabot et al. Sec. 4.4."],
                ], [2.95, 9.48], font_size=8.9, highlight_rows={1: MINT}, align_cols=["l", "l"])
    add_card(s16, 0.45, 4.18, 6.22, 2.74, "Honest Limitations", [
        ("Coupled Changes in ChebyPolyDec:", "Simultaneously introduces radial tanh compression and a Chebyshev polynomial basis. Without a normalized-monomial control experiment, the individual contributions of these two changes cannot be isolated."),
        ("Seeds, Scale & Geography:", "3 random seeds, ~48k params, and one geographical SAR scene (RADARSAT-2 San Francisco) limit statistical and geographical generalization."),
        ("Symmetry, Ties & Noise Scope:", "Theoretical equivariance applies only to circular shifts under unique max scores (LPS can still encounter ties in theory); complex AWGN is synthetic, not full SAR speckle."),
    ], fc=ROSE, ec=CRIMSON, title_color=CRIMSON, font_size=9.1, title_size=11.3)
    add_card(s16, 6.85, 4.18, 6.03, 2.74, "Signal-Processing Future Directions", [
        ("Normalized-Monomial Control Study:", "Disentangle radial tanh compression from the tensor-product Chebyshev basis by testing radial-tanh + raw monomials directly."),
        ("Broader Tasks & Sensors:", "Test ChebyPolyDec on classification (ResNet, S1SLC_CVDL) & segmentation (UNet, PolSF) across L-band ALOS-2 & Sentinel-1 scenes with more seeds."),
        ("Physics-Aware Losses & Adaptive Filters:", "Combine Complex MSE with differentiable phase/eigenvalue penalties and SNR-adaptive learnable spectral upsampling filters."),
    ], fc=ICE, ec=BLUE, title_color=NAVY, font_size=9.1, title_size=11.3)

    # --- SLIDE 17: SUMMARY OF REVISIONS & CODE REPOSITORY ---
    s17 = prs.slides.add_slide(blank)
    add_header_footer(s17, 17, "Summary of Revisions Based on Feedback & Code Repository", "Concrete Technical Upgrades Implemented Since Initial Presentation & Full Reproducibility Links")
    t17 = s17.shapes.add_table(7, 3, Inches(0.45), Inches(0.88), Inches(12.43), Inches(4.56))
    style_table(t17.table,
                ["Revision Area & Feedback Addressed", "Key Technical Upgrade Implemented", "Verified Evidence in Slides & Repo"],
                [
                    ["Measured Noise Robustness Plots (Direct response to Slide 13 feedback)", "Replaced preliminary analytical/estimated noise plot with measured 240-DPI matplotlib curves from 51 trained checkpoints under identical seeded 30/20/10/0 dB complex AWGN.", "Slide 14 (fig4_noise_robustness_real.png) + noise_summary.csv"],
                    ["Full-Scale PolSAR Benchmark & Polarimetric Physics Metrics", "Evaluated on 1800×1380 RADARSAT-2 San Francisco C-band T3 (2,240 patches from disjoint 128×128 tiles, numerically invertible log compression) with Pauli RGB, Phase MAE & H–α OA/F1.", "Slides 6, 8, 10 + src/polsar_data.py (100% H–α round-trip)"],
                    ["Complete 17-Variant Baseline Matrix & Paired Statistics", "Scaled from 1-stage (~2k params) to 2-stage symmetric AE (~48k params, AdamW + Cosine LR, Gumbel annealing, best-val selection) across 17 variants × 3 seeds = 51 runs.", "Slides 7–11 + summary.csv & paired_deltas.csv (LPS max Cr. S. 0.0046%)"],
                    ["Original Q4 Proposal: Bounded ChebyPolyDec", "Diagnosed 7-order Stage-2 growth in raw PolyDec; implemented bounded tensor-product ChebyPolyDec (0 extra params vs. same-degree PolyDec, 12/12 paired wins, D4 −9.55%, D3 −13.67%).", "Slides 12–13 (fig8, fig9) + src/projection.py (10⁷× scale drop)"],
                    ["Deep AI31203 Signal-Processing Analysis", "Added controlled modReLU vs. Split-ReLU ablation (−37.87% MSE, −13.59° Phase MAE), Cauchy–Riemann / Wirtinger theory, & 2D-FFT empirical spectral attenuation analysis.", "Slides 5, 15 (fig7) + spectral_aliasing.csv"],
                    ["Scientific Rigor, LaTeX Equations & Test Coverage", "Added Q2 Literature Review, 300-DPI LaTeX equations matching exact code, auto-populated CSV tables, explicit limitations, pinned requirements.txt, MIT license & 107/107 pytest.", "All slides + presentation/build_revised_deck.py + 107/107 pytest"],
                ], [3.35, 5.58, 3.50], font_size=8.4, highlight_rows={0: WARM, 3: MINT}, align_cols=["l", "l", "l"])

    repo_box = s17.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(5.58), Inches(12.43), Inches(1.32))
    repo_box.adjustments[0] = 0.08
    repo_box.fill.solid(); repo_box.fill.fore_color.rgb = MINT
    repo_box.line.color.rgb = TEAL; repo_box.line.width = Pt(2.0)
    rtf = repo_box.text_frame; rtf.word_wrap = True
    rtf.vertical_anchor = MSO_ANCHOR.MIDDLE
    rtf.margin_left = Inches(0.22); rtf.margin_top = Inches(0.08)
    p1 = rtf.paragraphs[0]
    r1 = p1.add_run(); r1.text = "CODE REPOSITORY (51-RUN CSVs, 10 REAL PLOTS, CHEBYPOLYDEC & 107 PASSING TESTS):  "
    r1.font.name = "Calibri"; r1.font.size = Pt(10.4); r1.font.bold = True; r1.font.color.rgb = NAVY
    r2 = p1.add_run(); r2.text = "https://github.com/ruthvik3105-netizen/PolyDec-Ablation-CVNN"
    r2.font.name = "Calibri"; r2.font.size = Pt(11.6); r2.font.bold = True; r2.font.color.rgb = BLUE
    r2.hyperlink.address = "https://github.com/ruthvik3105-netizen/PolyDec-Ablation-CVNN"
    p1.space_after = Pt(6)
    p2 = rtf.add_paragraph()
    r3 = p2.add_run(); r3.text = "Reproduce:  python -m pytest -q  |  python run_polsar_experiments.py --epochs 60 --seeds 42 43 44  |  python evaluate_polsar.py && python evaluate_cheby_addon.py"
    r3.font.name = "Consolas"; r3.font.size = Pt(9.1); r3.font.color.rgb = SLATE

    # --- SLIDE 18: REFERENCES (INCLUDES CHEBYSHEV REFERENCE!) ---
    s18 = prs.slides.add_slide(blank)
    add_header_footer(s18, 18, "References & Open-Source Attribution", "Primary Research Papers, Chebyshev Theory, Real PolSAR Dataset & Code Credits")
    add_card(s18, 0.45, 0.94, 6.05, 5.92, "Core Deep Learning & Signal Processing Papers", [
        ("[1] Gabot et al. (WACV 2026):", "Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, and J.-P. Ovarlez, Shift-Equivariant Complex-Valued Convolutional Neural Networks. IEEE/CVF WACV 2026, pp. 2575–2584 (arXiv:2511.21250)."),
        ("[2] Rojas-Gomez et al. (NeurIPS 2022):", "R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, and R. Yeh, Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 35, pp. 35755–35768."),
        ("[3] Chaman & Dokmanić (CVPR 2021):", "A. Chaman and I. Dokmanić, Truly Shift-Invariant Convolutional Neural Networks. IEEE/CVF CVPR 2021, pp. 3773–3783."),
        ("[4] Zhang (ICML 2019):", "R. Zhang, Making Convolutional Networks Shift-Invariant Again. ICML 2019, PMLR 97, pp. 7324–7334."),
        ("[5] Trabelsi et al. (ICLR 2018):", "C. Trabelsi et al., Deep Complex Networks. ICLR 2018 (arXiv:1705.09792)."),
        ("[6] Arjovsky, Shah & Bengio (ICML 2016):", "Unitary Evolution Recurrent Neural Networks (introduces modReLU). ICML 2016, PMLR 48, pp. 1120–1128."),
    ], font_size=9.5, title_size=11.8)
    add_card(s18, 6.80, 0.94, 6.08, 5.92, "PolSAR Physics, Chebyshev Polynomials & Dataset", [
        ("[7] Cloude & Pottier (IEEE TGRS 1997 / 2002):", "S. R. Cloude and E. Pottier, An Entropy Based Classification Scheme for Land Applications of Polarimetric SAR. IEEE Trans. Geosci. Remote Sens., 35(1):68–78."),
        ("[8] Liu et al. (ICIS 2022):", "X. Liu, L. Jiao, F. Liu, D. Zhang, and X. Tang, PolSF: PolSAR Image Datasets on San Francisco. ICIS 2022, Springer, pp. 214–219."),
        ("[9] Mason & Handscomb (2002):", "J. C. Mason and D. C. Handscomb, Chebyshev Polynomials. Chapman & Hall/CRC, Boca Raton, FL (tensor-product Chebyshev orthogonality on [−1, 1]²)."),
        ("[10] Oppenheim & Willsky (2nd Ed.):", "A. V. Oppenheim and A. S. Willsky, Signals and Systems, Prentice Hall (AI31203 reference: 2D-FFT, sampling, multirate systems & orthogonal bases)."),
        ("Dataset & Code Attribution:", "RADARSAT-2 San Francisco T3 (1800×1380) via https://github.com/Bigice-Zhang/PolSAR-Datasets; reference PolyDec/LPS paper repo: https://github.com/QuentinGABOT/Equivariant_CVNN."),
    ], font_size=9.5, title_size=11.8)

    prs.save(str(OUT_PPTX))
    print(f"Saved final precision-audited 18-slide deck -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_deck()
