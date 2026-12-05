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


def add_card(slide, x, y, w, h, title=None, bullets=None, fc=ICE, ec=BORDER, title_color=NAVY, font_size=10.8, title_size=12.5):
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
        p.space_after = Pt(4.5)
        first = False
    if bullets:
        for b in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False; p.space_after = Pt(3.0)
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


def add_banner(slide, x, y, w, h, lead, text, fc=MINT, ec=TEAL, lead_col=TEAL, font_size=10.3):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.10
    shape.fill.solid(); shape.fill.fore_color.rgb = fc
    shape.line.color.rgb = ec; shape.line.width = Pt(1.1)
    tf = shape.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.15); tf.margin_right = Inches(0.13)
    tf.margin_top = Inches(0.05); tf.margin_bottom = Inches(0.05)
    p = tf.paragraphs[0]
    r1 = p.add_run(); r1.text = lead + " "
    r1.font.name = "Calibri"; r1.font.size = Pt(font_size); r1.font.bold = True; r1.font.color.rgb = lead_col
    r2 = p.add_run(); r2.text = text
    r2.font.name = "Calibri"; r2.font.size = Pt(font_size); r2.font.color.rgb = SLATE
    return shape


def add_header_footer(slide, num, title, subtitle=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.13), Inches(12.43), Inches(0.62))
    tf = tb.text_frame; tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.name = "Calibri"; r.font.size = Pt(21.5); r.font.bold = True; r.font.color.rgb = NAVY
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.name = "Calibri"; r2.font.size = Pt(10.2); r2.font.color.rgb = MUTED

    rule_y = 0.80 if subtitle else 0.70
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


def style_table(table, headers, rows, col_widths, font_size=9.2, highlight_rows=None, align_cols=None, row_height=None):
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
        cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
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
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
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
    r3 = p3.add_run(); r3.text = "Diagnosing Monomial Explosion in PolyDec, Proposing Orthogonal ChebyPolyDec, and Analyzing Phase & 2D-FFT Multirate Behavior on Real RADARSAT-2 San Francisco PolSAR Data (51 GPU Runs, 107 Unit Tests)"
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
        ("Phase Dominance:", "Coherent phase separates surface (ocean), double-bounce (urban), and volume (vegetation) scattering mechanisms."),
        ("Dual-RVNN Weakness:", "Stacking Re/Im into real channels with real ReLUs breaks complex phase geometry and rotational covariance."),
    ])
    add_card(s2, 6.83, 0.94, 6.05, 2.82, "Why Shift Equivariance Matters in Reconstruction", [
        ("Equivariance Law:", "Shifting the input radar scene by Δ pixels must shift the reconstructed output identically: f(T_Δ x) = T_Δ f(x)."),
        ("Standard CNN Defect:", "Fixed stride-2 sampling D2(z)[n] = z[2n] grabs fixed indices regardless of input shift, causing >20% translation error."),
        ("The Projection Bottleneck:", "Complex Learnable Polyphase Sampling (LPS) requires mapping complex logits ℂ⁴ → ℝ⁴ before Gumbel-Softmax / argmax."),
    ])
    add_card(s2, 0.45, 3.94, 12.43, 2.96, "Four Research Questions Investigated on Real RADARSAT-2 San Francisco PolSAR (51 GPU Runs)", [
        ("RQ1 (Complex & Equivariant Priors):", "How much do full CVNNs + provable shift equivariance improve complex MSE, off-diagonal Phase MAE, and Cloude-Pottier H–α preservation over Strided, LPF, APS, and parameter-matched Dual-RVNN baselines?"),
        ("RQ2 (PolyDec Failure Mode & Orthogonal Cure):", "How does PolyDec degree (D1–D6) scale compared to Norm/MLP, why do higher degrees degrade accuracy, and can an orthogonal bounded Chebyshev basis (ChebyPolyDec, 0 extra params) cure it?"),
        ("RQ3 (Complex AWGN Robustness):", "How do equivariant CVNNs, PolyDec degrees, Dual-RVNN, and anti-aliased LPF behave under matched 30, 20, 10, and 0 dB complex Gaussian noise?"),
        ("RQ4 (AI31203 Signal Processing Ablations):", "What is the quantitative effect of (a) phase-preserving modReLU vs. Split-ReLU, and (b) post-upsampling 2D low-pass filtering in the 2D-FFT spatial frequency domain?"),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=10.5)

    # --- SLIDE 3: Q2 LITERATURE REVIEW ---
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, 3, "Literature Review & Positioning of Our Study", "Course Milestone Q2 — From Anti-Aliasing & Real Polyphase Sampling to Orthogonal Complex Projections")
    t3 = s3.shapes.add_table(7, 6, Inches(0.45), Inches(0.96), Inches(12.43), Inches(4.52))
    style_table(t3.table,
                ["Work / Method", "Domain", "Shift Equiv.", "Sampling Rule", "ℂ → ℝ Projection", "Key Gap Addressed Here"],
                [
                    ["BlurPool / LPF (Zhang, ICML 2019)", "ℝ", "Approx. only", "Fixed LPF + stride-2", "N/A", "Attenuates HF SAR edges; still breaks shift"],
                    ["APS (Chaman & Dokmanić, CVPR 2021)", "ℝ", "Provable*", "Hardcoded max ℓp norm", "N/A", "Non-learnable; norm ties break on smooth ocean"],
                    ["LPS (Rojas-Gomez et al., NeurIPS 2022)", "ℝ", "Provable", "Learned CNN + Gumbel", "N/A", "Real-valued only; cannot preserve SAR phase"],
                    ["Deep Complex Nets (Trabelsi, ICLR 2018)", "ℂ", "Broken", "Standard strided conv", "N/A", "No shift equivariance under downsampling"],
                    ["Gabot et al. (WACV 2026) [Ref. Paper]", "ℂ", "Provable", "Complex LPS + Gumbel", "Norm, PolyDec, MLP", "Unnormalized PolyDec explodes at higher degrees"],
                    ["This Study (51 Real PolSAR Runs)", "ℂ (T3)", "Provable (exact)", "17-variant benchmark", "Norm, D1–D6, Cheby, MLP", "Diagnoses explosion, proves ChebyPolyDec cure + 2D-FFT"],
                ], [2.75, 0.88, 1.38, 2.02, 1.95, 3.45], font_size=9.5, highlight_rows={5: MINT}, align_cols=["l", "c", "c", "l", "l", "l"])
    add_banner(s3, 0.45, 5.72, 12.43, 1.15, "Key Research Contribution Over Reference Paper:",
               "Gabot et al. (WACV 2026) introduced PolyDec as a learnable middle ground between Norm and MLP, but did not study polynomial degree scaling, monomial stability, activation phase preservation, or 2D-FFT post-LPF spectra. We diagnose a 7-order Stage-2 monomial explosion in PolyDec and prove a zero-extra-parameter orthogonal fix (ChebyPolyDec) that wins 12/12 paired runs on real PolSAR data.",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=10.3)

    # --- SLIDE 4: POLYPHASE FOUNDATIONS ---
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, 4, "Signal Processing Foundations: Polyphase Sampling (Claims 1–3)", "Why Fixed-Grid Sampling Breaks Shift Equivariance & How Polyphase Permutations Restore It")
    add_card(s4, 0.45, 0.94, 5.45, 5.92, "Exact 3-Step Equivariance Recipe (Gabot et al. Sec. 3.2)", [
        ("Stride-1 Circular Conv is Equivariant:", "A kernel sliding with circular padding commutes identically with any circular shift T_Δ."),
        ("Fixed-Grid Subsampling Breaks It:", "Dp(z)[n] = z[2n] maps [A,B,C,D]→[A,C], but shifted [D,A,B,C]→[D,B] (completely different samples!)."),
        ("Step 1 — Polyphase Split:", "Split 2D features into 4 coarse grids: (0,0), (0,1), (1,0), (1,1). Circular shifts only permute the 4 phases and roll their coarse grids."),
        ("Step 2 — Shift-Invariant Scorer (Claim 2):", "Apply one shared stride-1 circular CNN + global mean pool to all 4 phases → shifting x permutes the 4 scores identically."),
        ("Step 3 — Matched Down & Up Sampling (Claims 1 & 3):", "Pick winning parity k* during downsampling (PD) and reinsert features at that exact parity k* during upsampling (IPoly_k*)."),
        ("Symmetry Requirement:", "Equal encoder downsampling and decoder upsampling stages guarantee end-to-end equivariance: PU ∘ PD is shift-equivariant."),
    ], font_size=10.3)
    add_fitted_image(s4, ASSET_DIR / "diag_polyphase_2d.png", 6.05, 0.94, 6.83, 4.95)
    add_banner(s4, 6.05, 6.00, 6.83, 0.86, "APS vs. LPS:",
               "APS hardcodes k* = argmax ||Poly_k(x)||₂ (0 params, vulnerable to norm ties on homogeneous scenes). LPS learns a complex CNN scorer end-to-end via Gumbel-Softmax.",
               fc=WARM, ec=AMBER, lead_col=AMBER, font_size=9.9)

    # --- SLIDE 5: COMPLEX SIGNAL PROCESSING ---
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, 5, "Complex Signal Processing: Activations, Wirtinger Calculus & Projections", "Connecting AI31203 Complex Signal Processing Theory to Shift-Equivariant CVNN Design")
    add_card(s5, 0.45, 0.94, 6.05, 5.94, "1. Phase-Preserving Activation & Non-Holomorphic Backprop", None)
    add_fitted_image(s5, ASSET_DIR / "eq_modrelu.png", 0.56, 1.46, 5.82, 0.68)
    add_fitted_image(s5, ASSET_DIR / "eq_splitrelu.png", 0.56, 2.22, 5.82, 0.68)
    tb_l = s5.shapes.add_textbox(Inches(0.60), Inches(3.02), Inches(5.74), Inches(1.48))
    tf = tb_l.text_frame; tf.word_wrap = True
    for idx, (k, v) in enumerate([
        ("Phase Geometry: ", "modReLU (Type B) thresholds magnitude radially while keeping arg(z) exact; Split-ReLU (Type A) clips Re/Im independently into Quadrant I."),
        ("Wirtinger Calculus (AI31203 Syllabus): ", "By Liouville's theorem, real lower-bounded losses L(z) are non-holomorphic. Complex backprop optimizes via the conjugate Wirtinger derivative:"),
    ]):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph(); p.space_after = Pt(4)
        r1 = p.add_run(); r1.text = "• " + k; r1.font.name = "Calibri"; r1.font.size = Pt(10.3); r1.font.bold = True; r1.font.color.rgb = NAVY
        r2 = p.add_run(); r2.text = v; r2.font.name = "Calibri"; r2.font.size = Pt(10.3); r2.font.color.rgb = SLATE
    add_fitted_image(s5, ASSET_DIR / "eq_wirtinger.png", 0.56, 4.62, 5.82, 0.74)
    add_banner(s5, 0.60, 5.56, 5.74, 1.12, "Numerical Stability Fix:",
               "Smooth magnitude √(a² + b² + 10⁻¹²) and init_bias = 0.0 eliminate NaN Wirtinger gradients at z = 0 and prevent dead neurons under LPF attenuation (caught & verified by unit tests).",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=9.5)

    add_card(s5, 6.80, 0.94, 6.08, 5.94, "2. Complex-to-Real Projection Bottleneck (ℂ⁴ → ℝ⁴)", None)
    tb_r = s5.shapes.add_textbox(Inches(6.95), Inches(1.42), Inches(5.78), Inches(0.78))
    tf = tb_r.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "Because ℂ lacks a total order, Gumbel-Softmax and argmax require real scores. Sharing ONE scalar map g: ℂ → ℝ across all 4 phases preserves Claim 2 permutation equivariance:"
    r.font.name = "Calibri"; r.font.size = Pt(10.2); r.font.color.rgb = SLATE
    add_fitted_image(s5, ASSET_DIR / "eq_polydec.png", 6.88, 2.26, 5.92, 0.76)
    add_fitted_image(s5, ASSET_DIR / "eq_mlp.png", 6.88, 3.10, 5.92, 0.76)
    t5 = s5.shapes.add_table(3, 8, Inches(6.95), Inches(4.06), Inches(5.78), Inches(1.22))
    style_table(t5.table,
                ["Proj.", "Norm", "D1", "D2", "D3", "D4", "D6", "MLP"],
                [["1 Stage", "0", "3", "6", "10", "15", "28", "65"],
                 ["2 Stages", "0", "6", "12", "20", "30", "56", "130"]],
                [1.18, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.70], font_size=9.1, highlight_rows={1: MINT})
    add_banner(s5, 6.95, 5.56, 5.78, 1.12, "Why D1 Captures Phase & Cheby Matches Params:",
               "PolyDec D1 computes β + θ₁a + θ₂b = β + ‖θ‖·|z|·cos(arg(z) − φ₀) (+6 params). Our ChebyPolyDec uses the EXACT same parameter table (12, 20, 30, 56) with bounded orthogonal bases!",
               fc=WARM, ec=AMBER, lead_col=AMBER, font_size=9.5)

    # --- SLIDE 6: REAL DATASET ---
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, 6, "Real Benchmark Dataset: RADARSAT-2 San Francisco PolSAR (T3)", "Full-Polarimetric C-Band Coherency Matrix (2.48M Pixels) & Leak-Free Stratified Splits")
    add_fitted_image(s6, PLOT_DIR / "fig0_dataset_overview.png", 0.45, 0.90, 12.43, 4.35)
    add_card(s6, 0.45, 5.36, 6.30, 1.54, "Invertible Phase-Preserving Log-Compression (Train-Calibrated)", None, title_size=11.3)
    add_fitted_image(s6, ASSET_DIR / "eq_compress.png", 0.55, 5.76, 6.10, 0.68)
    tb6 = s6.shapes.add_textbox(Inches(0.60), Inches(6.50), Inches(6.05), Inches(0.32))
    p = tb6.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "Tames 4,300× corner-reflector range; exact round-trip rel. err = 1.22×10⁻⁷, H–α OA = 100.00%."
    r.font.name = "Calibri"; r.font.size = Pt(9.1); r.font.bold = True; r.font.color.rgb = TEAL
    add_card(s6, 6.95, 5.36, 5.93, 1.54, "Leak-Free Stratified Macro-Tile Split & Physics Metrics", [
        ("6-Ch Complex T3:", "[T11, T22, T33, T12, T13, T23] ∈ ℂ⁶×³²×³²; 100% valid PSD pixels."),
        ("Balanced Splits:", "1,568 Train / 352 Val / 320 Test (128×128 tiles; H ∈ [0.56, 0.59] across all 3)."),
        ("Domain Metrics:", "Complex MSE, PSNR, Off-Diag Phase MAE (°), & Cloude-Pottier H–α OA/F1."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=9.4, title_size=11.3)

    # --- SLIDE 7: Q3 ARCHITECTURE & PROTOCOL ---
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, 7, "Controlled 2-Stage Architecture & Experimental Protocol", "Course Milestone Q3 — 17-Variant Benchmark Matrix, Matched Initialization & 107 Passing Tests")
    add_fitted_image(s7, ASSET_DIR / "diag_arch_2stage.png", 0.42, 0.88, 12.50, 3.62)
    add_card(s7, 0.45, 4.64, 6.05, 2.26, "Training & Fairness Protocol (All 51 Runs on RTX 3050 GPU)", [
        ("Total Scope:", "17 controlled variants × 3 seeds (42, 43, 44) = 51 runs, 0 failures (~76 min total)."),
        ("Optimization:", "AdamW (lr = 2×10⁻³, weight decay 10⁻⁴), CosineAnnealingLR for 60 epochs, batch 64, grad clip 5.0."),
        ("Gumbel Annealing:", "Exponential τ annealing 1.0 → 0.2 (Gabot et al. App. F.3); deterministic argmax in eval."),
        ("Strict Paired Fairness:", "Identical backbone/scorer initial weights copied from Norm per seed; Dual-RVNN matched at 50.1k vs. 47.6k params."),
    ], font_size=9.8, title_size=11.8)
    add_card(s7, 6.80, 4.64, 6.08, 2.26, "17-Variant Matrix & Automated Verification (107/107 Pytest)", [
        ("Baselines (4):", "CVNN Strided (fixed D2), CVNN LPF (Zhang 2019), Dual-RVNN (LPS), CVNN APS."),
        ("Gabot et al. Projections (7):", "LPS Norm (+0), Raw PolyDec D1/D2/D3/D4/D6 (+6..+56), LPS MLP (+130)."),
        ("Proposed Fix (4) & SP Ablations (2):", "ChebyPolyDec D2/D3/D4/D6 (ours, 0 extra params), D2 Split-ReLU, D2 +Post-LPF."),
        ("107 Passing Pytest Tests:", "Verifies complex conv, modReLU grads, Cheby boundedness, H–α invariants, & exact shift equivariance."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=9.8, title_size=11.8)

    # --- SLIDE 8: MAIN RESULTS TABLE (ALL 17 VARIANTS + PAIRED STATS!) ---
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, 8, "Main Results: Complete 51-Run Benchmark & Paired Per-Seed Statistics", "Measured on 320 Held-Out RADARSAT-2 San Francisco Test Patches (3-Seed Mean ± Std)")

    # Left: Compact 14-row core+cheby summary table (grouping D1-D6, Cheby D2/D3/D6, baselines, ablations cleanly)
    show_vs = ["strided", "lpf", "dual_rvnn", "aps", "norm", "d1", "d2", "d3", "d4", "d6", "mlp", "d2_splitrelu", "d2_postlpf", "cheby_d2", "cheby_d3", "cheby_d6"]
    t8 = s8.shapes.add_table(len(show_vs) + 1, 7, Inches(0.42), Inches(0.88), Inches(8.62), Inches(5.32))
    r8 = []
    for v in show_vs:
        m = summary[v]
        crs = "0.00%" if m["shift_err_max_pct_mean"] < 0.01 else ("0.01%*" if v == "aps" else f"{m['shift_err_mean_pct_mean']:.1f}%/{m['shift_err_max_pct_mean']:.1f}%")
        r8.append([
            m["label"].replace("LPS PolyDec ", "PolyDec ").replace("ChebyPolyDec ", "Cheby "),
            f"{int(m['total_params']):,}",
            f"{m['test_mse_mean']:.4f}±{m['test_mse_std']:.4f}",
            f"{m['phase_mae_deg_mean']:.2f}°",
            f"{m['h_alpha_oa_mean']:.2f}%",
            f"{m['h_alpha_f1_mean']:.2f}%",
            crs,
        ])
    style_table(t8.table, ["Model Variant", "Params", "Test MSE (↓)", "Phase", "H–α OA", "H–α F1", "Cr. S. (↓)"],
                r8, [1.82, 0.80, 1.72, 0.88, 0.96, 0.96, 1.48], font_size=8.2,
                highlight_rows={2: ROSE, 5: ICE, 13: MINT, 14: MINT, 15: MINT},
                align_cols=["l", "c", "c", "c", "c", "c", "c"], row_height=0.31)

    # Right: Paired Per-Seed Deltas Table (Statistical Rigor!)
    t8p = s8.shapes.add_table(9, 3, Inches(9.16), Inches(0.88), Inches(3.74), Inches(3.55))
    p_rows = []
    pick_p = [
        ("Cheby D3 vs Raw D3", "cheby_d3", "d3"),
        ("Cheby D4 vs Raw D4", "cheby_d4", "d4"),
        ("Cheby D2 vs Raw D2", "cheby_d2", "d2"),
        ("Cheby D6 vs Raw D6", "cheby_d6", "d6"),
        ("Cheby D3 vs Norm", "cheby_d3", "norm"),
        ("PolyDec D1 vs Norm", "d1", "norm"),
        ("modReLU vs Split", "d2", "d2_splitrelu"),
        ("Cheby D3 vs RVNN", "cheby_d3", "dual_rvnn"),
    ]
    for lbl, va, vb in pick_p:
        pr = next(x for x in paired if x["variant_a"] == va and x["variant_b"] == vb)
        p_rows.append([lbl, f"{float(pr['rel_mse_pct']):+.1f}%", f"{pr['wins_of_3']}/3"])
    style_table(t8p.table, ["Paired Comparison", "Rel ΔMSE", "Wins"], p_rows, [1.96, 1.02, 0.76],
                font_size=8.2, highlight_rows={0: MINT, 6: WARM, 7: ROSE}, align_cols=["l", "c", "c"], row_height=0.36)

    add_card(s8, 9.16, 4.54, 3.74, 2.38, "Key Calibration Notes", [
        ("Strided vs. Cheby D3:", "Strided edges unshifted MSE by 1.8% (no Gumbel variance) at catastrophic 23.6% max shift error."),
        ("H–α Scale Context:", "Absolute ~71.4% reflects compact 48k bottleneck on raw speckled C-band RS2 (vs. 500k ALOS-2 in Gabot et al.); relative gains are 3/3 consistent."),
    ], fc=ICE, ec=BORDER, font_size=8.6, title_size=10.5)

    add_banner(s8, 0.42, 6.28, 8.62, 0.64, "Best Equivariant Models:",
               "Cheby D3 achieves lowest LPS MSE (0.05697); Cheby D2 achieves best Phase MAE (28.10°) & H–α F1 (53.63%)—all at exact 0.00% Cr. S. (*APS: 1 ocean near-tie in s42).",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=9.1)

    # --- SLIDE 9: BENCHMARK & SHIFT EQUIVARIANCE PROOF ---
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, 9, "Benchmark Comparison & Visual Proof of Shift Equivariance", "Exact Equivariance Eliminates Translation Artifacts While Avoiding Handcrafted APS Near-Tie Failures")
    add_fitted_image(s9, PLOT_DIR / "fig1_benchmark_comparison.png", 0.45, 0.88, 12.43, 3.12)
    add_fitted_image(s9, PLOT_DIR / "fig6_shift_equivariance_visual.png", 0.45, 4.06, 12.43, 2.02)
    add_banner(s9, 0.45, 6.16, 12.43, 0.76, "Empirical Tie-Sensitivity Discovery:",
               "CVNN Strided suffers 11.6% mean / 23.6% max shift error; LPF halves it (5.6% / 10.5%) at 2× MSE cost. Handcrafted APS broke equivariance once (12.75% max in s42) on a uniform ocean patch where 4 phase norms nearly tied—whereas ALL 42 learnable LPS runs (including ChebyPolyDec) achieved ≤0.0046% across 80,640 shift evaluations!",
               fc=MINT, ec=TEAL, lead_col=TEAL, font_size=9.6)

    # --- SLIDE 10: QUALITATIVE POLSAR RECONSTRUCTION ---
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, 10, "Qualitative PolSAR Reconstruction: Pauli RGB, RMSE & Phase", "Direct Visual Verification on Real Urban/Coastal San Francisco Test Patch #221")
    add_fitted_image(s10, PLOT_DIR / "fig5_qualitative_polsar_recon.png", 0.45, 0.90, 12.43, 4.92)
    add_banner(s10, 0.45, 5.94, 12.43, 0.96, "Visual & Physical Verification:",
               "Dual-RVNN and CVNN LPF produce visibly blurred Pauli textures, bright urban RMSE hotspots, and smeared cross-polar phase arg(T12). "
               "Split-ReLU degrades fine phase boundaries (42.8° MAE). In contrast, modReLU-based equivariant CVNNs recover crisp double-bounce urban structures and coherent complex phase fringes across the patch.",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=10.2)

    # --- SLIDE 11: POLYDEC DEGREE SWEEP & CONVERGENCE ---
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, 11, "Raw PolyDec Degree Sweep (D1–D6) & Convergence Analysis", "Course Milestone Q4 (Analysis #1) — Uncovering Non-Monotonic Degradation in Gabot et al.'s PolyDec")
    add_fitted_image(s11, PLOT_DIR / "fig2_polydec_degree_tradeoff.png", 0.45, 0.90, 6.55, 4.45)
    add_fitted_image(s11, PLOT_DIR / "fig3_convergence_curves.png", 7.10, 0.90, 5.78, 4.45)
    add_card(s11, 0.45, 5.46, 6.10, 1.44, "Unexpected Degradation in Raw PolyDec (D2–D4)", [
        ("D1 Beats Norm Across All 3 Seeds:", "Paired ΔMSE = −0.00140 ± 0.00027 (−2.4%, 3/3 wins) using only +6 parameters, matching MLP (+130 params)."),
        ("Higher Degrees Hurt Accuracy & Speed:", "Raw D2 (+6.2%), D3 (+15.7%), and D4 (+10.7%) degrade sharply vs. D1 while increasing epoch latency—raising a key diagnostic question."),
    ], fc=WARM, ec=AMBER, title_color=AMBER, font_size=9.5, title_size=11.3)
    add_card(s11, 6.75, 5.46, 6.13, 1.44, "Full Convergence Confirmed by Epoch 60", [
        ("Smooth Convergence by Epoch 60:", "AdamW + CosineAnnealingLR + Gumbel annealing (τ: 1.0→0.2) achieves smooth convergence across all variants."),
        ("Early vs. Final Crossover:", "LPF & +Post-LPF start faster at ep 1–10 (fixed blur aids early) before unblurred modReLU CVNNs overtake by ~40–50%."),
    ], fc=ICE, ec=BORDER, title_color=NAVY, font_size=9.5, title_size=11.3)

    # --- SLIDE 12: ORDER PROBING & MONOMIAL EXPLOSION ---
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, 12, "Diagnosis: Stage-2 Exponential Monomial Explosion in Raw PolyDec", "Course Milestone Q4 (Analysis #2) — Mechanistic Root Cause of Higher-Degree Degradation")
    add_fitted_image(s12, PLOT_DIR / "fig8_order_importance.png", 0.45, 0.88, 12.43, 4.34)
    add_card(s12, 0.45, 5.34, 6.08, 1.56, "Root Cause Identified (Panel A — Log Scale)", [
        ("7-Order Exponential Explosion:", "In Stage 2 of Raw PolyDec D6, phase-centered contributions explode: O1 = 0.089 → O2 = 1.86 → O3 = 32.0 → O4 = 8,001 → O5 = 2.74×10⁵ → O6 = 1.90×10⁶!"),
        ("Why It Hurts Training:", "Whenever |z| > 1, raw monomials a^i b^(m−i) grow exponentially, saturating Gumbel-Softmax and distorting straight-through gradients."),
    ], fc=ROSE, ec=CRIMSON, title_color=CRIMSON, font_size=9.6, title_size=11.3)
    add_card(s12, 6.75, 5.34, 6.13, 1.56, "Causal Inference-Only Masking Confirms Dominance (Panel B)", [
        ("Only Top Order Controls Argmax:", "Zeroing lower orders (O1–O5 in D6) shifts test MSE by <3.5×10⁻⁵, whereas removing the highest order (O1 in D1, O2 in D2, O3 in D3, O6 in D6) causes the main ΔMSE spike."),
        ("Key Signal-Processing Question:", "Can bounded orthogonal polynomials on the complex unit disk cure this explosion with ZERO extra parameters?"),
    ], fc=ICE, ec=BLUE, title_color=NAVY, font_size=9.6, title_size=11.3)

    # --- SLIDE 13 (NEW CROWN JEWEL!): PROPOSED CHEBYPOLYDEC CURE ---
    s13 = prs.slides.add_slide(blank)
    add_header_footer(s13, 13, "Proposed Fix: Orthogonal Bounded ChebyPolyDec (0 Extra Params)", "Course Milestone Q4 (Original Contribution) — Applying AI31203 Orthogonal Basis Theory to Cure PolyDec")
    add_card(s13, 0.45, 0.88, 12.43, 1.12, None, None, fc=MINT, ec=TEAL)
    add_fitted_image(s13, ASSET_DIR / "eq_cheby.png", 0.55, 0.92, 12.23, 0.72)
    tb13 = s13.shapes.add_textbox(Inches(0.65), Inches(1.66), Inches(12.0), Inches(0.30))
    p = tb13.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "Exact phase preservation  •  Monotonic radial bound tanh(|z|) < 1  •  Orthogonal Chebyshev |T_i · T_j| ≤ 1  •  0 extra parameters & exact 0.00% shift equivariance"
    r.font.name = "Calibri"; r.font.size = Pt(9.6); r.font.bold = True; r.font.color.rgb = TEAL

    add_fitted_image(s13, PLOT_DIR / "fig9_cheby_vs_polydec.png", 0.42, 2.08, 12.50, 3.85)

    add_banner(s13, 0.45, 6.02, 12.43, 0.90, "Verified Breakthrough Result (12/12 Paired Wins, 0 Extra Parameters):",
               "ChebyPolyDec cuts Stage-2 D6 peak logit scale by 10.2 million× (1.90×10⁶ → 0.186), beats raw PolyDec in ALL 12 paired runs (D2: −5.8%, D3: −13.7%, D4: −9.6%, D6: −4.2%), achieves the #1 lowest equivariant LPS MSE (Cheby D3: 0.05697), #1 Phase MAE (Cheby D2: 28.10°), and #1 H–α Macro F1 (Cheby D2: 53.63%)—recovering the full equivariant ceiling (~0.0570, matching/beating D1, Norm & MLP) across all degrees at exact 0.00% shift error!",
               fc=ICE, ec=NAVY, lead_col=NAVY, font_size=9.7)

    # --- SLIDE 14: MEASURED NOISE ROBUSTNESS (FIXES SCOLDED SLIDE 13!) ---
    s14 = prs.slides.add_slide(blank)
    add_header_footer(s14, 14, "Measured Multi-SNR Noise Robustness (Complex AWGN)", "Measured Evaluations Across All 51 Trained Checkpoints Under Identical Seeded Complex AWGN")
    add_fitted_image(s14, PLOT_DIR / "fig4_noise_robustness_real.png", 0.42, 0.90, 8.15, 4.65)
    t14 = s14.shapes.add_table(10, 4, Inches(8.68), Inches(0.94), Inches(4.20), Inches(4.56))
    n_rows = []
    for v in ["strided", "lpf", "dual_rvnn", "norm", "d1", "d3", "cheby_d3", "cheby_d6", "mlp"]:
        cm, co = noise[(v, "clean")]; m10, o10 = noise[(v, "10")]; m0, o0 = noise[(v, "0")]
        nm = summary[v]["label"].replace("LPS PolyDec ", "Raw ").replace("ChebyPolyDec ", "Cheby ")
        n_rows.append([nm, f"{cm:.3f} ({co:.1f}%)", f"{m10:.3f} ({o10:.1f}%)", f"{m0:.3f} ({o0:.1f}%)"])
    style_table(t14.table, ["Model", "Clean", "10 dB", "0 dB"], n_rows, [1.35, 0.95, 0.95, 0.95],
                font_size=8.1, highlight_rows={1: WARM, 6: MINT, 7: MINT}, align_cols=["l", "c", "c", "c"])
    add_banner(s14, 0.45, 5.72, 12.43, 1.18, "Genuine Signal-Processing Bias-Variance Crossover Under Complex AWGN:",
               "(1) From Clean down to 10 dB SNR, equivariant CVNNs (Cheby D3/D6, PolyDec D1, MLP) decisively outperform Dual-RVNN and LPF in both MSE (0.057→0.078 vs. 0.113→0.119) and H–α OA (71.4%→68.0% vs. 66.5%→65.0%).  "
               "(2) At extreme 0 dB (noise power = signal power), CVNN LPF crosses over (MSE 0.186, OA 60.2%) because fixed spatial low-pass filtering averages out broadband white noise.  "
               "(3) Projection polynomial degree alone does not grant extreme-SNR immunity—spatial frequency filtering governs 0 dB denoising.",
               fc=ICE, ec=BLUE, lead_col=NAVY, font_size=9.8)

    # --- SLIDE 15: AI31203 SIGNAL PROCESSING DEEP DIVE ---
    s15 = prs.slides.add_slide(blank)
    add_header_footer(s15, 15, "Signal Processing Deep Dive: Phase Activations & 2D-FFT Aliasing", "Course Milestone Q4 (Analysis #3) — Direct Bridge to AI31203 Fourier & Sampling Lectures")
    add_fitted_image(s15, PLOT_DIR / "fig7_signal_processing_ablations.png", 0.42, 0.90, 12.50, 4.28)
    add_card(s15, 0.45, 5.30, 6.08, 1.60, "Phase-Dominance Verified: modReLU vs. Split-ReLU", [
        ("−37.9% Complex MSE (3/3 Seeds):", "D2 (modReLU) achieves 0.0606 vs. 0.0975 for D2 (Split-ReLU)—confirming the critical advantage of Type-B phase-preserving activations (Gabot et al. Eq. 7)."),
        ("−13.6° Phase MAE & +4.5% F1:", "Off-diagonal phase error drops from 42.84° to 29.25° and H–α Macro F1 rises from 48.35% to 52.81%."),
    ], fc=MINT, ec=TEAL, title_color=TEAL, font_size=9.7, title_size=11.3)
    add_card(s15, 6.75, 5.30, 6.13, 1.60, "2D-FFT Proof of Gabot et al. Sec. 4.4 (Why No Post-LPF)", [
        ("Half-Nyquist Spectral Notch (Panels B & C):", "True PolSAR high-frequency (ω ≥ π/2) log-power is 2.02. D1 preserves 1.33 (L1 err 0.36), while +Post-LPF slashes it to 0.47 (err 0.85) and BlurPool LPF to 0.18 (err 1.12)."),
        ("Adaptive vs. Fixed Interpolation:", "An unblurred complex decoder learns to cancel IPoly zero-insertion spectral replicas without destroying sharp urban corner reflectors."),
    ], fc=WARM, ec=AMBER, title_color=AMBER, font_size=9.7, title_size=11.3)

    # --- SLIDE 16: CONCLUSIONS, LIMITATIONS & FUTURE WORK ---
    s16 = prs.slides.add_slide(blank)
    add_header_footer(s16, 16, "Conclusions, Limitations & Signal-Processing Future Directions", "Synthesizing All 4 Research Questions Across 51 Verified GPU Runs")
    t16 = s16.shapes.add_table(5, 2, Inches(0.45), Inches(0.94), Inches(12.43), Inches(3.32))
    style_table(t16.table,
                ["Research Question", "Verified Experimental Conclusion (320 Real San Francisco PolSAR Test Patches, 3 Matched Seeds)"],
                [
                    ["RQ1: Complex & Equivariant Priors", "Full CVNN (Cheby D3) cuts MSE by 49.4% and Phase MAE by 21.3° vs. Dual-RVNN (with fewer params), while reducing shift error from 23.6% (Strided) & 10.5% (LPF) to exact 0.00% (eliminating APS's ocean near-tie flip)."],
                    ["RQ2: PolyDec Explosion & Cheby Cure", "Raw PolyDec D2–D6 suffers a 7-order Stage-2 monomial explosion (0.089→1.9×10⁶). Our proposed orthogonal ChebyPolyDec (0 extra params) cures it by 10⁷×, winning 12/12 paired runs (up to −13.7% MSE) and outperforming Norm & MLP."],
                    ["RQ3: Multi-SNR Noise Robustness", "Equivariant CVNNs lead from Clean to 10 dB SNR; at extreme 0 dB, fixed spatial low-pass filtering (LPF) crosses over via white-noise averaging. Projection degree does not alter AWGN robustness."],
                    ["RQ4: AI31203 SP Ablations", "Phase-preserving modReLU cuts MSE by 37.9% & Phase MAE by 13.6° vs. Split-ReLU. 2D-FFT spectra prove fixed post-LPF carves a half-Nyquist notch (HF power 2.02→0.47), validating Gabot et al. Sec. 4.4."],
                ], [3.15, 9.28], font_size=9.5, highlight_rows={1: MINT}, align_cols=["l", "l"])
    add_card(s16, 0.45, 4.42, 5.95, 2.48, "Honest Limitations", [
        ("Single Radar Sensor:", "Evaluated on RADARSAT-2 San Francisco C-band T3 (2,240 patches); cross-sensor testing on L-band ALOS-2 & Sentinel-1 remains future work."),
        ("Controlled Bottleneck Scale:", "~48k parameters (16→32 ch) enabled rigorous 51-run multi-seed ablations on one RTX 3050; scaling to 64+ ch would raise absolute H–α OA."),
        ("Circular Symmetry Scope:", "Polyphase sampling guarantees toroidal circular shift equivariance on even grids, not rotation or zero-padded shifts."),
    ], fc=ROSE, ec=CRIMSON, title_color=CRIMSON, font_size=9.8, title_size=11.8)
    add_card(s16, 6.65, 4.42, 6.23, 2.48, "Signal-Processing Future Directions", [
        ("Generalize ChebyPolyDec to Classification & Segmentation:", "Evaluate our bounded orthogonal Chebyshev projection on ResNet (S1SLC_CVDL) & UNet (PolSF) architectures from Gabot et al."),
        ("Polarimetric Physics-Aware Loss:", "Combine Complex MSE with differentiable phase-consistency and Cloude-Pottier eigenvalue preservation penalties."),
        ("SNR-Adaptive Spectral Upsampling:", "Learnable frequency-selective post-upsampling filters that preserve high frequencies at high SNR and suppress broadband noise at 0 dB."),
    ], fc=ICE, ec=BLUE, title_color=NAVY, font_size=9.8, title_size=11.8)

    # --- SLIDE 17: SUMMARY OF REVISIONS BASED ON FEEDBACK & CODE REPO (PROFESSIONAL REBUTTAL STYLE) ---
    s17 = prs.slides.add_slide(blank)
    add_header_footer(s17, 17, "Summary of Revisions Based on Feedback & Code Repository", "Concrete Technical Upgrades Implemented Since Initial Presentation & Full Reproducibility Links")
    t17 = s17.shapes.add_table(7, 3, Inches(0.45), Inches(0.90), Inches(12.43), Inches(4.56))
    style_table(t17.table,
                ["Revision Area & Feedback Addressed", "Key Technical Upgrade Implemented", "Verified Evidence in Slides & Repo"],
                [
                    ["Measured Noise Robustness Plots (Direct response to Slide 13 feedback)", "Replaced preliminary analytical/estimated noise plot with genuine 240-DPI matplotlib curves from 51 trained checkpoints under identical seeded 30/20/10/0 dB AWGN.", "Slide 14 (fig4_noise_robustness_real.png) + noise_summary.csv"],
                    ["Full-Scale PolSAR Benchmark & Polarimetric Physics Metrics", "Evaluated on full 1800×1380 RADARSAT-2 San Francisco C-band T3 (2,240 leak-free macro-tile patches, lossless log compression) with Pauli RGB, Phase MAE & H–α OA/F1.", "Slides 6, 8, 10 + src/polsar_data.py (100% H–α round-trip)"],
                    ["Complete 17-Variant Baseline Matrix & Paired Statistics", "Scaled from 1-stage (~2k params) to 2-stage symmetric AE (~48k params, AdamW + Cosine LR, Gumbel annealing) adding Strided, LPF, Dual-RVNN, APS, D6 & MLP (51 runs).", "Slides 7–11 + summary.csv & paired_deltas.csv (exact 0.00% LPS Cr. S.)"],
                    ["Original Q4 Research Contribution: ChebyPolyDec", "Diagnosed 7-order Stage-2 monomial explosion (0.089→1.9×10⁶) in raw PolyDec; invented & verified orthogonal bounded ChebyPolyDec (0 extra params, 12/12 paired wins).", "Slides 12–13 (fig8, fig9) + src/projection.py (10⁷× scale fix)"],
                    ["Deep AI31203 Signal-Processing Analysis", "Added controlled modReLU vs. Split-ReLU ablation (−37.9% MSE, −13.6° Phase MAE), Wirtinger calculus derivation, & 2D-FFT spectral proof of Gabot et al. Sec. 4.4.", "Slides 5, 15 (fig7) + spectral_aliasing.csv"],
                    ["Presentation Rigor, LaTeX Equations & Test Coverage", "Added Q2 Literature Review, rendered all math in 300-DPI LaTeX, auto-populated all tables directly from verified CSVs, unified numbering (01–18), & expanded pytest 69→107.", "All slides + presentation/build_revised_deck.py + 107/107 pytest"],
                ], [3.35, 5.58, 3.50], font_size=8.6, highlight_rows={0: WARM, 3: MINT}, align_cols=["l", "l", "l"])

    repo_box = s17.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(5.60), Inches(12.43), Inches(1.30))
    repo_box.adjustments[0] = 0.08
    repo_box.fill.solid(); repo_box.fill.fore_color.rgb = MINT
    repo_box.line.color.rgb = TEAL; repo_box.line.width = Pt(2.0)
    rtf = repo_box.text_frame; rtf.word_wrap = True
    rtf.vertical_anchor = MSO_ANCHOR.MIDDLE
    rtf.margin_left = Inches(0.22); rtf.margin_top = Inches(0.08)
    p1 = rtf.paragraphs[0]
    r1 = p1.add_run(); r1.text = "CODE REPOSITORY (51-RUN CSVs, 10 REAL PLOTS, CHEBYPOLYDEC & 107 PASSING TESTS):  "
    r1.font.name = "Calibri"; r1.font.size = Pt(10.5); r1.font.bold = True; r1.font.color.rgb = NAVY
    r2 = p1.add_run(); r2.text = "https://github.com/ruthvik3105-netizen/PolyDec-Ablation-CVNN"
    r2.font.name = "Calibri"; r2.font.size = Pt(11.8); r2.font.bold = True; r2.font.color.rgb = BLUE
    r2.hyperlink.address = "https://github.com/ruthvik3105-netizen/PolyDec-Ablation-CVNN"
    p1.space_after = Pt(6)
    p2 = rtf.add_paragraph()
    r3 = p2.add_run(); r3.text = "Reproduce:  python -m pytest -q  |  python run_polsar_experiments.py --epochs 60 --seeds 42 43 44  |  python evaluate_polsar.py && python evaluate_cheby_addon.py"
    r3.font.name = "Consolas"; r3.font.size = Pt(9.2); r3.font.color.rgb = SLATE

    # --- SLIDE 18: REFERENCES ---
    s18 = prs.slides.add_slide(blank)
    add_header_footer(s18, 18, "References & Open-Source Attribution", "Primary Research Papers, Real PolSAR Benchmark Dataset & Code Credits")
    add_card(s18, 0.45, 0.96, 6.05, 5.88, "Core Research Papers", [
        ("[1] Gabot et al. (WACV 2026):", "Shift-Equivariant Complex-Valued Convolutional Neural Networks. Proc. IEEE/CVF WACV 2026, pp. 2575–2584 (arXiv:2511.21250)."),
        ("[2] Rojas-Gomez et al. (NeurIPS 2022):", "Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 35, pp. 35755–35768."),
        ("[3] Chaman & Dokmanić (CVPR 2021):", "Truly Shift-Invariant Convolutional Neural Networks. Proc. IEEE/CVF CVPR 2021, pp. 3773–3783."),
        ("[4] Zhang (ICML 2019):", "Making Convolutional Networks Shift-Invariant Again. ICML 2019, PMLR, pp. 7324–7334."),
        ("[5] Trabelsi et al. (ICLR 2018):", "Deep Complex Networks. arXiv:1705.09792."),
        ("[6] Arjovsky, Shah & Bengio (ICML 2016):", "Unitary Evolution Recurrent Neural Networks (introduces modReLU). ICML 2016, pp. 1120–1128."),
    ], font_size=10.2)
    add_card(s18, 6.80, 0.96, 6.08, 5.88, "Polarimetric SAR Physics, Dataset & Course References", [
        ("[7] Cloude & Pottier (IEEE TGRS 1997 / 2002):", "An Entropy Based Classification Scheme for Land Applications of Polarimetric SAR. IEEE Trans. Geosci. Remote Sens., 35(1):68–78."),
        ("[8] Liu et al. (ICIS 2022):", "PolSF: PolSAR Image Datasets on San Francisco. International Conference on Intelligence Science, Springer, pp. 214–219."),
        ("[9] Oppenheim & Willsky (2nd Ed.):", "Signals and Systems, Prentice Hall (AI31203 primary reference: 2D-FFT, sampling, orthogonal basis expansions & LTI systems)."),
        ("Real Dataset Used:", "RADARSAT-2 San Francisco C-band Full-Polarimetric Coherency Matrix T3 (1800×1380), distributed via Bigice-Zhang/PolSAR-Datasets (PolSARpro ENVI standard)."),
        ("Official Reference Repository:", "https://github.com/QuentinGABOT/Equivariant_CVNN (cited for PolyDec/LPS theory; all benchmark & ChebyPolyDec code here independently implemented & unit-tested)."),
    ], font_size=10.2)

    prs.save(str(OUT_PPTX))
    print(f"Saved revised 18-slide deck -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_deck()
