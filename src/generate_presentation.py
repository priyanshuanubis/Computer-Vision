"""Generate architecture diagram and STAI211 CO6 End-Term Presentation (.pptx)."""

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


NAVY = RGBColor(0x14, 0x28, 0x4B)
TEAL = RGBColor(0x1B, 0x7F, 0x79)
CORAL = RGBColor(0xD9, 0x5F, 0x43)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def build_architecture_diagram(out_path: Path) -> None:
    """Render a clean pipeline diagram for the hybrid YOLO + MobileSAM system."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.5, 4.2), dpi=200)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#14284b", title_c="white", body_c="#1e293b"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.8, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.52), w, 0.52, boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=0, facecolor=ec,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 0.52) / 2, body, ha="center", va="center",
                fontsize=8.3, color=body_c, linespacing=1.35)

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.8, color="#334155"),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, label,
                    ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")

    box(0.2, 0.9, 2.1, 2.4, "1. Input Scene",
        "2K Site Frame\n(2048 x 1360 px)\n\nGlobal Frame +\n2x2 Overlap Tiles\n(20% overlap)",
        "#eef2f6", "#14284b")
    box(2.9, 0.9, 2.5, 2.4, "2. Stage-1: YOLO11n",
        "C3k2 + C2PSA Attention\nPANet Multi-Scale Neck\nDecoupled Head (DFL+CIoU)\n\n12 PPE & Hazard Classes\n2.6M Params | 6.5 GFLOPs",
        "#e6f4f1", "#1b7f79")
    box(6.0, 0.9, 2.5, 2.4, "3. Class-Aware NMS",
        "Fuse Global + Tile Boxes\nIoU Threshold = 0.55\n\nFilter Prompts:\nPerson (5) & Forklift (10)\n-> Geometric Box Prompts",
        "#fdf3ef", "#d95f43")
    box(9.1, 0.9, 3.1, 2.4, "4. Stage-2: MobileSAM + Audit",
        "TinyViT Image Encoder\nBox Prompt Encoder\nTwo-Way Mask Decoder\n\nPixel Silhouette Clearance\nSuppress False BBox Alarms",
        "#eef2f6", "#14284b")

    arrow(2.38, 2.1, 2.82, 2.1)
    arrow(5.48, 2.1, 5.92, 2.1)
    arrow(8.58, 2.1, 9.02, 2.1)

    ax.text(6.25, 0.28,
            "Why Hybrid? YOLO supplies semantic labels & box prompts in ~26 ms (416px CPU); MobileSAM extracts zero-shot pixel masks without mask training labels.",
            ha="center", va="center", fontsize=8.5, style="italic", color="#334155")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def add_header(slide, title: str, tag: str = "") -> None:
    """Apply consistent executive header bar to a content slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = LIGHT_BG

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.85))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(9.5), Inches(0.6))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if tag:
        tb_tag = slide.shapes.add_textbox(Inches(10.0), Inches(0.22), Inches(2.9), Inches(0.45))
        p2 = tb_tag.text_frame.paragraphs[0]
        p2.text = tag
        p2.alignment = PP_ALIGN.RIGHT
        p2.font.size = Pt(11)
        p2.font.bold = True
        p2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)


def add_bullets(slide, left: float, top: float, width: float, height: float,
                heading: str, items: list[str], accent: RGBColor = TEAL, font_pt: int = 13) -> None:
    """Add a clean card with a colored accent header and bulleted items."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    card.line.width = Pt(1)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.34), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(font_pt + 2)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for item in items:
        p = tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = SLATE
        p.space_after = Pt(4)


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_deck(eda_path: Path, fig_dir: Path, out_pptx: Path) -> None:
    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "STAI211: Computer Vision — End-Term Project (CO6)"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
    p.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "PPE-Guard: Construction Safety & Hazard-Zone Auditing\nvia Anchor-Free Detection (YOLO) & Box-Prompted MobileSAM"
    p2.font.size = Pt(32)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_after = Pt(18)

    p3 = tf.add_paragraph()
    p3.text = (
        f"Public Dataset: Ultralytics Construction-PPE (CC BY 4.0) — {eda['total_images']} Images, "
        f"{eda['total_boxes']:,} Annotations, 12 Classes\n"
        "Pipeline: Global + 2x2 Tiled YOLO11n  ->  Class-Aware NMS  ->  Zero-Shot Box-Prompted MobileSAM"
    )
    p3.font.size = Pt(15)
    p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    add_notes(s1, "Welcome examiner. Today I present PPE-Guard, a hybrid YOLO + MobileSAM computer vision system for construction PPE compliance and forklift proximity auditing.")

    # Slide 2: Problem Statement & Motivation
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem Statement & Motivation", "PROBLEM FORMULATION")
    add_bullets(s2, 0.55, 1.15, 5.9, 5.75, "Why Standard Bounding-Box Detectors Fall Short", [
        "Industrial safety requires detecting both PPE compliance (helmet, vest, gloves, goggles, boots) and violations (no_helmet, no_vest, etc.) alongside heavy machinery (forklift).",
        "Tiny-Object Collapse: In 2K site images (median 2048x1360), resizing to 640x640 shrinks 38.79% of boxes below 32x32 px (1,677 boxes < 10x10 px).",
        "2D BBox Proximity False Alarms: Rectangular bounding boxes around a diagonal forklift boom and a nearby worker overlap in bbox IoU even when physical pixel clearance is safe.",
        "Annotation Bottleneck: Pixel-level mask labels are expensive; bounding boxes are widely available.",
    ], accent=CORAL)
    add_bullets(s2, 6.8, 1.15, 5.95, 5.75, "Formulated Hybrid Solution: PPE-Guard", [
        "Stage 1 (Semantic Detection): Fine-tuned YOLO11n with 2x2 overlapping tile inference rescues tiny PPE items (no_goggle, no_helmet, gloves).",
        "Stage 2 (Zero-Shot Boundary Refinement): Box-prompted MobileSAM converts Person and forklift boxes into pixel-accurate silhouettes without mask supervision.",
        "Hazard Auditing: Compute exact Euclidean pixel distance and mask overlap between worker and forklift silhouettes to suppress false bbox alarms.",
        "Reproducible Public Data: Built on CC BY 4.0 Construction-PPE (800 train / 200 val images).",
    ], accent=TEAL)
    add_notes(s2, "Key takeaway: Two distinct failure modes motivate our architecture—scale collapse for tiny PPE items and rectangular bbox overestimation for machinery proximity.")

    # Slide 3: Architectural & Algorithmic Justification (20%)
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Architectural & Algorithmic Justification (Rubric: 20%)", "ARCHITECTURE")
    s3.shapes.add_picture(str(fig_dir / "fig3_architecture_pipeline.png"), Inches(0.55), Inches(1.05), width=Inches(12.2))
    add_bullets(s3, 0.55, 4.95, 3.9, 2.2, "Why YOLO11n over Faster R-CNN?", [
        "Anchor-free decoupled head avoids rigid anchor tuning across 21.9x scale gap (no_helmet 16.7px vs forklift 366.9px).",
        "C3k2 + C2PSA spatial attention focuses on small head/hand regions at 2.6M params (6.5 GFLOPs).",
    ], accent=TEAL, font_pt=11)
    add_bullets(s3, 4.7, 4.95, 3.9, 2.2, "Loss Functions & Localization", [
        "CIoU Loss optimizes aspect ratio & center distance; Distribution Focal Loss (DFL) models box-edge uncertainty under occlusion.",
        "Single-stage PANet FPN fuses P3 (stride 8) high-res features for tiny PPE.",
    ], accent=NAVY, font_pt=11)
    add_bullets(s3, 8.85, 4.95, 3.9, 2.2, "Why Box-Prompted MobileSAM?", [
        "SAM 'everything' mode is class-agnostic and fragments background clutter.",
        "Prompting MobileSAM with YOLO Person/forklift boxes gives semantic masks with zero mask labels.",
    ], accent=CORAL, font_pt=11)
    add_notes(s3, "Explain C3k2, C2PSA, decoupled head, DFL+CIoU, and why YOLO+SAM avoids both Faster R-CNN latency and SAM everything-mode over-segmentation.")

    # Slide 4: Data Literacy & Scale/Class Audit (15%)
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Data Literacy: Class Imbalance & Scale Skew (Rubric: 15%)", "DATA LITERACY")
    s4.shapes.add_picture(str(fig_dir / "fig1_eda_class_and_scale.png"), Inches(0.5), Inches(1.05), width=Inches(8.3))
    add_bullets(s4, 8.95, 1.05, 3.9, 6.0, "Observed EDA Findings", [
        f"Total: {eda['total_images']} imgs ({eda['train_images']} train / {eda['val_images']} val), {eda['total_boxes']:,} boxes, 0 unlabeled.",
        "7.2:1 Class Imbalance: boots (2,484) & Person (2,443) vs. no_goggle (347) & forklift (348).",
        "38.79% of all boxes are COCO-Small (<32x32 px) at 640x640 input.",
        "Severe Scale Asymmetry: 95.7% of no_goggle (median 16.8px) & 60.9% of no_helmet (16.7px) are Small, vs. 81.0% Large for forklift (366.9px).",
    ], accent=NAVY, font_pt=12)
    add_notes(s4, "Highlight the exact measured EDA numbers from src/eda_bias_audit.py. Note the 21.9x median scale gap between no_helmet and forklift.")

    # Slide 5: Bias Recognition & Data Leakage Audit (15%)
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Bias Recognition, Domain Skew & Leakage Audit (Rubric: 15%)", "BIAS & LEAKAGE")
    s5.shapes.add_picture(str(fig_dir / "fig2_eda_bias_and_priors.png"), Inches(0.5), Inches(1.1), width=Inches(8.3))
    add_bullets(s5, 8.95, 1.1, 3.9, 5.9, "Identified Dataset Biases", [
        f"Daytime Illumination Bias: Mean HSV luminance = {eda['mean_luminance']}/255; only 0.2% low-light (<70) and 0.2% overexposed (>180).",
        "Staged vs. Wild Skew: Compliant items (goggles median 42.1px) appear in close-up portraits; violations (no_goggle 16.8px) appear in wide shots.",
        "Compliance Ratio Skew: Positive PPE labels outnumber violations 2.4x–3.3x.",
        "Leakage Audit: 0 exact MD5 duplicates; 1 cross-split dHash near-duplicate (Hamming=4) flagged.",
    ], accent=CORAL, font_pt=12)
    add_notes(s5, "Explain why daytime bias creates deployment risk for night shifts/tunnels, and how we audited MD5 + 64-bit dHash for train/val leakage.")

    # Slide 6: Experimental & Ablation Protocol (20%)
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Ablation & Experimental Rigor Protocol (Rubric: 20%)", "ABLATIONS")
    add_bullets(s6, 0.55, 1.15, 5.9, 2.8, "Axis 1 & 2: Architecture & Resolution/Tiling", [
        "Controlled Training (seed=42, cos_lr=True, imgsz=416): Zero-Shot COCO YOLO11n vs. Fine-Tuned YOLOv8n vs. Fine-Tuned YOLO11n.",
        "1-Epoch CPU Benchmark Observed: YOLO11n (2.60M params, 6.5 GFLOPs) reached mAP@0.5 = 0.302 in 1 epoch (162s); warm CPU inference = 25.6 ms (416px) / 64.6 ms (640px).",
        "Resolution & Tiling Sweep: Single-frame {320, 416, 640, 960} vs. Global 640 + 2x2 Overlapping Tiles (20% overlap + Class-Aware NMS).",
    ], accent=TEAL, font_pt=12)
    add_bullets(s6, 6.8, 1.15, 5.95, 2.8, "Axis 3 & 4: Operating Point & Segmentation", [
        "Confidence Sweep (0.10 to 0.65) & NMS IoU Sweep to balance missed-violation risk (FN) vs. alert fatigue (FP).",
        "Segmentation Comparison (src/yolo_sam_pipeline.py): 2D BBox Proxy vs. Classical GrabCut vs. Box-Prompted MobileSAM.",
        "Metric: False BBox Alarm Suppression Rate when mask pixel clearance > danger threshold (40 px).",
    ], accent=NAVY, font_pt=12)
    add_bullets(s6, 0.55, 4.25, 12.2, 2.7, "Reproducible Codebase Modules (Ready to Execute End-to-End)", [
        "src/download_data.py & src/eda_bias_audit.py -> Automated dataset fetch + 14,863-box EDA, dHash leakage, and scale audit (executed).",
        "src/train_detectors.py -> Controlled YOLOv8n vs. YOLO11n training with deterministic seeding and CSV telemetry.",
        "src/run_ablations.py -> COCO-style 101-point mAP, scale-stratified Small/Medium/Large recall, 2x2 tiled inference, and threshold sweeps.",
    ], accent=CORAL, font_pt=12)
    add_notes(s6, "Be transparent: report only the observed 1-epoch CPU benchmark and EDA metrics, and walk through the implemented ablation scripts.")

    # Slide 7: Deep Failure Analysis & Stress-Test Framework (20%)
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Deep Failure Analysis & Domain-Shift Stress Tests (Rubric: 20%)", "FAILURE ANALYSIS")
    add_bullets(s7, 0.55, 1.15, 5.9, 5.8, "TIDE-Style Error Taxonomy (src/failure_and_stress_analysis.py)", [
        "Localization Error (0.1 <= IoU < 0.5): Loose boxes on occluded limbs/boots.",
        "Compliance-Pair Confusion: Intra-pair swaps (helmet <-> no_helmet, vest <-> no_vest) when caps/hair or orange shirts mimic PPE.",
        "Background False Positives (IoU < 0.1): Yellow scaffolding or machinery textures triggering false helmet/vest detections.",
        "Scale-Stratified Missed Detections (FN): Concentrated in COCO-Small (<32x32 px) no_goggle and distant no_helmet instances.",
    ], accent=CORAL, font_pt=12.5)
    add_bullets(s7, 6.8, 1.15, 5.95, 5.8, "Controlled Environmental Stress Tests & Mitigations", [
        "Low-Light / Night Shift (gamma=2.4, x0.65): Tests resilience outside the 99.6% daytime training distribution.",
        "CLAHE Low-Light Recovery: Contrast-Limited Adaptive Histogram Equalization in LAB space before inference.",
        "Motion Blur (11-px kernel): Simulates forklift/bodycam vibration.",
        "Harsh Glare & Gaussian Noise (sigma=20): Tests robustness to outdoor sun flare and sensor noise.",
    ], accent=TEAL, font_pt=12.5)
    add_notes(s7, "Walk through the 6 error buckets in decompose_errors() and the 5 synthetic perturbations in apply_perturbation().")

    # Slide 8: Viva-Voce Defense & Key Takeaways (25%)
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Project Defense / Examiner Q&A Readiness (Rubric: 25%)", "VIVA DEFENSE")
    add_bullets(s8, 0.55, 1.15, 5.9, 5.8, "Anticipated Interrogation Topics", [
        "Q: Why not train an end-to-end segmentation model (e.g., U-Net / YOLOv8-seg)? -> Dataset has only box labels; YOLO+MobileSAM achieves zero-shot pixel silhouettes without mask annotation cost.",
        "Q: Why does DFL + CIoU outperform Smooth L1? -> CIoU penalizes aspect-ratio & center-distance mismatch; DFL learns a discrete edge distribution for ambiguous/occluded boundaries.",
        "Q: How does MobileSAM encode YOLO boxes? -> Top-left and bottom-right corners are embedded with positional encodings + learned corner-type tokens into the two-way transformer decoder.",
    ], accent=NAVY, font_pt=12)
    add_bullets(s8, 6.8, 1.15, 5.95, 5.8, "Deployment & Ethical Considerations", [
        "Safety vs. Alert Fatigue: Operating threshold must be tuned asymmetrically (prioritize high Recall for no_helmet/forklift proximity, use SAM clearance to cut false alarms).",
        "Privacy & Worker Monitoring: Edge CPU inference (~26–65 ms/frame) avoids streaming raw video to cloud; anonymize worker faces before logging.",
        "Full Q&A Bank: 10 detailed technical Q&As documented in VIVA_DEFENSE_QA.md.",
    ], accent=TEAL, font_pt=12)
    add_notes(s8, "Refer to VIVA_DEFENSE_QA.md for full mathematical and architectural answers during examiner Q&A.")

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"Presentation saved -> {out_pptx} ({len(prs.slides)} slides)")


def main() -> None:
    fig_dir = Path("results/figures")
    build_architecture_diagram(fig_dir / "fig3_architecture_pipeline.png")
    build_deck(
        eda_path=Path("results/eda_summary.json"),
        fig_dir=fig_dir,
        out_pptx=Path("presentation/PPE_Guard_STAI211.pptx"),
    )


if __name__ == "__main__":
    main()
