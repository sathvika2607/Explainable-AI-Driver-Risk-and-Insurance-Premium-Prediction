"""
Build Full 23-Slide Review-2 Presentation for B.Tech Final Year Review
Project: Explainable AI-Based Driver Risk Assessment and Dynamic Insurance Premium Prediction
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# -------------------------------------------------------------
# PALETTE & CONSTANTS
# -------------------------------------------------------------
BG_COLOR = RGBColor(11, 17, 32)        # #0B1120 Deep Dark Navy
CARD_BG = RGBColor(22, 32, 50)         # #162032 Slate Navy Card
CARD_BORDER = RGBColor(51, 65, 85)     # #334155 Subtle Border
ACCENT_BLUE = RGBColor(56, 189, 248)   # #38BDF8 Sky Blue Accent
ACCENT_TEAL = RGBColor(45, 212, 191)   # #2DD4BF Teal Accent
ACCENT_PURPLE = RGBColor(168, 85, 247) # #A855F7 Purple Accent
ACCENT_RED = RGBColor(248, 113, 113)   # #F87171 Coral Red
ACCENT_GREEN = RGBColor(52, 211, 153)  # #34D399 Emerald Green
TEXT_WHITE = RGBColor(248, 250, 252)   # #F8FAFC Heading White
TEXT_MUTED = RGBColor(148, 163, 184)   # #94A3B8 Secondary Gray
TEXT_BODY = RGBColor(226, 232, 240)    # #E2E8F0 Body Text
BADGE_BG = RGBColor(30, 41, 59)        # #1E293B

FONT_TITLE = "Trebuchet MS"
FONT_BODY = "Calibri"

ASSETS_DIR = r"c:\Users\gurub\OneDrive\Desktop\Driver Insurance Premium\presentation_assets"
OUTPUT_FILE = r"c:\Users\gurub\OneDrive\Desktop\Driver Insurance Premium\Explainable_AI_Driver_Risk_Assessment_Presentation.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]
TOTAL_SLIDES = 23

# -------------------------------------------------------------
# CORE HELPERS
# -------------------------------------------------------------
def set_slide_background(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR

def add_header(slide, tag_text, title_text, subtitle_text, slide_num):
    # Top Accent Line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.35), Inches(11.733), Inches(0.035))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT_BLUE
    line.line.fill.background()

    # Header Textbox
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.48), Inches(10.5), Inches(1.05))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_tag = tf.paragraphs[0]
    p_tag.text = tag_text.upper()
    p_tag.font.name = FONT_BODY
    p_tag.font.size = Pt(10)
    p_tag.font.bold = True
    p_tag.font.color.rgb = ACCENT_TEAL
    p_tag.space_after = Pt(2)

    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.name = FONT_TITLE
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = TEXT_WHITE
    p_title.space_after = Pt(2)

    if subtitle_text:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle_text
        p_sub.font.name = FONT_BODY
        p_sub.font.size = Pt(11)
        p_sub.font.color.rgb = TEXT_MUTED

    # Slide Number Pill
    num_box = slide.shapes.add_textbox(Inches(11.3), Inches(0.48), Inches(1.233), Inches(0.4))
    ntf = num_box.text_frame
    ntf.margin_left = ntf.margin_top = ntf.margin_right = ntf.margin_bottom = 0
    np = ntf.paragraphs[0]
    np.alignment = PP_ALIGN.RIGHT
    np.text = f"{slide_num:02d} / {TOTAL_SLIDES:02d}"
    np.font.name = FONT_BODY
    np.font.size = Pt(11)
    np.font.bold = True
    np.font.color.rgb = TEXT_MUTED

def create_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    return card

def add_notes(slide, notes_text):
    notes_slide = slide.notes_slide
    text_frame = notes_slide.notes_text_frame
    text_frame.text = notes_text.strip()

def add_bullet(tf, title, body, bold_title=True, font_size=12, text_color=TEXT_BODY, space_after=6, title_color=ACCENT_BLUE):
    p = tf.add_paragraph() if len(tf.paragraphs[0].text) > 0 else tf.paragraphs[0]
    p.space_after = Pt(space_after)
    if title:
        run_title = p.add_run()
        run_title.text = title + " "
        run_title.font.name = FONT_BODY
        run_title.font.bold = bold_title
        run_title.font.size = Pt(font_size)
        run_title.font.color.rgb = title_color
    if body:
        run_body = p.add_run()
        run_body.text = body
        run_body.font.name = FONT_BODY
        run_body.font.bold = False
        run_body.font.size = Pt(font_size)
        run_body.font.color.rgb = text_color

def format_cell(cell, text, bold=False, font_size=11, color=TEXT_BODY, bg_color=None, align=PP_ALIGN.LEFT):
    if bg_color:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    tf = cell.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    p.font.name = FONT_BODY
    p.font.bold = bold
    p.font.size = Pt(font_size)
    p.font.color.rgb = color

print("Ready to construct slides.")
