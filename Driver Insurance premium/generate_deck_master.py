"""
Master Orchestrator to Build Full 23-Slide Review-2 Presentation
Project: Explainable AI-Based Driver Risk Assessment and Dynamic Insurance Premium Prediction
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches

from slides_part1 import (
    make_slide_1, make_slide_2, make_slide_3, make_slide_4,
    make_slide_5, make_slide_6, make_slide_7, make_slide_8
)

from slides_part2 import (
    make_slide_9, make_slide_10, make_slide_11, make_slide_12,
    make_slide_13, make_slide_14, make_slide_15, make_slide_16
)

from slides_part3 import (
    make_slide_17, make_slide_18, make_slide_19, make_slide_20,
    make_slide_21, make_slide_22, make_slide_23
)

OUTPUT_FILE = r"c:\Users\gurub\OneDrive\Desktop\Driver Insurance Premium\Explainable_AI_Driver_Risk_Assessment_Presentation.pptx"

def main():
    print("Initializing Widescreen (16:9) Presentation...")
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    print("Building Part 1 (Slides 1 - 8)...")
    make_slide_1(prs)
    make_slide_2(prs)
    make_slide_3(prs)
    make_slide_4(prs)
    make_slide_5(prs)
    make_slide_6(prs)
    make_slide_7(prs)
    make_slide_8(prs)

    print("Building Part 2 (Slides 9 - 16)...")
    make_slide_9(prs)
    make_slide_10(prs)
    make_slide_11(prs)
    make_slide_12(prs)
    make_slide_13(prs)
    make_slide_14(prs)
    make_slide_15(prs)
    make_slide_16(prs)

    print("Building Part 3 (Slides 17 - 23)...")
    make_slide_17(prs)
    make_slide_18(prs)
    make_slide_19(prs)
    make_slide_20(prs)
    make_slide_21(prs)
    make_slide_22(prs)
    make_slide_23(prs)

    print(f"Saving presentation to: {OUTPUT_FILE} ...")
    prs.save(OUTPUT_FILE)
    print("SUCCESS! Presentation generated successfully.")
    print(f"Total Slides: {len(prs.slides)}")

if __name__ == "__main__":
    main()
