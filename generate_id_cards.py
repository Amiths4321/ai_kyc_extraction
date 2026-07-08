"""
Generates synthetic ID card images with structured fields (name, ID number,
DOB, address) — some clean, some with the real-world quality problems
(rotation, noise, low contrast) your Tesseract project already tested,
but now applied to a document with STRUCTURE we need to parse, not just
a single sentence.

Run:  python generate_id_cards.py
Creates: id_cards/*.png
"""

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random
import os

os.makedirs("id_cards", exist_ok=True)
random.seed(42)

def get_font(size=24):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()

def get_bold_font(size=28):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


applicants = [
    {"name": "SARAH JENNIFER MILLER", "id_number": "ID-84729301", "dob": "14-MAR-1988", "address": "482 OAKWOOD DRIVE, SPRINGFIELD"},
    {"name": "RAJESH KUMAR PATEL", "id_number": "ID-19283746", "dob": "22-JUL-1992", "address": "17 MAPLE STREET, RIVERTON"},
    {"name": "MARIA ELENA GARCIA", "id_number": "ID-56473829", "dob": "05-NOV-1979", "address": "903 SUNSET BLVD, FAIRVIEW"},
]


def draw_id_card(applicant, filename, rotate=0, noise=False, blur=False, low_contrast=False):
    width, height = 850, 540
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)

    text_color = (180, 180, 180) if low_contrast else (20, 20, 20)

    # Card border and header, like a real ID layout
    draw.rectangle([10, 10, width - 10, height - 10], outline=(30, 60, 120), width=4)
    draw.rectangle([10, 10, width - 10, 90], fill=(30, 60, 120))
    draw.text((30, 25), "NATIONAL IDENTIFICATION CARD", fill="white", font=get_bold_font(30))

    # Fields, laid out like a real ID
    y = 130
    fields = [
        ("NAME:", applicant["name"]),
        ("ID NUMBER:", applicant["id_number"]),
        ("DATE OF BIRTH:", applicant["dob"]),
        ("ADDRESS:", applicant["address"]),
    ]
    for label, value in fields:
        draw.text((40, y), label, fill=(90, 90, 90), font=get_font(20))
        draw.text((280, y), value, fill=text_color, font=get_bold_font(24))
        y += 70

    if noise:
        pixels = img.load()
        for _ in range(20000):
            x = random.randint(0, width - 1)
            y2 = random.randint(0, height - 1)
            pixels[x, y2] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=1.8))

    if rotate:
        img = img.rotate(rotate, expand=True, fillcolor="white")

    img.save(f"id_cards/{filename}")
    return applicant


# Generate one clean and one degraded version per applicant
print("Generating ID cards...")
for i, applicant in enumerate(applicants):
    draw_id_card(applicant, f"applicant_{i}_clean.png")
    draw_id_card(applicant, f"applicant_{i}_rotated.png", rotate=6)
    draw_id_card(applicant, f"applicant_{i}_noisy.png", noise=True)
    draw_id_card(applicant, f"applicant_{i}_lowcontrast.png", low_contrast=True)

print(f"Created {len(applicants) * 4} ID card images in ./id_cards/")
print("\nGround truth data (for checking extraction accuracy):")
for i, a in enumerate(applicants):
    print(f"  applicant_{i}: {a}")
