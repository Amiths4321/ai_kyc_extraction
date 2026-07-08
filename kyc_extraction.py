"""
KYC Document Extraction — OpenCV Preprocessing + Tesseract + Field Parsing
=============================================================================
Run (in order):
    python generate_id_cards.py
    python kyc_extraction.py

Setup:  pip install pytesseract pillow opencv-python-headless
        sudo apt install tesseract-ocr

Concepts this teaches (extends your ocr_comparison.py project):
    - Your earlier OCR project extracted raw text. Real KYC needs
      STRUCTURED fields (name, ID number, DOB, address) — this requires
      an extra parsing step after OCR, using patterns/regex to pull out
      specific fields from the raw extracted text block.
    - OpenCV PREPROCESSING before OCR — deskewing (auto-correcting
      rotation) and contrast enhancement — often matters more than which
      OCR engine you use. This is the "clean the input before the model
      sees it" lesson, same spirit as your ONNX/data validation projects,
      applied to images instead of tabular data.
    - Real KYC systems ALSO cross-check extracted data against other
      sources (a live database, sanctions lists) — this project stops at
      extraction + validation, which is the AI/OCR-specific piece.
"""

import cv2
import numpy as np
import pytesseract
import re
import os


# ---------------------------------------------------------------------------
# 1. OpenCV preprocessing — deskew and enhance BEFORE running OCR
# ---------------------------------------------------------------------------

def deskew_image(image):
    """
    Automatically detects and corrects rotation in a scanned document.
    This is a real, standard technique: find the angle of the text lines,
    then rotate the whole image back to horizontal.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    # Normalize into the range (-45, 45] — minAreaRect can return angles
    # near 0 OR 90 for an already-axis-aligned rectangle depending on
    # point ordering; without this normalization, a perfectly straight
    # image can get incorrectly "corrected" by a destructive 90° rotation.
    if angle > 45:
        angle = angle - 90
    elif angle < -45:
        angle = angle + 90

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def enhance_contrast(image):
    """
    Binarizes the image using adaptive thresholding — converts to pure
    black/white based on LOCAL contrast in each region. This turned out
    to work far better than CLAHE (tried first) on genuinely faded text:
    CLAHE didn't sufficiently lift very light gray text, while adaptive
    thresholding correctly separated it from the background. Worth
    knowing: contrast enhancement isn't one universal technique — which
    method works depends on the SPECIFIC kind of degradation.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 15
    )


def preprocess_id_card(image_path):
    image = cv2.imread(image_path)
    rotated, detected_angle = deskew_image(image)
    enhanced = enhance_contrast(rotated)
    return enhanced, detected_angle


# ---------------------------------------------------------------------------
# 2. Extract raw text via Tesseract
# ---------------------------------------------------------------------------

def extract_text(preprocessed_image):
    # --psm 6 = "assume a single uniform block of text". The default mode
    # (psm 3, automatic page segmentation) can misread multi-column
    # layouts like this ID card OUT OF ORDER after rotation — grouping
    # all labels together, then all values together, instead of reading
    # each label:value pair in order. This one config change fixed a
    # real bug found while testing this exact project.
    return pytesseract.image_to_string(preprocessed_image, config="--psm 6")


# ---------------------------------------------------------------------------
# 3. Parse structured fields out of the raw OCR text block
# ---------------------------------------------------------------------------
# This is the KYC-specific step: OCR gives you a blob of text, but a real
# system needs NAMED FIELDS. We use simple pattern matching based on the
# known labels on this ID card format.

def parse_id_fields(raw_text):
    fields = {"name": None, "id_number": None, "dob": None, "address": None}

    name_match = re.search(r"NAME:?\s*([A-Z\s]+?)(?:\n|ID NUMBER|$)", raw_text)
    if name_match:
        fields["name"] = name_match.group(1).strip()

    # [I1] tolerates a genuine, common OCR confusion: Tesseract frequently
    # misreads "ID" as "1D" on slightly rotated/distorted text, since the
    # capital I and digit 1 look nearly identical in many fonts. Found
    # this exact failure while testing the rotated ID card.
    id_match = re.search(r"[I1]D\s*NUMBER:?\s*([A-Z0-9\-]+)", raw_text)
    if id_match:
        fields["id_number"] = id_match.group(1).strip()

    dob_match = re.search(r"DATE OF BIRTH:?\s*([\d]{1,2}[-\s][A-Z]{3}[-\s][\d]{4})", raw_text)
    if dob_match:
        fields["dob"] = dob_match.group(1).strip()

    address_match = re.search(r"ADDRESS:?\s*(.+)", raw_text)
    if address_match:
        fields["address"] = address_match.group(1).strip()

    return fields


# ---------------------------------------------------------------------------
# 4. Ground truth, for checking extraction accuracy
# ---------------------------------------------------------------------------

ground_truth = {
    "applicant_0": {"name": "SARAH JENNIFER MILLER", "id_number": "ID-84729301",
                     "dob": "14-MAR-1988", "address": "482 OAKWOOD DRIVE, SPRINGFIELD"},
    "applicant_1": {"name": "RAJESH KUMAR PATEL", "id_number": "ID-19283746",
                     "dob": "22-JUL-1992", "address": "17 MAPLE STREET, RIVERTON"},
    "applicant_2": {"name": "MARIA ELENA GARCIA", "id_number": "ID-56473829",
                     "dob": "05-NOV-1979", "address": "903 SUNSET BLVD, FAIRVIEW"},
}


# ---------------------------------------------------------------------------
# 5. Run the full pipeline on every test card
# ---------------------------------------------------------------------------

test_files = sorted(os.listdir("id_cards"))
results_summary = []

for filename in test_files:
    applicant_key = filename.split("_")[0] + "_" + filename.split("_")[1]
    truth = ground_truth.get(applicant_key, {})

    preprocessed, detected_angle = preprocess_id_card(f"id_cards/{filename}")
    raw_text = extract_text(preprocessed)
    extracted = parse_id_fields(raw_text)

    fields_correct = sum(
        1 for field in ["name", "id_number", "dob", "address"]
        if extracted.get(field) and extracted[field].strip() == truth.get(field, "").strip()
    )

    print(f"\n--- {filename} (deskew corrected {detected_angle:.1f}°) ---")
    for field in ["name", "id_number", "dob", "address"]:
        match = "OK" if extracted.get(field) == truth.get(field) else "X"
        print(f"  [{match}] {field:<12} extracted={extracted.get(field)!r}")

    results_summary.append((filename, fields_correct))


# ---------------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SUMMARY: fields correctly extracted (out of 4) per card")
print("=" * 70)
for filename, correct in results_summary:
    print(f"  {filename:<35} {correct}/4 fields correct")

avg_accuracy = sum(c for _, c in results_summary) / (len(results_summary) * 4)
print(f"\nOverall field extraction accuracy: {avg_accuracy:.1%}")

print("\nCompare 'clean' vs 'rotated' vs 'noisy' vs 'lowcontrast' results above —")
print("notice which degradation type the OpenCV deskew step successfully")
print("corrects for, and which ones it doesn't help with at all (deskewing")
print("only fixes ROTATION, not noise or contrast — a targeted fix for a")
print("specific problem, not a universal cure).")
