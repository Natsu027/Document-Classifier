import os
import re
import json
import sqlite3
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

from PIL import Image
import numpy as np
import easyocr

import google.generativeai as genai

genai.configure(api_key="AIzaSyBZl3C4IuG2-dL0j_10ibLyaVVW9hiSjDY")

model = genai.GenerativeModel("gemini-pro")


# ----------------- CONFIG -----------------

DB_PATH = "documents.db"
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "txt"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize EasyOCR reader once
reader = easyocr.Reader(['en'], gpu=False)


# ------------- DB SETUP / HELPERS ----------

def init_db():
    """Create the SQLite tables if they do not exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            document_type TEXT NOT NULL,
            raw_text TEXT,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS document_fields (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            field_name TEXT NOT NULL,
            field_value TEXT,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        )
    """)

    conn.commit()
    conn.close()


def save_document(filename: str, doc_type: str, raw_text: str) -> int:
    """Insert a row in documents table and return its ID."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        "INSERT INTO documents (filename, document_type, raw_text, created_at) "
        "VALUES (?, ?, ?, ?)",
        (filename, doc_type, raw_text, created_at)
    )
    doc_id = cur.lastrowid
    conn.commit()
    conn.close()
    return doc_id


def save_fields(doc_id: int, fields: dict):
    """Insert all extracted key fields for a given document."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    for name, value in fields.items():
        if value is None:
            continue
        cur.execute(
            "INSERT INTO document_fields (document_id, field_name, field_value) "
            "VALUES (?, ?, ?)",
            (doc_id, name, value)
        )

    conn.commit()
    conn.close()


def get_all_rows():
    """Return rows for the HTML table (sno, name, type, key_fields, datetime)."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        SELECT id, filename, document_type, created_at
        FROM documents
        ORDER BY id
    """)
    docs = cur.fetchall()

    rows = []
    for (doc_id, filename, doc_type, created_at) in docs:
        cur.execute("""
            SELECT field_name, field_value
            FROM document_fields
            WHERE document_id = ?
        """, (doc_id,))
        fields = {name: value for (name, value) in cur.fetchall()}
        rows.append({
            "id": doc_id,
            "filename": filename,
            "doc_type": doc_type,
            "key_fields": json.dumps(fields),
            "created_at": created_at
        })

    conn.close()
    return rows


# ------------- FILE & OCR HELPERS --------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_upload(file_storage) -> str:
    """
    Extract text from an uploaded file (image or txt) using EasyOCR for images.
    """
    filename = file_storage.filename
    ext = filename.rsplit(".", 1)[1].lower() if "." in filename else ""

    # Image types -> EasyOCR
    if ext in {"png", "jpg", "jpeg", "bmp", "tiff"}:
        image = Image.open(file_storage.stream).convert("RGB")
        img_np = np.array(image)
        result = reader.readtext(img_np)
        text = "\n".join([res[1] for res in result])
        return text

    # Plain text file
    if ext == "txt":
        data = file_storage.read()
        try:
            return data.decode("utf-8", errors="ignore")
        except AttributeError:
            return data

    # Fallback: try reading as text
    data = file_storage.read()
    try:
        return data.decode("utf-8", errors="ignore")
    except AttributeError:
        return data


# ------------- IMPROVED CLASSIFICATION ----------------

def _count_matches(patterns, text):
    """Helper: count how many patterns/keywords appear in text."""
    score = 0
    for p in patterns:
        if isinstance(p, str):
            if p in text:
                score += 1
        else:  # compiled regex
            if p.search(text):
                score += 1
    return score

def classify_document_rule_based(text: str) -> str:
    """Simple keyword-based fallback classifier."""
    t = text.upper()

    if "FORM W-2" in t or "WAGE AND TAX STATEMENT" in t:
        return "W2"

    if "PAY STUB" in t or "PAYSTUB" in t or "PAY STATEMENT" in t or "NET PAY" in t:
        return "PAYSTUB"

    if "DRIVER LICENSE" in t or "DRIVING LICENSE" in t or "DLN" in t or "DL NO" in t:
        return "DRIVING LICENSE"

    if "FLOOD CERTIFICATE" in t or "FLOOD HAZARD" in t or "FLOOD DETERMINATION" in t:
        return "FLOOD CERTIFICATE"

    if "PASSPORT" in t and ("UNITED STATES" in t or "NATIONALITY" in t or "PLACE OF BIRTH" in t):
        return "PASSPORT"

    return "OTHERS"


VALID_DOC_CLASSES = [
    "DRIVING LICENSE",
    "PASSPORT",
    "W2",
    "PAYSTUB",
    "FLOOD CERTIFICATE",
    "OTHERS",
]

def _normalize_gemini_output(raw: str) -> str | None:
    """
    Take arbitrary Gemini text (e.g. 'This is a driver's license.')
    and try to map it to one of the VALID_DOC_CLASSES.
    """
    if not raw:
        return None

    r = raw.upper().strip()

    # exact match
    if r in VALID_DOC_CLASSES:
        return r

    # direct contains, e.g. 'DRIVING LICENSE\n'
    for label in VALID_DOC_CLASSES:
        if label in r:
            return label

    # common synonyms / phrasings
    if "DRIVER" in r and "LICENSE" in r:
        return "DRIVING LICENSE"

    if "PASSPORT" in r:
        return "PASSPORT"

    if "W-2" in r or "W2" in r or "WAGE AND TAX STATEMENT" in r:
        return "W2"

    if "PAY STUB" in r or "PAYSTUB" in r or "PAY STATEMENT" in r:
        return "PAYSTUB"

    if "FLOOD" in r and ("CERTIFICATE" in r or "DETERMINATION" in r or "HAZARD" in r):
        return "FLOOD CERTIFICATE"

    return None


def classify_document(text: str) -> str:
    """
    Try Gemini first; if output is unclear/invalid or API fails,
    fall back to rule-based classifier.
    """
    try:
        prompt = f"""
        You are a document classification assistant.

        Classify the document into ONE of these types:
        - DRIVING LICENSE
        - PASSPORT
        - W2
        - PAYSTUB
        - FLOOD CERTIFICATE
        - OTHERS

        OCR text of the document is below:

        ------------------------
        {text[:3000]}
        ------------------------

        Respond with ONLY the type name, exactly as written above.
        Do not explain.
        """

        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.0, "max_output_tokens": 10}
        )

        raw = response.text if hasattr(response, "text") else str(response)
        norm = _normalize_gemini_output(raw)

        if norm is not None:
            return norm

        # If Gemini answered weirdly → fallback
        print("Gemini unclear output:", raw)
        return classify_document_rule_based(text)

    except Exception as e:
        # Network / quota / auth error → log & fallback
        print("Gemini classification error:", e)
        return classify_document_rule_based(text)



# ------------- GENERIC KV EXTRACTOR -----------

def extract_generic_kv_pairs(text: str) -> dict:
    """
    Generic fallback extraction: any 'Label: Value' style lines.
    Label -> lowercased key, spaces -> underscores.
    """
    kv_fields = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        label, value = line.split(":", 1)
        label = label.strip()
        value = value.strip()
        if not label or not value:
            continue
        key = label.lower()
        key = re.sub(r"\s+", "_", key)          # spaces → _
        key = re.sub(r"[^a-z0-9_]", "", key)    # remove weird chars
        if 2 <= len(key) <= 40:
            if key not in kv_fields:
                kv_fields[key] = value
    return kv_fields

def extract_fields_with_gemini(doc_type: str, text: str) -> dict:
    """
    Use Gemini to extract structured fields from OCR text.
    Returns a Python dict of extracted fields.
    """

    field_schema = {
        "DRIVING LICENSE": ["Name", "DL number", "DOB"],
        "FLOOD CERTIFICATE": ["Borrower name", "Customer No", "Expire date"],
        "W2": ["Employee Name", "EIN", "Year"],
        "PAYSTUB": ["Employee Name", "Employer Name", "Net Pay"],
        "PASSPORT": ["Name", "Passport number", "Country"],
        "OTHERS": []
    }

    required_fields = field_schema.get(doc_type, [])

    if not required_fields:
        return {}

    prompt = f"""
    You are a document information extraction AI.

    Document Type: {doc_type}

    Extract ONLY the following fields:
    {", ".join(required_fields)}

    OCR Text:
    ------------------
    {text[:4000]}
    ------------------

    Rules:
    - Return ONLY valid JSON.
    - If a field is missing, return null.
    - No explanation text.
    - Keys must exactly match field names.

    Example format:
    {{
        "Name": "John Doe",
        "DL number": "D1234567",
        "DOB": "01/01/1990"
    }}
    """

    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.0}
        )

        raw = response.text.strip()

        # Try parsing Gemini JSON output
        json_start = raw.find("{")
        json_end = raw.rfind("}") + 1

        if json_start != -1 and json_end != -1:
            json_str = raw[json_start:json_end]
            extracted = json.loads(json_str)
            return extracted

        print("Gemini field extraction format error:", raw)
        return {}

    except Exception as e:
        print("Gemini field extraction error:", e)
        return {}

# ------------- FIELD EXTRACTORS --------------

def extract_driving_license_fields(text: str) -> dict:
    """
    Tuned using your Arizona sample DL:
    - DLN D08954796
    - DOB 01/01/1974
    - Name line like 'SAMPLE JELANI'
    - Address directly below name
    """
    fields = {}

    # First do DLN / DOB directly
    m = re.search(r'\bDLN\b[\s:]*([A-Z0-9]+)', text, re.IGNORECASE)
    if not m:
        m = re.search(r'(DL\s*NO|DL\s*NUMBER|LICENSE\s*NO)[\s:]+([A-Z0-9\-]+)', text, re.IGNORECASE)
        if m:
            fields["dl_number"] = m.group(2).strip()
    else:
        fields["dl_number"] = m.group(1).strip()

    m = re.search(r'(DOB|DATE OF BIRTH)[\s:]+([0-3]?\d[/-][01]?\d[/-]\d{2,4})',
                  text, re.IGNORECASE)
    if m:
        fields["dob"] = m.group(2).strip()

    # EXP / ISS
    m = re.search(r'\bEXP\b[\s:]+([0-3]?\d[/-][01]?\d[/-]\d{2,4})', text, re.IGNORECASE)
    if m:
        fields["expiry_date"] = m.group(1).strip()
    m = re.search(r'\bISS\b[\s:]+([0-3]?\d[/-][01]?\d[/-]\d{2,4})', text, re.IGNORECASE)
    if m:
        fields["issue_date"] = m.group(1).strip()

    # SEX, HGT, WGT, EYES, HAIR (common on US DLs)
    m = re.search(r'\bSEX\b[\s:]+([A-Za-z])', text, re.IGNORECASE)
    if m:
        fields["sex"] = m.group(1).strip()
    m = re.search(r'\bHGT\b[\s:]+([0-9\'" -]+)', text, re.IGNORECASE)
    if m:
        fields["height"] = m.group(1).strip()
    m = re.search(r'\bWGT\b[\s:]+([0-9 ]+lb)', text, re.IGNORECASE)
    if m:
        fields["weight"] = m.group(1).strip()
    m = re.search(r'\bEYES\b[\s:]+([A-Za-z]+)', text, re.IGNORECASE)
    if m:
        fields["eyes"] = m.group(1).strip()
    m = re.search(r'\bHAIR\b[\s:]+([A-Za-z]+)', text, re.IGNORECASE)
    if m:
        fields["hair"] = m.group(1).strip()

    # Name + address using lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    blacklist = [
        "ARIZONA", "DRIVER LICENSE", "USA", "CLASS", "END", "REST",
        "DLN", "DOB", "EXP", "ISS", "SEX", "HGT", "WGT", "EYES",
        "HAIR", "VETERAN", "DONOR"
    ]
    name_candidate = None
    addr_candidate = None

    for i, line in enumerate(lines):
        u = line.upper()
        if any(b in u for b in blacklist):
            continue
        # must be at least 2 pure alpha words and no digits
        words = re.findall(r"[A-Z]+", u)
        if len(words) >= 2 and not any(ch.isdigit() for ch in u):
            name_candidate = line
            # look at the next line for address (likely contains digits)
            if i + 1 < len(lines):
                next_line = lines[i + 1]
                if any(ch.isdigit() for ch in next_line):
                    addr_candidate = next_line
            break

    if name_candidate:
        fields.setdefault("name", name_candidate.strip())
    if addr_candidate:
        fields.setdefault("address_line1", addr_candidate.strip())

    # Merge generic KV pairs without overwriting
    generic = extract_generic_kv_pairs(text)
    for k, v in generic.items():
        fields.setdefault(k, v)

    return fields


def extract_passport_fields(text: str) -> dict:
    """
    Passport field extractor tuned for US-style passports like your sample:
    - Uses MRZ line (P<...) for name + country
    - Reads nationality / DOB / issue / expiry from label + next line
    - Guesses passport number from 8–9 char alnum near top if needed
    """
    fields: dict = {}

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    upper_lines = [l.upper() for l in lines]
    t_upper = "\n".join(upper_lines)

    # -------- 1. Parse MRZ line (bottom) for name & country --------
    mrz_line = None
    for ul in upper_lines:
        if ul.startswith("P<"):
            mrz_line = ul
            break

    if mrz_line:
        m = re.match(r"P<(?P<country>[A-Z0-9]{3})(?P<names>[A-Z<]+)", mrz_line)
        if m:
            country = m.group("country")
            name_part = m.group("names")
            parts = name_part.split("<<")
            surname_raw = parts[0] if parts else ""
            given_raw = parts[1] if len(parts) > 1 else ""

            surname = surname_raw.replace("<", " ").strip().title()
            given_names = given_raw.replace("<", " ").strip().title()
            full_name = (given_names + " " + surname).strip()

            if surname:
                fields["surname"] = surname
            if given_names:
                fields["given_names"] = given_names
            if full_name:
                fields.setdefault("name", full_name)
            if country:
                fields.setdefault("mrz_country", country)

    # -------- 2. Nationality (label + next line) --------
    for i, ul in enumerate(upper_lines):
        if "NATIONALITY" in ul:
            # Same line first
            m = re.search(r"NATIONALITY.*?([A-Z ]{3,})$", ul)
            nat = None
            if m:
                nat = m.group(1).strip()
            elif i + 1 < len(upper_lines):
                nat = re.sub(r"[^A-Z ]", "", upper_lines[i + 1]).strip()
            if nat:
                fields["nationality"] = nat.title()
            break

    # -------- 3. Passport number --------
    # Try label-based first
    m = re.search(r"(PASSPORT\s*NO\.?|PASSPORT\s*NUMBER)[^\w]*([A-Z0-9]{6,9})",
                  t_upper, re.IGNORECASE)
    if m:
        fields["passport_number"] = m.group(2)
    else:
        # Fallback: look in the upper half for 8–9-char alnum tokens
        candidates = []
        half = max(4, len(upper_lines) // 2)
        for ul in upper_lines[:half]:
            for token in re.findall(r"\b[A-Z0-9]{8,9}\b", ul):
                # Avoid pure letters & obvious MRZ-like snippets
                if not token.isalpha() and "P<" not in token:
                    candidates.append(token)
        if candidates:
            fields.setdefault("passport_number", candidates[0])

    # -------- 4. Dates: DOB / Issue / Expiry (DD MMM YYYY) --------
    date_pattern = r"([0-3]?\d\s+[A-Z]{3}\s+\d{2,4})"

    def find_date_after(label_keywords, key_name):
        for i, ul in enumerate(upper_lines):
            if any(k in ul for k in label_keywords):
                # same line
                m = re.search(date_pattern, ul)
                if m:
                    fields[key_name] = m.group(1).title()
                    return
                # or one of the next few lines
                for j in range(i + 1, min(i + 4, len(upper_lines))):
                    m2 = re.search(date_pattern, upper_lines[j])
                    if m2:
                        fields[key_name] = m2.group(1).title()
                        return

    find_date_after(["DATE OF BIRTH"], "dob")
    find_date_after(["DATE OF ISSUE"], "date_of_issue")
    find_date_after(["DATE OF EXPIRY", "EXPIRATION DATE"], "date_of_expiry")

    # -------- 5. Place of birth --------
    for i, ul in enumerate(upper_lines):
        if "PLACE OF BIRTH" in ul or "BIRTH PLACE" in ul:
            for j in range(i + 1, min(i + 4, len(lines))):
                cand = lines[j].strip()
                if cand:
                    fields["place_of_birth"] = cand
                    break
            break

    # -------- 6. Generic label:value fallback (if any) --------
    generic = extract_generic_kv_pairs(text)
    for k, v in generic.items():
        fields.setdefault(k, v)

    return fields



def extract_w2_fields(text: str) -> dict:
    """
    Extract fields from a W-2 form.
    Improved heuristics so that:
    - employer_name is a real name, not 'ZIP code'
    - employee_first_name and employee_last_name skip label lines
    """
    fields = {}

    # --- Basic numeric fields (same as before) ---

    # EIN
    m = re.search(r'(EIN|EMPLOYER IDENTIFICATION NUMBER|EMPLOYER ID)[\s:]+(\d{2}-\d{7})',
                  text, re.IGNORECASE)
    if m:
        fields["ein"] = m.group(2).strip()

    # Year
    m = re.search(r'FORM\s+W-2[^\d]{0,10}(\d{4})', text, re.IGNORECASE)
    if m:
        fields["year"] = m.group(1).strip()

    # Wages, etc.
    m = re.search(r'WAGES, TIPS, OTHER COMPENSATION[\s:$]*([\d,]+\.\d{2})',
                  text, re.IGNORECASE)
    if m:
        fields["wages_tips_other_comp"] = m.group(1).strip()

    m = re.search(r'FEDERAL INCOME TAX WITHHELD[\s:$]*([\d,]+\.\d{2})',
                  text, re.IGNORECASE)
    if m:
        fields["federal_income_tax_withheld"] = m.group(1).strip()

    # --- Name extraction using line heuristics ---

    lines = [ln.rstrip() for ln in text.splitlines()]

    def is_label_like(s: str) -> bool:
        u = s.upper()
        label_words = [
            "EMPLOYER", "EMPLOYEE", "FIRST", "INITIAL", "LAST",
            "NAME", "ADDRESS", "ZIP", "CODE", "NUMBER",
            "SOCIAL SECURITY", "OMB", "FORM", "W-2"
        ]
        return any(w in u for w in label_words)

    def looks_like_name(s: str) -> bool:
        # must contain letters, not be all caps keywords, not mostly digits
        s = s.strip()
        if not s:
            return False
        if sum(c.isalpha() for c in s) < 2:
            return False
        if is_label_like(s):
            return False
        return True

    employer_name = None
    first_name = None
    last_name = None

    for i, line in enumerate(lines):
        u = line.upper()

        # Employer's name, address, and ZIP code
        if "EMPLOYER'S NAME" in u and employer_name is None:
            # search down a few lines for first "real" name
            for j in range(i + 1, min(i + 8, len(lines))):
                cand = lines[j].strip()
                if looks_like_name(cand):
                    employer_name = cand
                    break

        # Employee's first name and initial
        if "EMPLOYEE'S FIRST NAME" in u and first_name is None:
            for j in range(i + 1, min(i + 6, len(lines))):
                cand = lines[j].strip()
                if looks_like_name(cand):
                    first_name = cand
                    break

        # Last name
        if "LAST NAME" in u and last_name is None:
            for j in range(i + 1, min(i + 6, len(lines))):
                cand = lines[j].strip()
                if looks_like_name(cand):
                    last_name = cand
                    break

    # Fallback: if EasyOCR merged first+last on one line after the first-name label
    if first_name and not last_name:
        parts = first_name.split()
        if len(parts) >= 2:
            first_name = parts[0]
            last_name = parts[-1]

    if employer_name:
        fields["employer_name"] = employer_name
    if first_name:
        fields["employee_first_name"] = first_name
    if last_name:
        fields["employee_last_name"] = last_name
    if first_name or last_name:
        full = f"{first_name or ''} {last_name or ''}".strip()
        if full:
            fields["employee_name"] = full

    # --- Generic label:value fallback (for any extra fields) ---
    generic = extract_generic_kv_pairs(text)
    for k, v in generic.items():
        fields.setdefault(k, v)

    return fields



def extract_paystub_fields(text: str) -> dict:
    fields = {}

    m = re.search(r'EMPLOYEE NAME[\s:]+(.+)', text, re.IGNORECASE)
    if m:
        fields["employee_name"] = m.group(1).strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    employer = None
    for line in lines[:5]:
        if "PAY" not in line.upper():
            employer = line
            break
    if employer:
        fields["employer_name"] = employer

    m = re.search(r'NET PAY[^\d]*([\d,]+\.\d{2})', text, re.IGNORECASE)
    if m:
        fields["net_pay"] = m.group(1).strip()

    m = re.search(r'GROSS PAY[^\d]*([\d,]+\.\d{2})', text, re.IGNORECASE)
    if m:
        fields["gross_pay"] = m.group(1).strip()

    m = re.search(r'PAY PERIOD[\s:]+(.+)', text, re.IGNORECASE)
    if m:
        fields["pay_period"] = m.group(1).strip()

    m = re.search(r'YTD[^\d]*([\d,]+\.\d{2})', text, re.IGNORECASE)
    if m:
        fields["ytd_total"] = m.group(1).strip()

    m = re.search(r'(PAY DATE|CHECK DATE)[\s:]+([0-3]?\d[/-][01]?\d[/-]\d{2,4})',
                  text, re.IGNORECASE)
    if m:
        fields["pay_date"] = m.group(2).strip()

    generic = extract_generic_kv_pairs(text)
    for k, v in generic.items():
        fields.setdefault(k, v)

    return fields


def extract_flood_certificate_fields(text: str) -> dict:
    fields = {}

    m = re.search(r'BORROWER[\s:]+(.+)', text, re.IGNORECASE)
    if m:
        fields["borrower_name"] = m.group(1).strip()

    m = re.search(r'(CUSTOMER\s*NO|CUSTOMER NUMBER)[\s:]+([A-Z0-9\-]+)', text, re.IGNORECASE)
    if m:
        fields["customer_no"] = m.group(2).strip()

    m = re.search(r'(EXPIRY DATE|EXPIRATION DATE|EXPIRE DATE)[\s:]+([0-3]?\d[/-][01]?\d[/-]\d{2,4})',
                  text, re.IGNORECASE)
    if m:
        fields["expire_date"] = m.group(2).strip()

    m = re.search(r'(LOAN NUMBER|LOAN NO)[\s:]+([A-Z0-9\-]+)', text, re.IGNORECASE)
    if m:
        fields["loan_number"] = m.group(2).strip()

    m = re.search(r'(PROPERTY ADDRESS)[\s:]+(.+)', text, re.IGNORECASE)
    if m:
        fields["property_address"] = m.group(2).strip()

    generic = extract_generic_kv_pairs(text)
    for k, v in generic.items():
        fields.setdefault(k, v)

    return fields


def extract_fields(text: str, doc_type: str) -> dict:
    if doc_type == "DRIVING LICENSE":
        return extract_driving_license_fields(text)
    if doc_type == "PASSPORT":
        return extract_passport_fields(text)
    if doc_type == "W2":
        return extract_w2_fields(text)
    if doc_type == "PAYSTUB":
        return extract_paystub_fields(text)
    if doc_type == "FLOOD CERTIFICATE":
        return extract_flood_certificate_fields(text)

    # For OTHERS, at least return generic label:value pairs
    return extract_generic_kv_pairs(text)


# ------------- FLASK ROUTES ------------------

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST' and 'files' in request.files:
        files = request.files.getlist('files')
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)

                # 1. OCR with EasyOCR (from upload stream)
                text = extract_text_from_upload(file)

                # 2. Reset stream and save file to disk (optional)
                file.stream.seek(0)
                save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(save_path)

                # 3. Classify document (Gemini + fallback)
                doc_type = classify_document(text)

                # 4. Extract key fields with Gemini first
                fields = extract_fields_with_gemini(doc_type, text)

                # If Gemini fails or returns empty/invalid, fallback to regex-based extractor
                if not isinstance(fields, dict) or not fields:
                    print("Gemini field extraction failed or empty, falling back to regex extractor")
                    fields = extract_fields(text, doc_type)

                # 5. Save to DB
                doc_id = save_document(filename, doc_type, text)
                save_fields(doc_id, fields)

                # Debug (optional)
                print("Processed:", filename)
                print("Type:", doc_type)
                print("Fields:", json.dumps(fields, indent=2))
                print("--------")

        return redirect(url_for('index'))

    rows = get_all_rows()
    return render_template('index.html', rows=rows)


@app.route('/reset', methods=['POST'])
def reset():
    """Clear all data from the database."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM document_fields")
    cur.execute("DELETE FROM documents")
    conn.commit()
    conn.close()
    return redirect(url_for('index'))


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
