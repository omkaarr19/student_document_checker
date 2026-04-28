from pathlib import Path
import re
import unicodedata

import cv2
import fitz
import numpy as np
import pandas as pd
import pytesseract

from PIL import Image
from rapidfuzz import fuzz

from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ============================================================
# WINDOWS TESSERACT PATH
# ============================================================

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ============================================================
# PATH CONFIG
# ============================================================

INPUT_FOLDER = Path("input_students")
OUTPUT_FILE = Path("output/student_document_report.xlsx")


# ============================================================
# DOCUMENT CONSTANTS
# ============================================================

DOC_DNI = "DNI"
DOC_CERT_UNIV = "Certificado de estudios universitario"
DOC_CONST_MATRICULA = "Constancia de primera matrícula"
DOC_CERT_SECUNDARIA = "Certificado de secundaria"
DOC_RESOLUCION = "Resolución"
DOC_TITULO = "Título universitario"
DOC_OTROS = "Otros"


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
}


FINAL_REPORT_COLUMNS = [
    "N°",
    "APELLIDOS Y NOMBRES",
    "CONVALIDANTE O CACHIMBO",
    "RESOLUCIÓN",
    "CERTIFICADO DE SECUNDARIA",
    "DNI DOCUMENTO",
    "CERTIFICADO UNIVERSITARIO / TÉCNICO",
    "CONSTANCIA DE PRIMERA MATRÍCULA",
    "TÍTULO UNIVERSITARIO / TÉCNICO",
    "DOCUMENTOS EXTRA",
    "DOCUMENTOS FALTANTES",
    "OBSERVACIÓN",
    "CARPETA COMPLETA",
]


REQUIRED_DOCUMENTS = {
    "CONVALIDANTE": [
        DOC_DNI,
        DOC_CERT_UNIV,
        DOC_CONST_MATRICULA,
    ],
    "CACHIMBO": [
        DOC_DNI,
        DOC_CERT_SECUNDARIA,
    ],
}


# ============================================================
# TEXT CLEANING
# ============================================================

def remove_accents(text):
    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return text


def normalize_text(text):
    if not text:
        return ""

    text = text.lower()
    text = remove_accents(text)

    text = text.replace("n°", "n ")
    text = text.replace("nº", "n ")
    text = text.replace("no.", "n ")
    text = text.replace("nro.", "n ")

    # Keep < because DNI MRZ lines contain patterns like I<PER
    text = re.sub(r"[^a-z0-9ñ\s\-/.<]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# OCR SCORING
# ============================================================

def score_ocr_text(text):
    """
    Scores OCR text to choose the best rotation/preprocessing result.
    """
    if not text:
        return 0

    text_lower = normalize_text(text)

    important_words = [
        # DNI
        "dni",
        "documento nacional de identidad",
        "documento nacional deidentidad",
        "pocumento nacional deidentidad",
        "pocumento nacional de identidad",
        "reniec",
        "registro nacional de identificacion",
        "primer apellido",
        "segundo apellido",
        "prenombres",
        "pre nombres",
        "fecha emision",
        "fecha caducidad",
        "estado civil",
        "ubigeo",
        "i<per",
        "per<<<<",

        # University / technical certificate
        "certificado",
        "certificado de estudios",
        "universidad",
        "instituto",
        "facultad",
        "asignaturas",
        "creditos",
        "matricula",
        "semestre academico",
        "educacion superior tecnologica",

        # Constancia
        "constancia",
        "primera matricula",
        "constancia de matricula",

        # Secondary
        "secundaria",
        "colegio",
        "institucion educativa",
        "educacion basica regular",
        "ministerio de educacion",
        "ugel",

        # Resolution
        "resolucion",
        "resuelve",
        "considerando",
        "convalidacion",
        "convalidar",

        # Title
        "titulo",
        "titulo profesional",
        "titulo universitario",
        "grado academico",
        "rector",
        "consejo universitario",
        "consejo de facultad",
        "conferido",
        "otorga",
        "confiere",
        "diploma",
        "a nombre de la nacion",
    ]

    score = 0

    for word in important_words:
        if word in text_lower:
            score += 10

    common_words = [
        "de",
        "la",
        "el",
        "en",
        "por",
        "con",
        "del",
        "para",
        "universidad",
        "educacion",
        "peru",
    ]

    for word in common_words:
        if f" {word} " in f" {text_lower} ":
            score += 1

    return score


# ============================================================
# IMAGE OCR
# ============================================================

def preprocess_image_versions_for_ocr(pil_image):
    """
    Creates multiple image versions.
    This helps with DNI scans and low-quality photos.
    """
    rgb_image = pil_image.convert("RGB")
    cv_image = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)

    versions = []

    versions.append(("original", rgb_image))

    upscaled = cv2.resize(
        cv_image,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC,
    )
    upscaled_rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    versions.append(("upscaled", Image.fromarray(upscaled_rgb)))

    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    versions.append(("gray_upscaled", Image.fromarray(gray)))

    threshold = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    versions.append(("threshold", Image.fromarray(threshold)))

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ])

    sharpened = cv2.filter2D(upscaled, -1, kernel)
    sharpened_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
    versions.append(("sharpened", Image.fromarray(sharpened_rgb)))

    return versions


def ocr_image_best_preprocessing(image):
    """
    Runs OCR using multiple preprocessing versions, rotations, and PSM modes.
    Returns the best OCR text.
    """
    results = []

    configs = [
        "--psm 6",
        "--psm 11",
        "--psm 12",
    ]

    versions = preprocess_image_versions_for_ocr(image)

    for version_name, version_image in versions:
        for angle in [0, 90, 180, 270]:
            rotated = version_image.rotate(angle, expand=True)

            for config in configs:
                try:
                    text = pytesseract.image_to_string(
                        rotated,
                        lang="spa+eng",
                        config=config,
                    )
                except Exception:
                    text = ""

                score = score_ocr_text(text)

                results.append({
                    "version": version_name,
                    "angle": angle,
                    "config": config,
                    "score": score,
                    "text": text,
                })

    results = sorted(results, key=lambda item: item["score"], reverse=True)

    if not results:
        return ""

    return results[0]["text"]


def extract_text_from_image(image_path):
    try:
        with Image.open(image_path) as image:
            return ocr_image_best_preprocessing(image)
    except Exception as e:
        print(f"[ERROR] Could not OCR image {image_path.name}: {e}")
        return ""


# ============================================================
# PDF OCR
# ============================================================

def ocr_pdf_page_best_rotation(image):
    """
    For PDF pages, rotation is usually the main issue.
    This tests 0, 90, 180, and 270 degrees.
    """
    results = []

    for angle in [0, 90, 180, 270]:
        rotated = image.rotate(angle, expand=True)

        try:
            text = pytesseract.image_to_string(rotated, lang="spa+eng")
        except Exception:
            text = ""

        score = score_ocr_text(text)

        results.append({
            "angle": angle,
            "score": score,
            "text": text,
        })

    results = sorted(results, key=lambda item: item["score"], reverse=True)

    if not results:
        return ""

    return results[0]["text"]


def extract_native_text_from_pdf(pdf_path):
    """
    Extracts selectable/native PDF text.
    Useful when PDF already contains text.
    """
    text_parts = []

    try:
        pdf = fitz.open(pdf_path)

        for page in pdf:
            page_text = page.get_text("text")
            if page_text:
                text_parts.append(page_text)

        pdf.close()

    except Exception as e:
        print(f"[ERROR] Native PDF extraction failed for {pdf_path.name}: {e}")

    return "\n".join(text_parts)


def extract_ocr_text_from_pdf(pdf_path):
    """
    OCRs every PDF page using high zoom and rotation detection.
    """
    text_parts = []

    try:
        pdf = fitz.open(pdf_path)

        for page_number in range(len(pdf)):
            page = pdf[page_number]

            pix = page.get_pixmap(
                matrix=fitz.Matrix(4.0, 4.0),
                alpha=False,
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples,
            )

            page_text = ocr_pdf_page_best_rotation(image)
            text_parts.append(page_text)

        pdf.close()

    except Exception as e:
        print(f"[ERROR] PDF OCR failed for {pdf_path.name}: {e}")

    return "\n".join(text_parts)


def extract_text_from_pdf(pdf_path):
    """
    Combines native PDF text + OCR text.
    This helps for mixed PDFs and scanned PDFs.
    """
    native_text = extract_native_text_from_pdf(pdf_path)
    ocr_text = extract_ocr_text_from_pdf(pdf_path)

    return f"{native_text}\n{ocr_text}".strip()


def extract_text(file_path):
    extension = file_path.suffix.lower()

    if extension in [".jpg", ".jpeg", ".png"]:
        return extract_text_from_image(file_path)

    if extension == ".pdf":
        return extract_text_from_pdf(file_path)

    return ""


# ============================================================
# DOCUMENT CLASSIFICATION RULES
# ============================================================

CLASSIFICATION_RULES = {
    DOC_DNI: {
        "min_score": 8,
        "required_any": [
            "dni",
            "documento nacional de identidad",
            "documento nacional deidentidad",
            "pocumento nacional deidentidad",
            "pocumento nacional de identidad",
            "reniec",
            "primer apellido",
            "segundo apellido",
            "prenombres",
            "pre nombres",
            "i<per",
        ],
        "keywords": {
            "dni": 10,
            "documento nacional de identidad": 18,
            "documento nacional deidentidad": 18,
            "pocumento nacional deidentidad": 16,
            "pocumento nacional de identidad": 16,
            "reniec": 10,
            "republica del peru": 5,
            "registro nacional de identificacion": 10,
            "primer apellido": 8,
            "segundo apellido": 8,
            "prenombres": 8,
            "pre nombres": 8,
            "fecha de nacimiento": 5,
            "fecha emision": 5,
            "fecha caducidad": 5,
            "estado civil": 5,
            "ubigeo": 5,
            "i<per": 12,
            "per<<<<": 8,
        },
    },

    DOC_CERT_UNIV: {
        "min_score": 10,
        "required_any": [
            "certificado de estudios",
            "certificado tecnico",
            "record academico",
            "historial academico",
            "asignaturas",
            "creditos",
            "semestre academico",
            "educacion superior tecnologica",
            "instituto",
        ],
        "keywords": {
            "certificado de estudios": 15,
            "certificado tecnico": 12,
            "record academico": 12,
            "historial academico": 12,
            "estudios universitarios": 10,
            "educacion superior tecnologica": 10,
            "instituto": 6,
            "asignaturas": 8,
            "creditos": 6,
            "codigo de matricula": 5,
            "escuela universitaria": 5,
            "facultad": 2,
            "universidad": 2,
            "semestre academico": 4,
            "plan de estudios": 4,
        },
    },

    DOC_CONST_MATRICULA: {
        "min_score": 8,
        "required_any": [
            "constancia de primera matricula",
            "primera matricula",
            "constancia de matricula",
        ],
        "keywords": {
            "constancia de primera matricula": 18,
            "primera matricula": 14,
            "constancia de matricula": 12,
            "matricula": 5,
            "inscripcion": 4,
            "ingresante": 3,
            "periodo academico": 3,
            "fecha de matricula": 4,
        },
    },

    DOC_CERT_SECUNDARIA: {
        "min_score": 8,
        "required_any": [
            "secundaria",
            "educacion secundaria",
            "certificado de secundaria",
            "institucion educativa",
            "colegio",
        ],
        "keywords": {
            "certificado de secundaria": 15,
            "educacion secundaria": 12,
            "secundaria": 10,
            "colegio": 7,
            "institucion educativa": 8,
            "educacion basica regular": 7,
            "ministerio de educacion": 5,
            "ugel": 4,
            "quinto grado": 4,
        },
    },

    DOC_RESOLUCION: {
        "min_score": 8,
        "required_any": [
            "resolucion",
            "resuelve",
        ],
        "keywords": {
            "resolucion": 15,
            "resuelve": 8,
            "considerando": 5,
            "articulo primero": 6,
            "visto": 4,
            "convalidacion": 5,
            "convalidar": 5,
        },
    },

    DOC_TITULO: {
        "min_score": 8,
        "required_any": [
            "titulo",
            "titulo profesional",
            "titulo universitario",
            "grado academico",
            "a nombre de la nacion",
            "otorga",
            "confiere",
            "conferido",
            "diploma",
            "rector",
            "consejo universitario",
            "consejo de facultad",
        ],
        "keywords": {
            "titulo universitario": 18,
            "titulo profesional": 18,
            "titulo": 10,
            "grado academico": 12,
            "a nombre de la nacion": 12,
            "rector": 8,
            "el rector": 8,
            "rector de la universidad": 10,
            "consejo universitario": 8,
            "consejo de facultad": 8,
            "conferido": 10,
            "otorga": 8,
            "confiere": 8,
            "diploma": 8,
            "bachiller": 6,
            "licenciado": 6,
            "licenciada": 6,
            "facultad": 2,
            "universidad": 2,
        },
    },
}


# ============================================================
# CLASSIFICATION ENGINE
# ============================================================

def calculate_score(text, keywords):
    score = 0
    matched_keywords = []

    for keyword, weight in keywords.items():
        if keyword in text:
            score += weight
            matched_keywords.append(keyword)
        else:
            similarity = fuzz.partial_ratio(keyword, text)
            if similarity >= 90:
                fuzzy_score = max(1, int(weight * 0.6))
                score += fuzzy_score
                matched_keywords.append(f"fuzzy:{keyword}")

    return score, matched_keywords


def classify_document(raw_text):
    clean_text = normalize_text(raw_text)

    if not clean_text:
        return {
            "document_type": DOC_OTROS,
            "score": 0,
            "matched_keywords": [],
            "all_scores": {},
        }

    results = {}

    for doc_type, rule in CLASSIFICATION_RULES.items():
        score, matched = calculate_score(clean_text, rule["keywords"])

        required_any = rule.get("required_any", [])
        min_score = rule.get("min_score", 5)

        has_required_keyword = False

        for required_word in required_any:
            if required_word in clean_text:
                has_required_keyword = True
                break

            similarity = fuzz.partial_ratio(required_word, clean_text)
            if similarity >= 90:
                has_required_keyword = True
                break

        if not has_required_keyword:
            score = 0
            matched = []

        if score < min_score:
            score = 0
            matched = []

        results[doc_type] = {
            "score": score,
            "matched": matched,
        }

    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1]["score"],
        reverse=True,
    )

    best_doc_type = sorted_results[0][0]
    best_score = sorted_results[0][1]["score"]
    best_matches = sorted_results[0][1]["matched"]

    if best_score <= 0:
        best_doc_type = DOC_OTROS
        best_matches = []

    return {
        "document_type": best_doc_type,
        "score": best_score,
        "matched_keywords": best_matches,
        "all_scores": results,
    }


# ============================================================
# STUDENT TYPE + VALIDATION LOGIC
# ============================================================

def detect_student_type(detected_documents):
    university_documents = {
        DOC_CERT_UNIV,
        DOC_CONST_MATRICULA,
    }

    if detected_documents.intersection(university_documents):
        return "CONVALIDANTE"

    if DOC_CERT_SECUNDARIA in detected_documents:
        return "CACHIMBO"

    return "INDETERMINADO"


def get_status_for_final_report(doc_type, student_type, detected_documents):
    """
    Returns Present / Missing / NA for the final report.
    """
    if doc_type in detected_documents:
        return "Present"

    if student_type == "CONVALIDANTE":
        required = {
            DOC_DNI,
            DOC_CERT_UNIV,
            DOC_CONST_MATRICULA,
        }

        if doc_type in required:
            return "Missing"

        return "NA"

    if student_type == "CACHIMBO":
        required = {
            DOC_DNI,
            DOC_CERT_SECUNDARIA,
        }

        if doc_type in required:
            return "Missing"

        return "NA"

    if student_type == "INDETERMINADO":
        if doc_type == DOC_DNI:
            return "Missing"

        return "NA"

    return "NA"


def get_extra_documents_for_final_report(student_type, detected_documents):
    """
    DNI is never treated as an extra document.
    """
    if student_type == "CONVALIDANTE":
        required = {
            DOC_DNI,
            DOC_CERT_UNIV,
            DOC_CONST_MATRICULA,
        }

    elif student_type == "CACHIMBO":
        required = {
            DOC_DNI,
            DOC_CERT_SECUNDARIA,
        }

    else:
        required = {
            DOC_DNI,
        }

    extras = []

    for document in detected_documents:
        if document == DOC_DNI:
            continue

        if document == DOC_OTROS:
            extras.append(document)

        elif document not in required:
            extras.append(document)

    return sorted(extras)


def get_missing_documents_for_final_report(student_type, detected_documents):
    if student_type == "CONVALIDANTE":
        required = [
            DOC_DNI,
            DOC_CERT_UNIV,
            DOC_CONST_MATRICULA,
        ]

    elif student_type == "CACHIMBO":
        required = [
            DOC_DNI,
            DOC_CERT_SECUNDARIA,
        ]

    else:
        if DOC_DNI in detected_documents:
            return [
                "Falta certificado para definir tipo de estudiante"
            ]

        return [
            "No se pudo detectar tipo de estudiante"
        ]

    missing = []

    for document in required:
        if document not in detected_documents:
            missing.append(document)

    return missing


def get_observation_for_final_report(student_type, missing_documents, detected_documents):
    if student_type == "INDETERMINADO":
        if DOC_DNI in detected_documents:
            return "Se detectó DNI, pero falta certificado para definir si es CACHIMBO o CONVALIDANTE"

        return "No se pudo detectar el tipo de estudiante; requiere revisión manual"

    if missing_documents:
        return "Faltan documentos obligatorios"

    return "Carpeta completa"


def is_folder_complete(student_type, missing_documents):
    if student_type == "INDETERMINADO":
        return "No"

    if missing_documents:
        return "No"

    return "Yes"


# ============================================================
# STUDENT FOLDER PROCESSING
# ============================================================

def process_student_folder(student_folder):
    detected_documents = set()
    file_results = []

    files = [
        file_path for file_path in student_folder.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    for file_path in files:
        print(f"Reading: {student_folder.name} -> {file_path.name}")

        raw_text = extract_text(file_path)
        result = classify_document(raw_text)

        detected_documents.add(result["document_type"])

        file_results.append({
            "student_name": student_folder.name,
            "file_name": file_path.name,
            "document_type": result["document_type"],
            "score": result["score"],
            "matched_keywords": ", ".join(result["matched_keywords"]),
            "ocr_text_length": len(raw_text),
        })

    student_type = detect_student_type(detected_documents)

    missing_documents = get_missing_documents_for_final_report(
        student_type,
        detected_documents,
    )

    extra_documents = get_extra_documents_for_final_report(
        student_type,
        detected_documents,
    )

    observation = get_observation_for_final_report(
        student_type,
        missing_documents,
        detected_documents,
    )

    folder_complete = is_folder_complete(
        student_type,
        missing_documents,
    )

    if student_type == "INDETERMINADO":
        final_student_type = "REVISIÓN MANUAL"
    else:
        final_student_type = student_type

    report_row = {
        "APELLIDOS Y NOMBRES": student_folder.name,
        "CONVALIDANTE O CACHIMBO": final_student_type,
        "RESOLUCIÓN": get_status_for_final_report(
            DOC_RESOLUCION,
            student_type,
            detected_documents,
        ),
        "CERTIFICADO DE SECUNDARIA": get_status_for_final_report(
            DOC_CERT_SECUNDARIA,
            student_type,
            detected_documents,
        ),
        "DNI DOCUMENTO": get_status_for_final_report(
            DOC_DNI,
            student_type,
            detected_documents,
        ),
        "CERTIFICADO UNIVERSITARIO / TÉCNICO": get_status_for_final_report(
            DOC_CERT_UNIV,
            student_type,
            detected_documents,
        ),
        "CONSTANCIA DE PRIMERA MATRÍCULA": get_status_for_final_report(
            DOC_CONST_MATRICULA,
            student_type,
            detected_documents,
        ),
        "TÍTULO UNIVERSITARIO / TÉCNICO": get_status_for_final_report(
            DOC_TITULO,
            student_type,
            detected_documents,
        ),
        "DOCUMENTOS EXTRA": ", ".join(extra_documents),
        "DOCUMENTOS FALTANTES": ", ".join(missing_documents),
        "OBSERVACIÓN": observation,
        "CARPETA COMPLETA": folder_complete,
    }

    return report_row, file_results


# ============================================================
# EXCEL STYLING
# ============================================================

def style_excel(writer):
    workbook = writer.book

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    report_header_fill = PatternFill(
        start_color="FFD966",
        end_color="FFD966",
        fill_type="solid",
    )

    debug_header_fill = PatternFill(
        start_color="1F4E78",
        end_color="1F4E78",
        fill_type="solid",
    )

    present_fill = PatternFill(
        start_color="C6EFCE",
        end_color="C6EFCE",
        fill_type="solid",
    )

    missing_fill = PatternFill(
        start_color="FFC7CE",
        end_color="FFC7CE",
        fill_type="solid",
    )

    na_fill = PatternFill(
        start_color="E7E6E6",
        end_color="E7E6E6",
        fill_type="solid",
    )

    complete_fill = PatternFill(
        start_color="C6EFCE",
        end_color="C6EFCE",
        fill_type="solid",
    )

    incomplete_fill = PatternFill(
        start_color="FFC7CE",
        end_color="FFC7CE",
        fill_type="solid",
    )

    for sheet_name in writer.sheets:
        worksheet = writer.sheets[sheet_name]

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        if sheet_name == "Reporte":
            header_fill = report_header_fill
            header_font_color = "000000"
        else:
            header_fill = debug_header_fill
            header_font_color = "FFFFFF"

        for cell in worksheet[1]:
            cell.font = Font(bold=True, color=header_font_color)
            cell.fill = header_fill
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
            cell.border = thin_border

        for row in worksheet.iter_rows():
            for cell in row:
                cell.border = thin_border
                cell.alignment = Alignment(
                    vertical="center",
                    wrap_text=True,
                )

                if sheet_name == "Reporte" and cell.row > 1:
                    value = str(cell.value).strip() if cell.value is not None else ""

                    if value == "Present":
                        cell.fill = present_fill
                    elif value == "Missing":
                        cell.fill = missing_fill
                    elif value == "NA":
                        cell.fill = na_fill
                    elif value == "Yes":
                        cell.fill = complete_fill
                    elif value == "No":
                        cell.fill = incomplete_fill

        for column_cells in worksheet.columns:
            max_length = 0
            column_letter = column_cells[0].column_letter

            for cell in column_cells:
                value = str(cell.value) if cell.value is not None else ""
                max_length = max(max_length, len(value))

            if sheet_name == "Reporte":
                if column_letter == "A":
                    width = 6
                elif column_letter == "B":
                    width = 38
                elif column_letter in ["J", "K", "L"]:
                    width = 45
                else:
                    width = min(max_length + 3, 32)
            else:
                width = min(max_length + 3, 60)

            worksheet.column_dimensions[column_letter].width = width

        worksheet.row_dimensions[1].height = 40


# ============================================================
# EXCEL REPORT GENERATION
# ============================================================

def generate_excel_report():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not INPUT_FOLDER.exists():
        print(f"Input folder not found: {INPUT_FOLDER.resolve()}")
        return

    report_rows = []
    debug_rows = []

    student_folders = [
        folder for folder in INPUT_FOLDER.iterdir()
        if folder.is_dir()
    ]

    if not student_folders:
        print("No student folders found inside input_students.")
        return

    for student_folder in student_folders:
        report_row, file_results = process_student_folder(student_folder)
        report_rows.append(report_row)
        debug_rows.extend(file_results)

    report_df = pd.DataFrame(report_rows)

    report_df.insert(0, "N°", range(1, len(report_df) + 1))
    report_df = report_df[FINAL_REPORT_COLUMNS]

    debug_df = pd.DataFrame(debug_rows)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        report_df.to_excel(writer, index=False, sheet_name="Reporte")
        debug_df.to_excel(writer, index=False, sheet_name="Debug OCR")

        style_excel(writer)

    print("\nExcel report generated successfully:")
    print(OUTPUT_FILE.resolve())


if __name__ == "__main__":
    generate_excel_report()