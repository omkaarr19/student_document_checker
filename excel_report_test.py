from pathlib import Path
import re
import unicodedata
import cv2
import numpy as np

import fitz
import pandas as pd

import pytesseract
from PIL import Image
from rapidfuzz import fuzz

from openpyxl.styles import Font, PatternFill, Alignment

        
# Windows Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


INPUT_FOLDER = Path("input_students")
OUTPUT_FILE = Path("output/student_document_report.xlsx")


DOC_DNI = "DNI"
DOC_CERT_UNIV = "Certificado de estudios universitario"
DOC_CONST_MATRICULA = "Constancia de primera matrícula"
DOC_CERT_SECUNDARIA = "Certificado de secundaria"
DOC_RESOLUCION = "Resolución"
DOC_TITULO = "Título universitario"
DOC_OTROS = "Otros"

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


REPORT_COLUMN_MAP = {
    DOC_DNI: "DNI",
    DOC_CERT_UNIV: "Certificado Universitario",
    DOC_CONST_MATRICULA: "Constancia Matrícula",
    DOC_CERT_SECUNDARIA: "Certificado Secundaria",
}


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

    text = re.sub(r"[^a-z0-9ñ\s\-/.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

def preprocess_image_versions_for_ocr(pil_image):
    """
    Creates multiple image versions to improve OCR.
    Useful for DNI images and low-quality scans.
    """
    rgb_image = pil_image.convert("RGB")
    cv_image = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)

    versions = []

    # Original
    versions.append(("original", rgb_image))

    # Upscaled
    upscaled = cv2.resize(
        cv_image,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )
    upscaled_rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    versions.append(("upscaled", Image.fromarray(upscaled_rgb)))

    # Grayscale upscaled
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    versions.append(("gray_upscaled", Image.fromarray(gray)))

    # Threshold version - this worked best for your DNI
    threshold = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    versions.append(("threshold", Image.fromarray(threshold)))

    # Sharpened version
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
    Runs OCR using several preprocessing versions, rotations, and PSM modes.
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
                text = pytesseract.image_to_string(
                    rotated,
                    lang="spa+eng",
                    config=config
                )

                score = score_ocr_text(text)

                results.append({
                    "version": version_name,
                    "angle": angle,
                    "config": config,
                    "score": score,
                    "text": text,
                })

    results = sorted(results, key=lambda item: item["score"], reverse=True)

    return results[0]["text"]


def extract_text_from_image(image_path):
    """
    Extracts text from image using preprocessing + rotation-aware OCR.
    This improves DNI detection.
    """
    image = Image.open(image_path)
    return ocr_image_best_preprocessing(image)


def score_ocr_text(text):
    """
    Gives a score to OCR text.
    Higher score means the OCR result is more readable/useful.
    """
    if not text:
        return 0

    text_lower = normalize_text(text)

    important_words = [
        "dni",
        "documento nacional de identidad",
        "certificado",
        "certificado de estudios",
        "universidad",
        "facultad",
        "asignaturas",
        "creditos",
        "matricula",
        "constancia",
        "primera matricula",
        "secundaria",
        "colegio",
        "institucion educativa",
        "resolucion",
        "resuelve",
        "considerando",
        "convalidacion",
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
        "documento nacional deidentidad",
        "pocumento nacional deidentidad",
        "pocumento nacional de identidad",
        "primer apellido",
        "segundo apellido",
        "prenombres",
        "pre nombres",
        "fecha emision",
        "fecha caducidad",
        "ubigeo",
        "i<per",
        "per<<<<",
    ]

    score = 0

    for word in important_words:
        if word in text_lower:
            score += 10

    common_words = [
        "de", "la", "el", "en", "por", "con", "del",
        "para", "universidad", "educacion", "peru"
    ]

    for word in common_words:
        if f" {word} " in f" {text_lower} ":
            score += 1

    return score


def ocr_image_best_rotation(image):
    """
    Runs OCR on 0, 90, 180, and 270 degrees.
    Returns the text from the best rotation.
    """
    rotation_results = []

    for angle in [0, 90, 180, 270]:
        rotated = image.rotate(angle, expand=True)
        text = pytesseract.image_to_string(rotated, lang="spa+eng")
        score = score_ocr_text(text)

        rotation_results.append({
            "angle": angle,
            "score": score,
            "text": text,
        })

    rotation_results = sorted(
        rotation_results,
        key=lambda item: item["score"],
        reverse=True
    )

    best_result = rotation_results[0]

    return best_result["text"]


def extract_text_from_pdf(pdf_path):
    """
    Extracts text from PDF using OCR with automatic rotation correction.
    This works better for scanned PDFs that are sideways or upside down.
    """
    text_parts = []

    pdf = fitz.open(pdf_path)

    for page_number in range(len(pdf)):
        page = pdf[page_number]

        # Higher zoom improves OCR quality
        pix = page.get_pixmap(matrix=fitz.Matrix(4.0, 4.0), alpha=False)

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        page_text = ocr_image_best_rotation(image)
        text_parts.append(page_text)

    pdf.close()

    return "\n".join(text_parts)


def extract_text(file_path):
    extension = file_path.suffix.lower()

    if extension in [".jpg", ".jpeg", ".png"]:
        return extract_text_from_image(file_path)

    if extension == ".pdf":
        return extract_text_from_pdf(file_path)

    return ""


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
        }
    },

    DOC_CERT_UNIV: {
        "min_score": 10,
        "required_any": [
            "certificado de estudios",
            "record academico",
            "historial academico",
            "asignaturas",
            "creditos",
        ],
        "keywords": {
            "certificado de estudios": 15,
            "record academico": 12,
            "historial academico": 12,
            "estudios universitarios": 10,
            "asignaturas": 8,
            "creditos": 6,
            "codigo de matricula": 5,
            "escuela universitaria": 5,
            "facultad": 2,
            "universidad": 2,
            "semestre academico": 4,
            "plan de estudios": 4,
        }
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
        }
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
        }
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
        }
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
        }
    },
}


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
        reverse=True
    )

    best_doc_type = sorted_results[0][0]
    best_score = sorted_results[0][1]["score"]
    best_matches = sorted_results[0][1]["matched"]

    if best_score <= 0:
        best_doc_type = DOC_OTROS

    return {
        "document_type": best_doc_type,
        "score": best_score,
        "matched_keywords": best_matches,
        "all_scores": results,
    }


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


def validate_student(student_type, detected_documents):
    required = REQUIRED_DOCUMENTS.get(student_type, [])

    present = []
    missing = []
    extra = []

    # If student type is unknown, do not treat DNI as extra.
    # DNI is valid, but DNI alone cannot decide CACHIMBO or CONVALIDANTE.
    if student_type == "INDETERMINADO":
        for document in detected_documents:
            if document == DOC_DNI:
                present.append(document)
            elif document == DOC_OTROS:
                extra.append(document)
            else:
                extra.append(document)

        return present, missing, extra

    for document in required:
        if document in detected_documents:
            present.append(document)
        else:
            missing.append(document)

    for document in detected_documents:
        if document == DOC_OTROS:
            extra.append(document)
        elif document not in required:
            extra.append(document)

    return present, missing, extra


def get_status_for_final_report(doc_type, student_type, detected_documents):
    if doc_type in detected_documents:
        return "Present"

    if student_type == "CONVALIDANTE":
        required = [
            DOC_DNI,
            DOC_CERT_UNIV,
            DOC_CONST_MATRICULA,
        ]

        if doc_type in required:
            return "Missing"

        return "NA"

    if student_type == "CACHIMBO":
        required = [
            DOC_DNI,
            DOC_CERT_SECUNDARIA,
        ]

        if doc_type in required:
            return "Missing"

        return "NA"

    if student_type == "INDETERMINADO":
        if doc_type == DOC_DNI:
            return "Missing"

        return "NA"

    return "NA"


def get_document_status(doc_type, student_type, detected_documents):
    required = REQUIRED_DOCUMENTS.get(student_type, [])

    if student_type == "INDETERMINADO":
        if doc_type in detected_documents:
            return "Present"
        return "N/A"

    if doc_type not in required:
        return "N/A"

    if doc_type in detected_documents:
        return "Present"

    return "Missing"


def get_extra_documents_for_final_report(student_type, detected_documents):
    extras = []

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

    for document in detected_documents:
        if document == DOC_OTROS:
            extras.append(document)
        elif document not in required:
            extras.append(document)

    extras = [doc for doc in extras if doc != DOC_DNI]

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

def is_folder_complete(student_type, missing_documents):
    if student_type == "INDETERMINADO":
        return "No"

    if missing_documents:
        return "No"

    return "Yes"




def process_student_folder(student_folder):
    detected_documents = set()
    file_results = []

    for file_path in student_folder.iterdir():
        if file_path.suffix.lower() not in [".pdf", ".jpg", ".jpeg", ".png"]:
            continue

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
    present, missing, extra = validate_student(student_type, detected_documents)

    if student_type == "INDETERMINADO":
        if DOC_DNI in detected_documents:
            missing_text = "Revisión manual: solo se detectó DNI; falta certificado para definir tipo de estudiante"
        else:
            missing_text = "Revisión manual: no se pudo detectar tipo de estudiante"
    else:
        missing_text = ", ".join(missing)

        missing_documents = get_missing_documents_for_final_report(
        student_type,
        detected_documents
    )

    extra_documents = get_extra_documents_for_final_report(
        student_type,
        detected_documents
    )

    observation = get_observation_for_final_report(
        student_type,
        missing_documents,
        detected_documents
    )

    folder_complete = is_folder_complete(
        student_type,
        missing_documents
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
            detected_documents
        ),
        "CERTIFICADO DE SECUNDARIA": get_status_for_final_report(
            DOC_CERT_SECUNDARIA,
            student_type,
            detected_documents
        ),
        "DNI DOCUMENTO": get_status_for_final_report(
            DOC_DNI,
            student_type,
            detected_documents
        ),
        "CERTIFICADO UNIVERSITARIO / TÉCNICO": get_status_for_final_report(
            DOC_CERT_UNIV,
            student_type,
            detected_documents
        ),
        "CONSTANCIA DE PRIMERA MATRÍCULA": get_status_for_final_report(
            DOC_CONST_MATRICULA,
            student_type,
            detected_documents
        ),
        "TÍTULO UNIVERSITARIO / TÉCNICO": get_status_for_final_report(
            DOC_TITULO,
            student_type,
            detected_documents
        ),
        "DOCUMENTOS EXTRA": ", ".join(extra_documents),
        "DOCUMENTOS FALTANTES": ", ".join(missing_documents),
        "OBSERVACIÓN": observation,
        "CARPETA COMPLETA": folder_complete,
    }

    return report_row, file_results


def style_excel(writer):
    workbook = writer.book

    for sheet_name in writer.sheets:
        worksheet = writer.sheets[sheet_name]

        worksheet.freeze_panes = "A2"

        header_fill = PatternFill(
            start_color="1F4E78",
            end_color="1F4E78",
            fill_type="solid"
        )

        for cell in worksheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        for column_cells in worksheet.columns:
            max_length = 0
            column_letter = column_cells[0].column_letter

            for cell in column_cells:
                value = str(cell.value) if cell.value is not None else ""
                max_length = max(max_length, len(value))

            worksheet.column_dimensions[column_letter].width = min(max_length + 2, 60)


def generate_excel_report():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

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