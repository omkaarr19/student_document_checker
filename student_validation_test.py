from pathlib import Path
import re
import unicodedata

import fitz
import pytesseract
from PIL import Image
from rapidfuzz import fuzz


# Windows Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


INPUT_FOLDER = Path("input_students")


DOC_DNI = "DNI"
DOC_CERT_UNIV = "Certificado de estudios universitario"
DOC_CONST_MATRICULA = "Constancia de primera matrícula"
DOC_CERT_SECUNDARIA = "Certificado de secundaria"
DOC_RESOLUCION = "Resolución"
DOC_TITULO = "Título universitario"
DOC_OTROS = "Otros"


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


def extract_text_from_image(image_path):
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image, lang="spa+eng")
    return text


def extract_text_from_pdf(pdf_path):
    text_parts = []

    pdf = fitz.open(pdf_path)

    for page_number in range(len(pdf)):
        page = pdf[page_number]

        pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        page_text = pytesseract.image_to_string(image, lang="spa+eng")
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
        "keywords": {
            "dni": 8,
            "documento nacional de identidad": 10,
            "reniec": 6,
            "republica del peru": 3,
            "registro nacional de identificacion": 6,
        }
    },

    DOC_CERT_UNIV: {
        "keywords": {
            "universidad": 5,
            "certificado de estudios": 10,
            "certificado": 4,
            "estudios": 4,
            "escuela universitaria": 5,
            "facultad": 3,
            "asignaturas": 5,
            "creditos": 3,
            "matricula": 2,
            "codigo de matricula": 4,
        }
    },

    DOC_CONST_MATRICULA: {
        "keywords": {
            "constancia de primera matricula": 12,
            "primera matricula": 10,
            "constancia de matricula": 9,
            "matricula": 5,
            "inscripcion": 4,
            "ingresante": 3,
            "periodo academico": 3,
        }
    },

    DOC_CERT_SECUNDARIA: {
        "keywords": {
            "certificado de secundaria": 10,
            "educacion secundaria": 9,
            "secundaria": 7,
            "colegio": 5,
            "institucion educativa": 6,
            "educacion basica regular": 5,
            "ministerio de educacion": 4,
            "ugel": 3,
        }
    },

    DOC_RESOLUCION: {
        "keywords": {
            "resolucion": 10,
            "resuelve": 6,
            "considerando": 4,
            "articulo primero": 5,
            "visto": 3,
            "convalidacion": 4,
        }
    },

    DOC_TITULO: {
        "keywords": {
            "titulo universitario": 10,
            "titulo profesional": 10,
            "titulo": 6,
            "grado academico": 7,
            "bachiller": 5,
            "licenciado": 5,
            "diploma": 4,
            "otorga": 3,
            "confiere": 3,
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
                score += int(weight * 0.6)
                matched_keywords.append(f"fuzzy:{keyword}")

    return score, matched_keywords


def classify_document(raw_text):
    clean_text = normalize_text(raw_text)

    results = {}

    for doc_type, rule in CLASSIFICATION_RULES.items():
        score, matched = calculate_score(clean_text, rule["keywords"])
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

    if best_score < 5:
        best_doc_type = DOC_OTROS

    return {
        "document_type": best_doc_type,
        "score": best_score,
        "matched_keywords": best_matches,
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


def process_student_folder(student_folder):
    print("=" * 80)
    print(f"Student: {student_folder.name}")
    print("=" * 80)

    detected_documents = set()
    file_results = []

    for file_path in student_folder.iterdir():
        if file_path.suffix.lower() not in [".pdf", ".jpg", ".jpeg", ".png"]:
            continue

        print(f"\nReading file: {file_path.name}")

        raw_text = extract_text(file_path)
        result = classify_document(raw_text)

        detected_documents.add(result["document_type"])

        file_results.append({
            "file_name": file_path.name,
            "document_type": result["document_type"],
            "score": result["score"],
            "matched_keywords": result["matched_keywords"],
        })

    student_type = detect_student_type(detected_documents)
    present, missing, extra = validate_student(student_type, detected_documents)

    print("\n" + "-" * 80)
    print("FILE CLASSIFICATION RESULTS")
    print("-" * 80)

    for item in file_results:
        print(f"File: {item['file_name']}")
        print(f"Detected as: {item['document_type']}")
        print(f"Score: {item['score']}")
        print(f"Matched Keywords: {item['matched_keywords']}")
        print("-" * 80)

    print("\nFINAL STUDENT VALIDATION")
    print("-" * 80)
    print(f"Student Type: {student_type}")

    print("\nDetected Documents:")
    if detected_documents:
        for doc in detected_documents:
            print(f"  - {doc}")
    else:
        print("  No documents detected")

    print("\nPresent Required Documents:")
    if present:
        for doc in present:
            print(f"  - {doc}")
    else:
        print("  None")

    print("\nMissing Required Documents:")
    if missing:
        for doc in missing:
            print(f"  - {doc}")
    else:
        print("  None")

    print("\nExtra Documents:")
    if extra:
        for doc in extra:
            print(f"  - {doc}")
    else:
        print("  None")

    print("=" * 80)


def main():
    for student_folder in INPUT_FOLDER.iterdir():
        if student_folder.is_dir():
            process_student_folder(student_folder)


if __name__ == "__main__":
    main()