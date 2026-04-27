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
        "all_scores": results,
    }


def main():
    print("Testing document classification...\n")

    for student_folder in INPUT_FOLDER.iterdir():
        if not student_folder.is_dir():
            continue

        print("=" * 70)
        print(f"Student: {student_folder.name}")
        print("=" * 70)

        for file_path in student_folder.iterdir():
            if file_path.suffix.lower() not in [".pdf", ".jpg", ".jpeg", ".png"]:
                continue

            print(f"\nFile: {file_path.name}")

            raw_text = extract_text(file_path)
            result = classify_document(raw_text)

            print(f"Detected Document Type: {result['document_type']}")
            print(f"Score: {result['score']}")
            print(f"Matched Keywords: {result['matched_keywords']}")

            print("\nAll Scores:")
            for doc_type, score_data in result["all_scores"].items():
                print(f"  {doc_type}: {score_data['score']}")

            print("-" * 70)


if __name__ == "__main__":
    main()