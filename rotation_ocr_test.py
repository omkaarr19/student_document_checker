from pathlib import Path
import fitz
import pytesseract
from PIL import Image


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


INPUT_FOLDER = Path("input_students")
OUTPUT_FOLDER = Path("output/rotation_debug")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


KEYWORDS_TO_SCORE = [
    "titulo",
    "titulo profesional",
    "titulo universitario",
    "grado",
    "grado academico",
    "bachiller",
    "licenciado",
    "licenciada",
    "universidad",
    "facultad",
    "rector",
    "otorga",
    "confiere",
    "a nombre de la nacion",
    "oficina de grados",
    "grados y titulos",
    "ministerio de educacion",
    "direccion regional",
]


def score_text(text):
    text_lower = text.lower()
    score = 0

    for keyword in KEYWORDS_TO_SCORE:
        if keyword in text_lower:
            score += 10

    # Add small score for readable Spanish-like text
    common_words = [
        "de", "la", "el", "en", "por", "con", "del",
        "universidad", "educacion", "peru"
    ]

    for word in common_words:
        if f" {word} " in f" {text_lower} ":
            score += 1

    return score


def ocr_image_with_rotations(image):
    results = []

    for angle in [0, 90, 180, 270]:
        rotated = image.rotate(angle, expand=True)
        text = pytesseract.image_to_string(rotated, lang="spa+eng")
        score = score_text(text)

        results.append({
            "angle": angle,
            "score": score,
            "text": text,
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results


def render_pdf_first_page(pdf_path):
    pdf = fitz.open(pdf_path)
    page = pdf[0]

    pix = page.get_pixmap(matrix=fitz.Matrix(4.0, 4.0), alpha=False)

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    pdf.close()
    return image


def main():
    print("Testing OCR rotations...\n")

    pdf_files = []

    for student_folder in INPUT_FOLDER.iterdir():
        if not student_folder.is_dir():
            continue

        for file_path in student_folder.iterdir():
            if file_path.suffix.lower() == ".pdf":
                pdf_files.append(file_path)

    if not pdf_files:
        print("No PDF files found.")
        return

    for file_path in pdf_files:
        print("=" * 80)
        print(f"File: {file_path.name}")
        print("=" * 80)

        image = render_pdf_first_page(file_path)
        results = ocr_image_with_rotations(image)

        for result in results:
            print(f"Angle: {result['angle']} | Score: {result['score']}")
            print("Preview:")
            print(result["text"][:500])
            print("-" * 80)

        best = results[0]

        safe_name = file_path.stem.replace("/", "_").replace("\\", "_")
        output_path = OUTPUT_FOLDER / f"{safe_name}_best_angle_{best['angle']}.txt"

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(best["text"])

        print(f"Best angle: {best['angle']}")
        print(f"Best OCR saved to: {output_path}")
        print()


if __name__ == "__main__":
    main()