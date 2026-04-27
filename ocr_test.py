from pathlib import Path
import fitz
import pytesseract
from PIL import Image


# Tesseract path for your Windows system
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


INPUT_FOLDER = Path("input_students")


def extract_text_from_image(image_path: Path) -> str:
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image, lang="spa+eng")
    return text


def extract_text_from_pdf(pdf_path: Path) -> str:
    text_parts = []

    pdf = fitz.open(pdf_path)

    for page_number in range(len(pdf)):
        page = pdf[page_number]

        # Render PDF page as image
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


def extract_text(file_path: Path) -> str:
    extension = file_path.suffix.lower()

    if extension in [".jpg", ".jpeg", ".png"]:
        return extract_text_from_image(file_path)

    if extension == ".pdf":
        return extract_text_from_pdf(file_path)

    return ""


def main():
    print("Searching student folders...\n")

    for student_folder in INPUT_FOLDER.iterdir():
        if not student_folder.is_dir():
            continue

        print("=" * 70)
        print(f"Student folder: {student_folder.name}")
        print("=" * 70)

        files = list(student_folder.iterdir())

        if not files:
            print("No files found in this student folder.")
            continue

        for file_path in files:
            if file_path.suffix.lower() not in [".pdf", ".jpg", ".jpeg", ".png"]:
                continue

            print(f"\nReading file: {file_path.name}")
            print("-" * 70)

            text = extract_text(file_path)

            print("OCR TEXT PREVIEW:")
            print(text[:1500])

            print("\nTEXT LENGTH:", len(text))
            print("-" * 70)


if __name__ == "__main__":
    main()