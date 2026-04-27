from pathlib import Path
import fitz
import pytesseract
from PIL import Image


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

INPUT_FOLDER = Path("input_students")
OUTPUT_FOLDER = Path("output/ocr_debug")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def extract_native_text_from_pdf(pdf_path):
    text_parts = []

    try:
        pdf = fitz.open(pdf_path)

        for page in pdf:
            page_text = page.get_text("text")
            if page_text:
                text_parts.append(page_text)

        pdf.close()

    except Exception as e:
        print(f"Native PDF text error: {pdf_path.name} -> {e}")

    return "\n".join(text_parts)


def extract_ocr_text_from_pdf(pdf_path):
    text_parts = []

    pdf = fitz.open(pdf_path)

    for page_number in range(len(pdf)):
        page = pdf[page_number]

        # Higher zoom for better OCR
        pix = page.get_pixmap(matrix=fitz.Matrix(3.5, 3.5), alpha=False)

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        text = pytesseract.image_to_string(image, lang="spa+eng")
        text_parts.append(text)

    pdf.close()

    return "\n".join(text_parts)


def extract_text_from_image(image_path):
    image = Image.open(image_path)
    return pytesseract.image_to_string(image, lang="spa+eng")


def extract_text(file_path):
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        native_text = extract_native_text_from_pdf(file_path)
        ocr_text = extract_ocr_text_from_pdf(file_path)

        return f"""
================ NATIVE PDF TEXT ================
{native_text}

================ OCR PDF TEXT ================
{ocr_text}
"""

    if extension in [".jpg", ".jpeg", ".png"]:
        return extract_text_from_image(file_path)

    return ""


def safe_filename(name):
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        name = name.replace(char, "_")
    return name


def main():
    for student_folder in INPUT_FOLDER.iterdir():
        if not student_folder.is_dir():
            continue

        for file_path in student_folder.iterdir():
            if file_path.suffix.lower() not in [".pdf", ".jpg", ".jpeg", ".png"]:
                continue

            print(f"Extracting OCR text: {file_path.name}")

            text = extract_text(file_path)

            output_name = safe_filename(f"{student_folder.name}__{file_path.stem}.txt")
            output_path = OUTPUT_FOLDER / output_name

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()