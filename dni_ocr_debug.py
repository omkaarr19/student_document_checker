from pathlib import Path
import cv2
import numpy as np
import pytesseract
from PIL import Image


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

INPUT_FOLDER = Path("input_students")
OUTPUT_FOLDER = Path("output/dni_debug")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


DNI_SCORE_WORDS = [
    "dni",
    "documento nacional de identidad",
    "republica del peru",
    "reniec",
    "registro nacional de identificacion",
    "primer apellido",
    "segundo apellido",
    "prenombres",
    "fecha de nacimiento",
    "sexo",
    "estado civil",
    "ubigeo",
    "fecha de emision",
    "fecha de caducidad",
]


def normalize_simple(text):
    return text.lower().replace("\n", " ")


def score_dni_text(text):
    clean = normalize_simple(text)
    score = 0

    for word in DNI_SCORE_WORDS:
        if word in clean:
            score += 10

    # DNI number pattern: usually 8 digits
    import re
    if re.search(r"\b\d{8}\b", clean):
        score += 15

    return score


def preprocess_versions(image_path):
    original = cv2.imread(str(image_path))

    if original is None:
        return []

    versions = []

    # Original RGB
    rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    versions.append(("original", Image.fromarray(rgb)))

    # Upscale
    scale = 3
    upscaled = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    upscaled_rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    versions.append(("upscaled", Image.fromarray(upscaled_rgb)))

    # Grayscale upscaled
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    versions.append(("gray_upscaled", Image.fromarray(gray)))

    # Threshold
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    versions.append(("threshold", Image.fromarray(thresh)))

    # Sharpen
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    sharpened = cv2.filter2D(upscaled, -1, kernel)
    sharpened_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
    versions.append(("sharpened", Image.fromarray(sharpened_rgb)))

    return versions


def run_ocr_all_modes(image):
    results = []

    configs = [
        "--psm 6",
        "--psm 11",
        "--psm 12",
        "--psm 13",
    ]

    for angle in [0, 90, 180, 270]:
        rotated = image.rotate(angle, expand=True)

        for config in configs:
            text = pytesseract.image_to_string(
                rotated,
                lang="spa+eng",
                config=config
            )

            score = score_dni_text(text)

            results.append({
                "angle": angle,
                "config": config,
                "score": score,
                "text": text,
            })

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results


def safe_filename(name):
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        name = name.replace(char, "_")
    return name


def main():
    print("DNI OCR debug started...\n")

    image_files = []

    for student_folder in INPUT_FOLDER.iterdir():
        if not student_folder.is_dir():
            continue

        for file_path in student_folder.iterdir():
            if file_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                if "dni" in file_path.name.lower():
                    image_files.append(file_path)

    if not image_files:
        print("No image files with DNI in filename found.")
        print("For this debug only, keep DNI files with 'DNI' in filename.")
        return

    for image_path in image_files:
        print("=" * 80)
        print(f"Testing DNI image: {image_path}")
        print("=" * 80)

        all_results = []

        for version_name, image in preprocess_versions(image_path):
            results = run_ocr_all_modes(image)
            best = results[0]

            all_results.append({
                "version": version_name,
                "angle": best["angle"],
                "config": best["config"],
                "score": best["score"],
                "text": best["text"],
            })

            print(f"\nVersion: {version_name}")
            print(f"Best angle: {best['angle']}")
            print(f"Best config: {best['config']}")
            print(f"Score: {best['score']}")
            print("Preview:")
            print(best["text"][:700])
            print("-" * 80)

        all_results = sorted(all_results, key=lambda x: x["score"], reverse=True)
        final_best = all_results[0]

        output_name = safe_filename(f"{image_path.parent.name}__{image_path.stem}_best_dni_ocr.txt")
        output_path = OUTPUT_FOLDER / output_name

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("BEST DNI OCR RESULT\n")
            f.write("=" * 80 + "\n")
            f.write(f"File: {image_path}\n")
            f.write(f"Version: {final_best['version']}\n")
            f.write(f"Angle: {final_best['angle']}\n")
            f.write(f"Config: {final_best['config']}\n")
            f.write(f"Score: {final_best['score']}\n")
            f.write("=" * 80 + "\n\n")
            f.write(final_best["text"])

        print("\nFINAL BEST RESULT")
        print(f"Version: {final_best['version']}")
        print(f"Angle: {final_best['angle']}")
        print(f"Config: {final_best['config']}")
        print(f"Score: {final_best['score']}")
        print(f"Saved to: {output_path}")
        print()


if __name__ == "__main__":
    main()