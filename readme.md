# Student Document Checker

This project analyzes student folders and validates required documents using OCR and document classification.

## Features

- Processes one folder per student
- Reads PDF, JPG, JPEG, and PNG files
- Uses OCR with Tesseract
- Classifies documents based on content, not filenames
- Detects student type:
  - CONVALIDANTE
  - CACHIMBO
  - REVISIÓN MANUAL
- Generates an Excel report with:
  - Present documents
  - Missing documents
  - Extra documents
  - Observations
  - Folder completion status
- Includes a Debug OCR sheet for checking classification results

## Required Documents

### CONVALIDANTE

- DNI
- Certificado universitario / técnico
- Constancia de primera matrícula

### CACHIMBO

- DNI
- Certificado de secundaria

## Installation

Install Python dependencies:

```bash
pip install -r requirements.txt