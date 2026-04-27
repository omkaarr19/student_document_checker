# Student Document Checker

This Python project analyzes student document folders using OCR and document classification.

## Features

- Reads student folders automatically
- Supports PDF, JPG, PNG
- Uses OCR with Tesseract
- Classifies documents by content, not filename
- Detects student type:
  - CONVALIDANTE
  - CACHIMBO
- Generates Excel report with:
  - Present documents
  - Missing documents
  - Extra documents
  - Debug classification sheet

## Required documents

### CONVALIDANTE

- DNI
- Certificado de estudios universitario
- Constancia de primera matrícula

### CACHIMBO

- DNI
- Certificado de secundaria

## Installation

```bash
pip install -r requirements.txt