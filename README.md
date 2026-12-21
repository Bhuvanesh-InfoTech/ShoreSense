# ShoreSense: Marine Stranding & Bycatch Triage
**Educational project. Not official rescue guidance.**

Detects a marine animal (YOLOv8n), reads a field report (TF-IDF + classical ML) and answers from 9 documents with citations (RAG).

## Setup
    pip install -r requirements.txt
    export GROQ_API_KEY=your_key
    streamlit run app.py

## Results
TODO: paste tables from results/.

## Limitations
- Small image dataset (about 2,900 images, 6 species only); other animals may be misidentified.
- Field reports are synthetic, so test scores overstate real-world performance.
- Guidance is condensed and mostly US-based; it may not apply in India or elsewhere.
- Educational use only.
