# Policy chatbot (RAG)

## Run
1. Put COC_WORD_FORMAT.docx in this folder.
2. `python -m venv .venv`, then activate it
   (Windows: `.venv\Scripts\activate`, Mac/Linux: `source .venv/bin/activate`)
3. `pip install -r requirements.txt`
4. Set your Groq API key and model in `.env` (already created as a template):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```
5. `python prepare.py` (once — parses the `.docx`, creates `processed/*.jsonl`, embeds chunks, and stores vectors in `vector_store/`)
6. `python app.py`, then open the local link it prints.

## Before the demo
Ask: newborn enrollment, dental braces, accident dental, annual deductible, a follow-up
such as "and out-of-network?", a doctor's name, and an unrelated question.

## Report
- Pipeline: structure-aware parsing, table-to-record conversion, hybrid search
  (BM25 + embeddings) with ChromaDB, amendment handling, Groq answer with sources.
- Limitations: answers can reword conditions wrongly; some merged or page-split table
  rows (services 11, 12, 24, 39) may be incomplete; some section labels can be wrong;
  drug costs are text chunks, not structured records.
- Raise with mentor: leftover original names (images, "Movate Inc" in the ERISA notice).
