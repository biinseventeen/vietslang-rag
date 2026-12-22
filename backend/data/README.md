# Slang dictionary data

`raw/slang_dictionary.csv` is the source of truth. Rows with a `source_url` pointing to HieuChua are community sourced; slang meanings can vary by region, group, and context, so treat those definitions as usage notes rather than formal standards.

Imported HieuChua examples were left out because they were inconsistent and often too specific to the original submission. Add a short project-written example when a term has been reviewed.

To regenerate the processed CSV and local vectorstore from the repository root, run:

```powershell
python backend/scripts/build_vectorstore.py
```
