#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMC_DIR="${ROOT_DIR}/CMC_submission"

echo "=== [1/4] Generating Word documents (Cover Letter, Rebuttal Letter, Chinese Guide) ==="
python3 "${ROOT_DIR}/scripts/generate_cmc_docx_materials.py"

echo "=== [2/4] Compiling main.tex -> main.pdf (2 passes) ==="
(
  cd "${CMC_DIR}"
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/cmc_main_p1.log
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/cmc_main_p2.log
  grep -E "Output written|Warning|Overfull|Underfull|Error" /tmp/cmc_main_p2.log || true
)

echo "=== [3/4] Compiling rebuttal_letter.tex -> rebuttal_letter.pdf (2 passes) ==="
(
  cd "${CMC_DIR}"
  pdflatex -interaction=nonstopmode -halt-on-error rebuttal_letter.tex >/tmp/cmc_reb_p1.log
  pdflatex -interaction=nonstopmode -halt-on-error rebuttal_letter.tex >/tmp/cmc_reb_p2.log
  grep -E "Output written|Warning|Overfull|Underfull|Error" /tmp/cmc_reb_p2.log || true
)

echo "=== [4/4] Cleaning build temps & packaging one-click zips ==="
(
  cd "${CMC_DIR}"
  rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk
  rm -f VLEG_CMC_v2_LaTeX_Source.zip CMC_VLEG_v2_Resubmission_Bundle.zip

  zip -q -r VLEG_CMC_v2_LaTeX_Source.zip main.tex references.bib

  cat > README_RESUBMISSION_FILES.txt <<'EOF'
CMC Resubmission Package (Previous Submission ID: 97279 -> Resubmit as New Submission)
======================================================================================
1. main.pdf                         -> Upload to: Manuscript (PDF) [19 pages, VLEG-CR-NS v2]
2. VLEG_CMC_v2_LaTeX_Source.zip     -> Upload to: LaTeX Source Files (main.tex + references.bib)
3. rebuttal_letter.pdf              -> Upload to: Rebuttal / Response Letter (Cover Letter + all 33 points)
4. rebuttal_letter.docx             -> Editable Word backup of Rebuttal Letter
5. cover_letter.docx                -> Upload to: Cover Letter slot (standalone 1-2 page Cover Letter)
6. CMC_重投操作指南.docx             -> INTERNAL CHINESE GUIDE ONLY (Do NOT upload to CMC portal!)

GitHub Repository: https://github.com/creativitysurvey/VLEG
Branch: feat/vleg-cr-v2-revision
EOF

  zip -q CMC_VLEG_v2_Resubmission_Bundle.zip \
    main.pdf \
    VLEG_CMC_v2_LaTeX_Source.zip \
    rebuttal_letter.pdf \
    rebuttal_letter.docx \
    cover_letter.docx \
    CMC_重投操作指南.docx \
    README_RESUBMISSION_FILES.txt

  ls -lh
  unzip -l CMC_VLEG_v2_Resubmission_Bundle.zip
)
echo "=== Done! All CMC resubmission artifacts ready in ${CMC_DIR} ==="
