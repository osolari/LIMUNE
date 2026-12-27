#!/usr/bin/env bash
# Build and standalone-verify a clean arXiv submission tarball:
#   release_artifacts/limune-arxiv-v1.1.0.tar.gz
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PAPER_DIR="$ROOT/docs/manuscripts/limune-paper"
BUILD_DIR="$ROOT/docs/manuscripts/build"
OUT_DIR="$ROOT/release_artifacts"
STAGE="/tmp/limune_arxiv_stage_$$"

mkdir -p "$BUILD_DIR" "$OUT_DIR" "$STAGE"
trap 'rm -rf "$STAGE"' EXIT

echo "[arxiv] 1/4 Compiling manuscript with --keep-intermediates to generate main.bbl..."
(
  cd "$PAPER_DIR"
  tectonic --keep-intermediates --outdir "$BUILD_DIR" main.tex
  cp -f "$BUILD_DIR/main.pdf" "$BUILD_DIR/limune-paper.pdf"
)

if [ ! -f "$BUILD_DIR/main.bbl" ]; then
  echo "Error: main.bbl was not generated in $BUILD_DIR" >&2
  exit 1
fi

echo "[arxiv] 2/4 Staging minimal self-contained LaTeX tree..."
cp "$PAPER_DIR/saim-paper.cls" "$PAPER_DIR/project.tex" "$PAPER_DIR/people.tex" "$STAGE/"
cp "$BUILD_DIR/main.bbl" "$STAGE/main.bbl"
mkdir -p "$STAGE/sections" "$STAGE/tables" "$STAGE/figures" "$STAGE/shared"
cp "$PAPER_DIR"/sections/*.tex "$STAGE/sections/"
cp "$PAPER_DIR"/tables/*.tex "$STAGE/tables/"
cp "$PAPER_DIR/shared/metadata.tex" "$STAGE/shared/"
cp -R "$PAPER_DIR/shared/brand" "$PAPER_DIR/shared/components" "$PAPER_DIR/shared/figures" "$STAGE/shared/"

# Copy only referenced figure PDFs
grep -rhoE 'includegraphics(\[[^]]*\])?\{[^}]+\}' "$PAPER_DIR/sections/" \
  | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u | while read -r fig; do
    if [ -f "$PAPER_DIR/figures/$fig" ]; then
      cp "$PAPER_DIR/figures/$fig" "$STAGE/figures/"
    elif [ -f "$PAPER_DIR/figures/${fig}.pdf" ]; then
      cp "$PAPER_DIR/figures/${fig}.pdf" "$STAGE/figures/"
    fi
  done

# Prepend \pdfoutput=1 and inline precompiled main.bbl for arXiv TeX Live compatibility
python3 - "$PAPER_DIR/main.tex" "$STAGE/main.tex" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
src = re.sub(
    r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}",
    r"\\input{main.bbl}",
    src,
)
with open(sys.argv[2], "w") as fh:
    fh.write("\\ifx\\XeTeXversion\\undefined\\pdfoutput=1\\fi\n" + src)
PY

cat > "$STAGE/00README.json" <<'JSON'
{
  "sources": [
    {
      "filename": "main.tex",
      "usage": "toplevel"
    }
  ],
  "process": {
    "compiler": "pdflatex"
  }
}
JSON

echo "[arxiv] 3/4 Verifying standalone compilation inside isolated staging directory..."
(
  cd "$STAGE"
  mkdir -p _verify
  tectonic --outdir _verify main.tex >/dev/null
  rm -rf _verify
)

TAR_OUT="$OUT_DIR/limune-arxiv-v1.1.0.tar.gz"
echo "[arxiv] 4/4 Packaging $TAR_OUT..."
COPYFILE_DISABLE=1 tar -C "$STAGE" -czf "$TAR_OUT" .
ls -lh "$TAR_OUT"
echo "[arxiv] Ready for upload at https://arxiv.org/submit"
