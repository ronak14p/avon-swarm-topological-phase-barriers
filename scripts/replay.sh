#!/usr/bin/env bash
# Run from any directory. All build state is local to this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 SOURCE_DATE_EPOCH=1704067200
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp"
export FONTCONFIG_SYSROOT="$XDG_CACHE_HOME/root"
mkdir -p "$TMPDIR" "$FONTCONFIG_SYSROOT/etc/fonts"
# The text fonts come from the TeX bundle. Avoid system font substitution.
cat > "$FONTCONFIG_SYSROOT/etc/fonts/fonts.conf" <<'FONTS'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
<cachedir prefix="xdg">fontconfig</cachedir>
</fontconfig>
FONTS
for run in 1 2; do
  "${PYTHON:-python3}" scripts/verify_and_run.py > "$TMPDIR/run-$run.txt"
  options=()
  if [[ "$run" == 2 ]]; then options=(-C); fi
  "${TECTONIC:-tectonic}" -Z deterministic-mode --keep-logs "${options[@]}" paper/main.tex \
    > "$TMPDIR/tex-$run.txt" 2>&1 || { cat "$TMPDIR/tex-$run.txt"; exit 1; }
  if grep -Ei '(^warning:|^!|undefined|Overfull|Underfull|LaTeX Warning|Fontconfig (error|warning))' \
      paper/main.log "$TMPDIR/tex-$run.txt"; then exit 1; fi
  for pdf in paper/main.pdf figures/*.pdf; do
    qpdf --check "$pdf" > "$TMPDIR/pdf-check.txt"
    pdfinfo "$pdf" > "$TMPDIR/info.txt"
    grep -Eq '^Author:[[:space:]]+Ronak Patel \(Avon Labs\)$' "$TMPDIR/info.txt"
    pdftotext -layout "$pdf" "$TMPDIR/body.txt"
    if grep -F '??' "$TMPDIR/body.txt"; then exit 1; fi
  done
  pdfinfo paper/main.pdf > "$TMPDIR/info.txt"
  grep -Eq '^Pages:[[:space:]]+15$' "$TMPDIR/info.txt"
  grep -Eq '^Title:[[:space:]]+When Swarms Must Climb' "$TMPDIR/info.txt"
  pdftotext -f 1 -l 1 paper/main.pdf "$TMPDIR/cover.txt"
  for field in 'Ronak Patel' 'Avon Labs' 'ronak@avonlabs.com'; do
    grep -Fq "$field" "$TMPDIR/cover.txt"
  done
  sha256sum .gitignore README.md data/results.json figures/*.pdf paper/main.{pdf,tex} \
    scripts/{replay.sh,verify_and_run.py} > "$TMPDIR/manifest-$run"
done
cmp "$TMPDIR/manifest-1" "$TMPDIR/manifest-2"
cmp "$TMPDIR/run-1.txt" "$TMPDIR/run-2.txt"
cmp SHA256SUMS.txt "$TMPDIR/manifest-2"
sha256sum --check SHA256SUMS.txt
printf '%s\n' 'Two byte-identical builds. All checks passed.'
