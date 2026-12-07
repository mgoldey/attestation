#!/usr/bin/env bash
# Create or update the GitHub release of a tag, so the Releases page says what
# PyPI has: notes = the tag's CHANGELOG.md section (scripts/release_notes.py),
# assets = the files that were published.
#
#   scripts/github_release.sh TAG DIST_DIR
#
# release.yml runs it after each PyPI publish. A run for a tag that already has
# a release (a re-run, or a draft someone started) updates it instead of
# failing. attestation's release becomes "Latest"; a schema release never does,
# so the page's Latest is always attestation's. RELEASE_LATEST=false overrides
# that, for back-filling an older version by hand.
# Needs gh, authenticated (GH_TOKEN in Actions), with contents: write.
set -euo pipefail

tag="${1:?usage: github_release.sh TAG DIST_DIR}"
dist="${2:?usage: github_release.sh TAG DIST_DIR}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$tag" in
  schema-v*) title="attestation-schema ${tag#schema-v}"; latest=false ;;
  v*)        title="attestation ${tag#v}";               latest="${RELEASE_LATEST:-true}" ;;
  *) echo "not a release tag: $tag" >&2; exit 1 ;;
esac

notes="$(mktemp)"
trap 'rm -f "$notes"' EXIT
python3 "$here/release_notes.py" "$tag" > "$notes"

shopt -s nullglob
files=("$dist"/*.whl "$dist"/*.tar.gz)
if [ "${#files[@]}" -eq 0 ]; then echo "no wheel or sdist in $dist" >&2; exit 1; fi

if gh release view "$tag" >/dev/null 2>&1; then
  gh release edit "$tag" --title "$title" --notes-file "$notes" --draft=false --latest="$latest"
  gh release upload "$tag" "${files[@]}" --clobber
else
  gh release create "$tag" "${files[@]}" --verify-tag --title "$title" --notes-file "$notes" --latest="$latest"
fi
