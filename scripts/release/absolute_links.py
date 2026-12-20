"""Rewrite the relative links of README.md as absolute addresses at one tag.

    python scripts/release/absolute_links.py TAG [README.md]

PyPI shows the README of the package but holds none of the repository's files, so a relative link
or image is broken there.  The release workflow runs this before the build: images point at the
raw file and links at the page on GitHub, both at the tag, so the page of a version on PyPI shows
the figures and the documents of that version.  The file in the repository keeps its relative links.
"""
import re
import sys

REPO = "george-issa/poleflow"
RELATIVE = r"(?!https?://|#|mailto:)([^)\s]+)\)"


def absolute(text, tag):
    raw = f"https://raw.githubusercontent.com/{REPO}/{tag}/"
    page = f"https://github.com/{REPO}/blob/{tag}/"
    text = re.sub(r"(!\[[^\]]*\]\()" + RELATIVE, lambda m: m.group(1) + raw + m.group(2) + ")", text)
    return re.sub(r"(\]\()" + RELATIVE, lambda m: m.group(1) + page + m.group(2) + ")", text)


if __name__ == "__main__":
    path = sys.argv[2] if len(sys.argv) > 2 else "README.md"
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(absolute(text, sys.argv[1]))
