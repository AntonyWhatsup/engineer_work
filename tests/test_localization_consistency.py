import pathlib
import re

# Regex to detect Cyrillic characters (Ukrainian/ Russian) and Latin characters in the same line
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
# Whitelist of technical terms that may appear mixed (acronyms, model names, etc.)
WHITELIST = {
    "FICO",
    "DSTI",
    "DTI",
    "SHAP",
    "TreeExplainer",
    "LinearExplainer",
    "P",
    "Default",
    "policy",
    "Revolving",
    "ML",
    "LendingClub",
    "USD",
    "PLN",
    "нижня",
    "границя",
    "LOWER_RISK",
    "ELEVATED_RISK",
    "HIGH_RISK",
    "MANUAL_REVIEW",
    "POLICY_STOP",
}


def _has_mixed_languages(text: str) -> bool:
    """Return True if the given *text* contains both Cyrillic and Latin letters.
    Lines containing HTML tags are stripped before the check. Known technical
    terms from ``WHITELIST`` are ignored, allowing them to appear alongside
    Cyrillic translations.
    """
    # Strip HTML tags if present
    plain = re.sub(r"<[^>]+>", " ", text)
    # Strip f-string expressions like {var} or {expr}
    plain = re.sub(r"\{[^}]+\}", " ", plain)
    # Strip common escape sequences like \n, \t, \r
    plain = re.sub(r"\\[nrt]", " ", plain)
    # Remove whitelisted words (sorted by descending length) to avoid false positives
    for word in sorted(WHITELIST, key=len, reverse=True):
        plain = plain.replace(word, " ")
    return bool(CYRILLIC_RE.search(plain) and LATIN_RE.search(plain))


def test_template_files_have_consistent_language():
    """Ensure HTML templates do not mix Cyrillic and Latin characters in the same line.
    The UI should be fully localized per language, not contain blended sentences.
    """
    templates_dir = pathlib.Path(__file__).parents[1] / "web_app" / "templates"
    html_files = list(templates_dir.rglob("*.html"))
    assert html_files, "No HTML template files found"
    for file_path in html_files:
        for i, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            # Skip lines that are purely attribute markers; they may contain mixed terms by design
            if "data-i18n" in line:
                continue
            # Skip localization dictionary blocks like "uk: { ... }"
            if re.match(r"^\s*\w+:\s*\{", line) or re.match(r"^\s*['\"]?\w+['\"]?\s*:\s*['\"]", line):
                continue
            if _has_mixed_languages(line):
                raise AssertionError(f"Mixed language detected in {file_path} line {i}: {line.strip()}")
            # Skip lines that are purely attribute markers; they may contain mixed terms by design
            if "data-i18n" in line:
                continue
            if _has_mixed_languages(line):
                raise AssertionError(f"Mixed language detected in {file_path} line {i}: {line.strip()}")
            if _has_mixed_languages(line):
                raise AssertionError(f"Mixed language detected in {file_path} line {i}: {line.strip()}")


def test_python_strings_consistent_language():
    """Check Python source files for mixed-language strings.
    Any string literal that contains both Cyrillic and Latin characters is flagged.
    """
    src_dir = pathlib.Path(__file__).parents[1] / "src"
    py_files = list(src_dir.rglob("*.py"))
    for file_path in py_files:
        for i, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            # Skip comments
            if line.strip().startswith("#"):
                continue
            # Look for string literals (simple heuristic: line contains quotes)
            if '"' in line or "'" in line:
                # Extract content between quotes (naïve)
                parts = re.findall(r"['\"]([^'\"]+)['\"]", line)
                for part in parts:
                    if _has_mixed_languages(part):
                        raise AssertionError(f"Mixed language in string at {file_path} line {i}: {part}")
