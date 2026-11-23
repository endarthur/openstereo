"""Translations of the user interface (gettext ``.po`` files, read directly).

Every text shown to the user is written in English in the code and wrapped
in ``_()``::

    from openstereo.i18n import _
    menu.addAction(_("Rotate dataset…"))
    _("Exported {n} rows to {path}").format(n=n, path=path)   # never concatenate

``_()`` must run when the text is shown, not when a module is imported (the
language is chosen at start-up, after the imports). Texts defined at module
level are marked with ``N_()``, which only marks them for extraction, and
translated with ``_()`` where they are displayed.

Each language is one gettext file, ``locale/<code>.po`` (e.g. ``pt_BR.po``),
which a translator creates from the template ``locale/openstereo.pot`` (with
a text editor or a tool such as Poedit). Texts without a translation (empty
``msgstr`` or marked ``fuzzy``) stay in English. ``pt_BR`` falls back to
``pt`` and then to English. Plugins have their own ``locale/`` folder,
registered with :func:`add_catalog_dir` (see docs/TRANSLATING.md).

The ``.po`` files are read as they are (no compilation step), so a translator
only needs to save the file and restart OpenStereo. No Qt in this module.
"""
from __future__ import annotations

import ast
from pathlib import Path

__all__ = ["_", "N_", "install", "current_language", "available_languages", "add_catalog_dir", "choose",
           "read_po", "LOCALE_DIR"]

LOCALE_DIR = Path(__file__).parent / "locale"

_catalog: dict[str, str] = {}
_language = "en"
_dirs: list[Path] = [LOCALE_DIR]


def _(message: str) -> str:
    """Translation of ``message`` in the current language (itself if none)."""
    return _catalog.get(message) or message


def N_(message: str) -> str:
    """Mark a text for translation without translating it (module-level texts)."""
    return message


def current_language() -> str:
    return _language


def _fallbacks(code: str) -> list[str]:
    """Catalogs to load, most general first: pt_BR -> [pt, pt_BR]."""
    base = code.split("_")[0]
    return [base, code] if base != code else [code]


def _load(code: str) -> dict[str, str]:
    catalog: dict[str, str] = {}
    for name in _fallbacks(code):
        for d in _dirs:
            path = d / f"{name}.po"
            if path.is_file():
                catalog.update(read_po(path).messages)
    return catalog


def install(code: str) -> None:
    """Use language ``code`` ("en", "pt_BR", ...) for every later ``_()``.
    "en" (the language of the code) needs no catalog. A code without any
    ``.po`` file raises, so that a misspelt setting does not pass unnoticed."""
    global _catalog, _language
    if code != "en" and not any((d / f"{n}.po").is_file() for d in _dirs for n in _fallbacks(code)):
        raise ValueError(f"no translation for language {code!r}; available: {sorted(available_languages())}")
    _catalog = {} if code == "en" else _load(code)
    _language = code


def choose(setting: str, system: str) -> str:
    """Language to install for the user setting ("system" or a code) and the
    locale of the operating system (e.g. "pt_BR"). "system" takes the exact
    translation, else one of the same language in another country (pt_PT ->
    pt_BR), else English; an explicit code without a translation raises (see
    :func:`install`)."""
    if setting != "system":
        return setting
    langs = available_languages()
    base = system.split("_")[0]
    for code in (system, base):
        if code in langs:
            return code
    same = sorted(c for c in langs if c.split("_")[0] == base)
    return same[0] if same else "en"


def add_catalog_dir(folder: str | Path) -> None:
    """Add a plugin's ``locale/`` folder; its catalogs are merged with the
    main one (the current language is reloaded)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"translation folder not found: {folder}")
    if folder not in _dirs:
        _dirs.append(folder)
        if _language != "en":
            _catalog.update(_load(_language))


def available_languages() -> dict[str, str]:
    """{code: name of the language in that language} of the main catalogs,
    English included. The name comes from the ``X-Language-Name`` header of
    the ``.po`` file (the code if it has none)."""
    out = {"en": "English"}
    for path in sorted(LOCALE_DIR.glob("*.po")):
        out[path.stem] = read_po(path).headers.get("X-Language-Name", path.stem)
    return out


# ---------------------------------------------------------------- .po reader
class PoFile:
    def __init__(self, messages: dict[str, str], headers: dict[str, str], entries: list):
        self.messages = messages      # msgid -> msgstr (translated entries only)
        self.headers = headers
        self.entries = entries        # (msgid, msgstr, flags, references) in file order


def _unquote(text: str, path: Path, lineno: int) -> str:
    text = text.strip()
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        raise ValueError(f"{path}:{lineno}: expected a quoted string, got {text!r}")
    try:
        return ast.literal_eval(text)  # C-style escapes, as in gettext
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"{path}:{lineno}: bad string {text!r}") from exc


def read_po(path: str | Path) -> PoFile:
    """Parse a gettext ``.po`` file (UTF-8). Obsolete entries (``#~``) and
    entries flagged ``fuzzy`` are not used as translations. Plural forms and
    contexts are not supported (raise)."""
    path = Path(path)
    entries = []
    cur: dict | None = None
    field = None
    flags: set[str] = set()
    refs: list[str] = []

    def finish():
        nonlocal cur, flags, refs
        if cur is not None:
            if "msgid" not in cur or "msgstr" not in cur:
                raise ValueError(f"{path}:{cur['line']}: entry without msgid or msgstr")
            entries.append((cur["msgid"], cur["msgstr"], frozenset(flags), tuple(refs)))
        cur, flags, refs = None, set(), []

    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            finish()
            field = None
            continue
        if line.startswith("#~"):
            continue
        if line.startswith("#,"):
            if cur is not None and "msgstr" in cur:
                finish()
            flags |= {f.strip() for f in line[2:].split(",")}
            continue
        if line.startswith("#:"):
            if cur is not None and "msgstr" in cur:
                finish()
            refs.extend(line[2:].split())
            continue
        if line.startswith("#"):
            continue
        keyword, _sep, rest = line.partition(" ")
        if keyword in ("msgctxt", "msgid_plural") or keyword.startswith("msgstr["):
            raise ValueError(f"{path}:{lineno}: {keyword} is not supported")
        if keyword == "msgid":
            if cur is not None and "msgstr" in cur:
                finish()
            if cur is not None:
                raise ValueError(f"{path}:{lineno}: msgid without msgstr before it")
            cur = {"line": lineno, "msgid": _unquote(rest, path, lineno)}
            field = "msgid"
        elif keyword == "msgstr":
            if cur is None or "msgstr" in cur:
                raise ValueError(f"{path}:{lineno}: msgstr without msgid")
            cur["msgstr"] = _unquote(rest, path, lineno)
            field = "msgstr"
        elif line.startswith('"'):
            if cur is None or field is None:
                raise ValueError(f"{path}:{lineno}: continuation line outside an entry")
            cur[field] += _unquote(line, path, lineno)
        else:
            raise ValueError(f"{path}:{lineno}: cannot parse {raw!r}")
    finish()

    headers: dict[str, str] = {}
    messages: dict[str, str] = {}
    seen: set[str] = set()
    for msgid, msgstr, fl, _refs in entries:
        if msgid in seen:
            raise ValueError(f"{path}: duplicate msgid {msgid!r}")
        seen.add(msgid)
        if msgid == "":
            for h in msgstr.splitlines():
                k, sep, v = h.partition(":")
                if sep:
                    headers[k.strip()] = v.strip()
        elif msgstr and "fuzzy" not in fl:
            messages[msgid] = msgstr
    return PoFile(messages, headers, [e for e in entries if e[0] != ""])
