"""Extract the texts marked with _() / N_() and update the translation files.

_(expression) is allowed (a text marked elsewhere with N_()); f-strings,
concatenations and "...".format() inside _() are refused: they cannot be
translated.

    python tools/update_translations.py            # rewrite .pot and merge into every .po
    python tools/update_translations.py --check    # exit 1 if anything is out of date (used by the tests)
    python tools/update_translations.py --init es "Español"   # new language file from the template

Domains: the program (``src/openstereo``, plugins excluded) writes
``src/openstereo/locale/openstereo.pot``; each built-in plugin that has a
``locale/`` folder writes ``<plugin>/locale/<plugin>.pot``. Merging keeps
existing translations, adds new texts with an empty ``msgstr`` and keeps
translations of texts that disappeared as obsolete ``#~`` entries.
Pure Python (no xgettext/msgmerge), so it runs on any platform.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "openstereo"
sys.path.insert(0, str(ROOT / "src"))
from openstereo.i18n import read_po  # noqa: E402

MARKERS = ("_", "N_")
# opt(default, label, widget, choices={key: label}) of the style dataclasses
# (project.py and plugins): the label and the literal choice labels are
# extracted; the property panel translates them when it shows them.
OPT = "opt"
BRACE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(?:![rsa])?(?::[^{}]*)?\}|\{\}")
HEADER_TEMPLATE = {
    "Project-Id-Version": "OpenStereo",
    "MIME-Version": "1.0",
    "Content-Type": "text/plain; charset=UTF-8",
    "Content-Transfer-Encoding": "8bit",
}


def domains() -> list[tuple[str, Path, list[Path]]]:
    """(name, locale folder, source files) of each translation domain."""
    plugins = SRC / "plugins"
    main = [p for p in sorted(SRC.rglob("*.py")) if plugins not in p.parents]
    out = [("openstereo", SRC / "locale", main)]
    for d in sorted(plugins.iterdir()):
        if (d / "locale").is_dir():
            out.append((d.name, d / "locale", sorted(d.rglob("*.py"))))
    return out


def extract(files: list[Path], base: Path) -> dict[str, list[str]]:
    """{msgid: [files]} in order of first appearance. A marker called with
    anything but one literal string raises: it could not be extracted."""
    found: dict[str, list[str]] = {}
    for f in files:
        rel = f.relative_to(base).as_posix()
        tree = ast.parse(f.read_text(encoding="utf-8"), str(f))
        calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset))
        for node in calls:
            if isinstance(node.func, ast.Name) and node.func.id == OPT:
                texts = []
                if len(node.args) >= 2:
                    label = node.args[1]
                    if not (isinstance(label, ast.Constant) and isinstance(label.value, str)):
                        raise SystemExit(f"{rel}:{node.lineno}: opt() needs a literal label")
                    texts.append(label.value)
                for kw in node.keywords:
                    if kw.arg == "choices" and isinstance(kw.value, ast.Dict):
                        texts += [v.value for v in kw.value.values
                                  if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                for msg in texts:
                    refs = found.setdefault(msg, [])
                    if rel not in refs:
                        refs.append(rel)
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in MARKERS:
                arg = node.args[0] if len(node.args) == 1 and not node.keywords else None
                formatted = (isinstance(arg, (ast.JoinedStr, ast.BinOp)) or (
                    isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
                    and isinstance(arg.func.value, (ast.Constant, ast.JoinedStr))))
                if node.func.id == "_" and arg is not None and not isinstance(arg, ast.Constant) and not formatted:
                    continue  # _(expression): a text marked elsewhere with N_() (or a plugin's text)
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                    raise SystemExit(f"{rel}:{node.lineno}: {node.func.id}() needs one literal string "
                                     "(use .format() after it for variable parts)")
                msg = node.args[0].value
                if not msg:
                    raise SystemExit(f"{rel}:{node.lineno}: empty string marked for translation")
                refs = found.setdefault(msg, [])
                if rel not in refs:
                    refs.append(rel)
    return found


def quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def field(keyword: str, text: str) -> list[str]:
    """``msgid "..."``; texts with inner line breaks are split one line each
    after an empty first string, as gettext tools do."""
    if "\n" not in text[:-1]:
        return [f"{keyword} {quote(text)}"]
    parts = text.splitlines(keepends=True)
    return [f'{keyword} ""'] + [quote(p) for p in parts]


def entry(msgid: str, msgstr: str, refs, flags) -> str:
    lines = [f"#: {' '.join(refs)}"] if refs else []
    if flags:
        lines.append("#, " + ", ".join(sorted(flags)))
    lines += field("msgid", msgid) + field("msgstr", msgstr)
    return "\n".join(lines) + "\n"


def header(fields: dict[str, str]) -> str:
    return entry("", "".join(f"{k}: {v}\n" for k, v in fields.items()), (), ())


def obsolete_blocks(path: Path) -> list[str]:
    """Raw ``#~`` blocks already in a .po file (kept as they are)."""
    blocks, cur = [], []
    for line in path.read_bytes().decode("utf-8").splitlines():  # any line ending
        if line.startswith("#~"):
            cur.append(line)
        elif cur:
            blocks.append("\n".join(cur) + "\n")
            cur = []
    if cur:
        blocks.append("\n".join(cur) + "\n")
    return blocks


def build(name: str, locale: Path, files: list[Path]) -> dict[Path, str]:
    """New text of the .pot and of every .po of a domain."""
    msgs = extract(files, locale.parent)  # references relative to the domain folder
    flags_of = {m: ({"python-brace-format"} if BRACE.search(m) else set()) for m in msgs}
    out = {locale / f"{name}.pot":
           header({**HEADER_TEMPLATE, "Project-Id-Version": f"OpenStereo {name}"}) + "".join(
               "\n" + entry(m, "", refs, flags_of[m]) for m, refs in msgs.items())}
    for po in sorted(locale.glob("*.po")):
        old = read_po(po)
        old_entries = {e[0]: e for e in old.entries}
        text = header(old.headers)
        for m, refs in msgs.items():
            msgstr, fl = "", set(flags_of[m])
            if m in old_entries:
                msgstr = old_entries[m][1]
                fl |= set(old_entries[m][2]) & {"fuzzy"}
            text += "\n" + entry(m, msgstr, refs, fl)
        gone = [e for e in old.entries if e[0] not in msgs and e[1]]
        kept = obsolete_blocks(po)
        new_obsolete = ["".join("#~ " + ln + "\n" for ln in entry(m, s, (), ()).splitlines()) for m, s, *_ in gone]
        for block in kept + new_obsolete:
            text += "\n" + block
        out[po] = text
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only report files that are out of date")
    ap.add_argument("--init", nargs=2, metavar=("CODE", "NAME"),
                    help="create locale/CODE.po for a new language (e.g. es \"Español\")")
    args = ap.parse_args(argv)
    if args.init:
        code, lang_name = args.init
        if not re.fullmatch(r"[a-z]{2,3}(_[A-Z]{2})?", code):
            raise SystemExit(f"language code {code!r} should look like 'es' or 'pt_BR'")
        path = SRC / "locale" / f"{code}.po"
        if path.exists():
            raise SystemExit(f"{path} already exists")
        path.write_bytes(header({**HEADER_TEMPLATE, "Language": code, "X-Language-Name": lang_name}).encode("utf-8"))
    stale = []
    for name, locale, files in domains():
        for path, text in build(name, locale, files).items():
            # CRLF from a Windows checkout is not a difference
            current = path.read_bytes().decode("utf-8").replace("\r\n", "\n") if path.exists() else None
            if current != text:
                stale.append(path)
                if not args.check:
                    path.write_bytes(text.encode("utf-8"))  # "\n" on every platform
    for p in stale:
        print(("out of date: " if args.check else "updated: ") + str(p.relative_to(ROOT)))
    return 1 if (args.check and stale) else 0


if __name__ == "__main__":
    sys.exit(main())
