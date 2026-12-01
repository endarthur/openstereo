# Translating OpenStereo

OpenStereo is written in English. Each other language is one text file in
the gettext format, `src/openstereo/locale/<code>.po` (for example `pt_BR.po`,
`es.po`, `fr.po`). Anything not translated in that file is shown in English,
so a translation can be done little by little.

The files are read as they are: there is nothing to compile. Edit, save,
restart OpenStereo.

## Starting a new language

1. Copy the template `src/openstereo/locale/openstereo.pot` to
   `src/openstereo/locale/<code>.po`, where `<code>` is the language code
   (`es`, `fr`, `de`) or language plus country (`pt_BR`, `zh_CN`). Developers
   can run `python tools/update_translations.py --init es "Español"` instead.
2. In the header at the top of the file, set the language and its name *in
   that language*, which is what the Language menu shows:
   ```
   "Language: es\n"
   "X-Language-Name: Español\n"
   ```
3. Fill in the `msgstr` lines (see below), save, and choose the language in
   **View → Language**. OpenStereo asks to restart.

A file for a country variant (`pt_PT.po`) only needs the texts that differ:
the rest comes from the language file (`pt.po`), then from English.
With the language set to "system", a system language without its own file
uses another country's file of the same language (a Portuguese system in
Portugal gets `pt_BR` while there is no `pt_PT.po` or `pt.po`).

## Editing

Each text is an entry:

```
#: gui/main_window.py
msgid "Rotate dataset…"
msgstr "Rotar conjunto de datos…"
```

* `msgid` is the English text: never change it. Write the translation in
  `msgstr`. An empty `msgstr ""` means "not translated yet".
* Any text editor works (save as UTF-8). Dedicated editors such as
  [Poedit](https://poedit.net) show the entries side by side and check the
  rules below.
* `&` marks the keyboard shortcut of a menu entry (`&File` → Alt+F). Keep
  exactly one `&` in a translated menu entry and avoid two entries of the same
  menu with the same letter.
* Words in braces are replaced by values: `{size} px`, `{n} rows`. Keep them
  exactly as they are (you may move them).
* `#, fuzzy` before an entry means "to be reviewed": it is not used until the
  line is removed.
* Entries starting with `#~` are texts that no longer exist in the program,
  kept in case they come back. They can be deleted.
* Leave names of methods and authors (Angelier, Fisher, Kamb) as they are.

The tests check every `.po` file: placeholders kept, one `&` where the
original has one, no texts that are not in the template.

## For developers

* Wrap every text shown to the user in `_()` (`from openstereo.i18n import
  _`), with one literal string; variable parts go through `.format()` after
  the translation, never by concatenation or f-strings:
  ```python
  _("Exported {n} rows to {path}").format(n=n, path=path)
  ```
* `_()` must run when the text is shown. Texts at module level (dicts of
  labels, constants) are marked with `N_()` and translated with `_()` where
  they are displayed (`_(label)`).
* Labels of style options need no marking: `opt(default, "Label", ...,
  choices={...})` is read by the extraction script (the label and literal
  choice labels) and translated by the Properties panel. Choice dicts defined
  elsewhere (`choices=MARKERS`) need `N_()` on their labels.
* Do not translate what is saved in projects or settings (keys, method
  names, layer kinds): only what appears on screen. Figures and the
  Statistics report are translated too (they are drawn after the language is
  chosen); labels stored as data (stress regimes, rose quantities, Fisher
  groups) are marked with `N_()` where they are defined and shown with `_()`.
* The cardinal letters of the plots (`N`, `E`, `S`, `W`) are entries of
  their own (`CARDINAL_LABELS` in `plotting/stereonet.py`).
* Do not name a variable `_` (e.g. `path, _ = QFileDialog...`): it hides the
  translation function in the whole function. Use `_filter` or similar.
* After adding or changing texts, run
  ```bash
  python tools/update_translations.py
  ```
  It rewrites the template and adds the new texts (empty) to every `.po`
  file, keeping the existing translations. `tests/test_i18n.py` fails while
  the files are out of date.
* Qt's own texts (OK, Cancel, Yes, No) come from the translations shipped with
  Qt (`qtbase_<code>.qm`), loaded at start-up.
* Plugins: see "Translations" in [PLUGINS.md](PLUGINS.md).
