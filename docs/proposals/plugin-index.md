# Proposal: a plugin index and an installer

Status: **for discussion**. No code yet.

Installing a plugin today means copying a folder into the plugin folder by
hand, and there is no way to find plugins or to update them. This note
proposes a plugin index and a manager, in the style of QGIS's plugin
repository. It would be one place for plugins that live outside this
repository, such as ply2atti or a future QGIS link.

**The index** is a separate repository (for example
`spamlab-usp/openstereo-plugins`) with one file:

```json
{
  "format": "openstereo-plugin-index",
  "version": 1,
  "plugins": [
    {
      "name": "ply2atti",
      "title": "Attitudes from 3-D models",
      "version": "0.4",
      "description": "Fits planes to point clouds and meshes (PLY).",
      "api_version": 2,
      "openstereo": ">=3.0.0a60",
      "url": "https://github.com/OWNER/REPO/archive/<commit>.zip",
      "subdir": "ply2atti",
      "sha256": "…",
      "requires": [],
      "homepage": "https://github.com/OWNER/REPO"
    }
  ]
}
```

- A plugin is added or updated by a pull request to the index. Merging it is
  the review: plugins run with the user's permissions.
- `url` points to a fixed commit and `sha256` pins the archive, so a moved
  tag or a replaced release cannot change what users get.

**The manager** is a built-in plugin, which can be disabled:

- A "Get plugins…" button in Help ▸ Plugins reads the index over HTTPS with
  `urllib`, so there is no new dependency and no GitHub account or `gh`.
- It lists what is available and what can be updated, filtered by
  `api_version` and the OpenStereo version.
- It installs by downloading, checking the hash and unpacking
  `subdir` into `user_plugin_dir()`.
- It writes a `.source.json` next to the plugin (index, version, hash), so it
  knows which plugins it installed and can update them. A plugin dropped in
  by hand is never touched.
- It offers the restart, as Help ▸ Plugins already does.
- The index address is a setting, so a lab can add its own.

**Python dependencies** are the hard part. A plugin that needs a package
OpenStereo does not ship cannot simply `pip install` into the portable
builds. In a first version, `requires` is checked with `importlib`. A plugin
whose requirements are missing is listed but not installed, with a message
saying what is missing. Pure-Python plugins are the easy case.

## Open questions

1. Is an index wanted, and who owns its repository?
2. Should it list only reviewed plugins, or also accept other indexes (a lab's
   own) through the setting?
3. Dependencies: are "refuse with a message" in a first version, and later
   perhaps a per-plugin folder of wheels, acceptable?

---

Written by Claude (Anthropic's Claude Code) with Arthur Endlein.
