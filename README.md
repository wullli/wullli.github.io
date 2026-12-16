# wullli.github.io

## Blog posts

Add `posts/<slug>.md` (copy `posts/_template.md`) with front matter `title`, `date` (YYYY-MM-DD),
optional `summary`, `tags` (comma-separated), `draft: true`. `make serve` previews at
http://localhost:8000; pushing to `master` deploys. Files starting with `_` are ignored.
`make dev` serves with live reload and lists drafts (badged). Deploys build draft pages but
link them nowhere (not on the blog, in chapter lists or the sitemap; marked noindex), so a
draft is online only for whoever has its URL.

Series: a folder `posts/<series>/` with `_series.md` (copy `posts/_series_template.md`; its
body is the overview intro) plus one file per chapter, ordered by filename (`01-intro.md`, ...).
Chapters need `title`; `date`/`tags` default to the series'. Builds an overview
(`posts/<series>.html`), one page per chapter with prev/next, and `posts/<series>/all.html`
with every chapter on one page. That page has a button for a PDF of the series
(`posts/<series>/<series>.pdf`), printed at build time with headless Chrome and the `@media print`
rules in `style.css`. This needs Chrome or Chromium (`CHROME_PATH` if it is not on the PATH); PDFs
are cached in `.pdf-cache/`, so only changed series print again. The one-page view is always marked
noindex and left out of the sitemap, so it does not compete with the chapters in search. The series is a single entry on the blog, dated by its newest chapter.
If it is the newest entry, the blog page shows its newest chapter in full.

Link previews (`og:image`) show the first figure of a post or chapter. A series overview uses the first
figure of its chapters. The build renders them as PNGs to `images/previews/` with headless Chrome and
caches them in `.preview-cache/`.

`posts/_ai_statement.md` is shown at the end of every post. A series can override it with
`posts/<series>/_ai_statement.md`, used on all of its chapters and the one-page view.

Every post and chapter ends with a changelog. Version 1 ("First published.", on `date`)
is automatic. A series also has its own version, shown on its one-page view:
version 1 is the `date` in `_series.md`, and every later change to a part adds one ("Part 1: ...").
Changes on the same day share one version, in posts and in series.
For a later change, add a line to the front matter, oldest first:

```yaml
changelog:
  - 2026-11-02: Fixed the sign of the KL term.
  - 2026-12-01: Added a section on priors.
```

Drafts, including chapters of a draft series, show only version 1. A changelog entry in a draft
stops the build, so add entries after publishing and set `date` to the publication date. The newest entry also sets the modified date in the page metadata and sitemap.

Code blocks get a copy button; ```` ```python fold-imports ```` collapses leading import lines
(still included when copying).

`{% paper "bibkey" %}` on its own line shows that entry of `publications.bib` the same way
as the Publications page, with its citation number from the text.

Semantic colors: `\cabil`, `\cdiff`, `\cdisc`, `\citem` and `\cann` color IRT quantities in math
and in prose (`\cabil{ability}`); ```` ```python irt ```` colors the matching names in code.

Figures are TikZ: `images/tikz/<name>.tex` (a `standalone` document that `\input`s
`_preamble.tex`) is rendered at build time to `images/<name>.svg`, so posts use
`![Alt](images/<name>.svg)`. Needs `latex` and `dvisvgm` (TeX Live). SVGs are cached in
`.tikz-cache/` by content hash, so only changed figures re-render. Files starting with `_`
are shared includes, not figures.

Cite with BibTeX keys from `publications.bib` or `refs.bib`: `[@key]` or `[@a; @b]`
(ignored inside code). The build numbers them in order of first use and appends an IEEE
"References" section (`cite.js`, citation-js with `csl/ieee.csl`). Titles print as written
in the `.bib`, so write them in sentence case for IEEE. An unknown key stops the build.

## Citations on the About page

Cite a publication in `index.html` with its BibTeX key:
`<a class="cite-ref" data-cite="bibkey"></a>`. The build fills in its number from
`publications.bib` (the same order as the Publications page) and links it to the entry there.
An unknown key stops the build.
