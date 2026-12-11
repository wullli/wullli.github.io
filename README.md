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
with every chapter on one page. The series is a single entry on the blog, dated by its newest chapter.

`posts/_ai_statement.md` is shown at the end of every post. A series can override it with
`posts/<series>/_ai_statement.md`, used on all of its chapters and the one-page view.

Code blocks get a copy button; ```` ```python fold-imports ```` collapses leading import lines
(still included when copying).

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
