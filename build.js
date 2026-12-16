#!/usr/bin/env node
'use strict';

const fs     = require('fs');
const path   = require('path');
const vm     = require('vm');
const crypto = require('crypto');
const { spawnSync } = require('child_process');
const { pathToFileURL } = require('url');
const { Marked } = require('marked');
const { markedHighlight } = require('marked-highlight');
const hljs = require('highlight.js');
const markedKatex = require('marked-katex-extension');
const { cite, citer } = require('./cite');

// Highlight fenced code at build time; colours come from --hl-* tokens in style.css
const marked = new Marked(markedHighlight({
  emptyLangClass: 'hljs',
  langPrefix: 'hljs language-',
  highlight(code, lang, info) {
    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
    const html = hljs.highlight(code, { language }).value;
    return isIrt(info) ? colorIrtNames(html) : html;
  }
}));
// ```python irt: colors the names of the IRT quantities like \cabil{...} etc. do in math.
// Their colors (--m-* in style.css) keep away from the syntax colors (--code-*).
const isIrt = info => /\sirt(\s|$)/.test(info);
const IRT_NAMES = [
  ['m-abil', /^(abilities|theta)(_loc|_scale)?$/],
  ['m-diff', /^(difficulties|beta)(_loc|_scale)?$/],
  ['m-disc', /^(discriminations|a)(_loc|_scale)?$/],
  ['m-item', /^(n_|sorted_|gt_)?items$/],
  ['m-ann',  /^(n_)?annotators$|^annotator_matrix$/],
];
// Strings are colored only if the whole string is a name ("theta"), not words in a message
function colorIrtNames(html) {
  const color = name => {
    const hit = IRT_NAMES.find(([, re]) => re.test(name));
    return hit ? '<span class="' + hit[0] + '">' + name + '</span>' : name;
  };
  const open = [];
  return html.split(/(<[^>]*>)/).map(part => {
    if (part.startsWith('</')) { open.pop(); return part; }
    if (part.startsWith('<'))  { open.push(part); return part; }
    if (/hljs-comment/.test(open.at(-1))) return part;
    if (/hljs-string/.test(open.at(-1))) {
      return part.replace(/^(&quot;|&#x27;)(\w+)\1$/, (_, quote, name) => quote + color(name) + quote);
    }
    return part.replace(/(?<![.&\w])[A-Za-z_]\w*/g, color);
  }).join('');
}
// ```python fold-imports: leading import lines go in a collapsed <details> above
// the rest. ```python collapsed: the whole block starts closed (combines with
// fold-imports). The copy button (code.js) still copies the whole block.
// Registered after markedHighlight, so this walkTokens runs before it.
const IMPORT_LINE = /^\s*(import\s|from\s+\S+\s+import\s|#|$)/;
marked.use({
  walkTokens(token) {
    if (token.type !== 'code') return;
    const flag = name => new RegExp('(^|\\s)' + name + '(\\s|$)').test(token.lang || '');
    if (flag('collapsed')) token.collapsedLines = token.text.split('\n').length;
    if (!flag('fold-imports')) return;
    const lines = token.text.split('\n');
    let n = 0;
    while (n < lines.length && IMPORT_LINE.test(lines[n])) n++;
    while (n > 0 && !lines[n - 1].trim()) n--;  // trailing blank lines stay visible
    if (!n || n === lines.length) return;
    const lang = token.lang.match(/\S*/)[0];
    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
    token.foldCount = n;
    const imports   = hljs.highlight(lines.slice(0, n).join('\n'), { language }).value;
    token.foldHtml  = isIrt(token.lang) ? colorIrtNames(imports) : imports;
    token.text      = lines.slice(n).join('\n').replace(/^\n+/, '');
  },
  renderer: {
    code(token) {
      if (!token.foldHtml && !token.collapsedLines) return false;
      const cls = 'hljs language-' + token.lang.match(/\S*/)[0];
      const inner = (token.foldHtml
        ? '<details><summary>' + token.foldCount + ' import lines</summary>' +
          '<pre><code class="' + cls + '">' + token.foldHtml + '\n</code></pre></details>'
        : '') +
        '<pre><code class="' + cls + '">' + token.text.replace(/\n$/, '') + '\n</code></pre>';
      return '<div class="code-fold">' + (token.collapsedLines
        ? '<details class="code-collapse"><summary>Show code (' + token.collapsedLines +
          (token.collapsedLines === 1 ? ' line' : ' lines') + ')</summary>' +
          inner + '</details>'
        : inner) + '</div>\n';
    }
  }
});
// LaTeX at build time: $inline$ and $$display$$; CSS/fonts copied to _site/katex/
// Semantic color macros (\cq{...} etc.) map to .m-* classes so colors follow the theme
marked.use(markedKatex({
  throwOnError: false,
  nonStandard: true,
  strict: code => code === 'htmlExtension' ? 'ignore' : 'warn',
  trust: ctx => ctx.command === '\\htmlClass',
  macros: {
    '\\cq':     '\\htmlClass{m-q}{#1}',
    '\\cpost':  '\\htmlClass{m-post}{#1}',
    '\\cprior': '\\htmlClass{m-prior}{#1}',
    '\\clik':   '\\htmlClass{m-lik}{#1}',
    '\\cev':    '\\htmlClass{m-ev}{#1}',
    '\\cpar':   '\\htmlClass{m-par}{#1}',
    '\\cabil':  '\\htmlClass{m-abil}{#1}',
    '\\cdiff':  '\\htmlClass{m-diff}{#1}',
    '\\cdisc':  '\\htmlClass{m-disc}{#1}',
    '\\citem':  '\\htmlClass{m-item}{#1}',
    '\\cann':   '\\htmlClass{m-ann}{#1}',
  },
}));
// The IRT macros also work in prose: \cabil{ability}
marked.use({
  extensions: [{
    name: 'semanticColor',
    level: 'inline',
    start: src => src.match(/\\c(abil|diff|disc|item|ann)\{/)?.index,
    tokenizer(src) {
      const m = src.match(/^\\c(abil|diff|disc|item|ann)\{([^{}]*)\}/);
      if (m) return { type: 'semanticColor', raw: m[0], cls: 'm-' + m[1], tokens: this.lexer.inlineTokens(m[2]) };
    },
    renderer(token) {
      return '<span class="' + token.cls + '">' + this.parser.parseInline(token.tokens) + '</span>';
    }
  }]
});
const KATEX_CSS = 'katex/katex.min.css';
const hasMath = html => html.includes('class="katex');
// Adds the KaTeX stylesheet to <head>; prefix is the path back to the site root
function withKatexCss(html, prefix) {
  return html.replace('</head>', () => '  <link rel="stylesheet" href="' + prefix + KATEX_CSS + '">\n</head>');
}

const SITE_URL  = 'https://wullli.github.io';
const POSTS_DIR = 'posts';
// Posts marked draft: true are listed (badged) with --drafts, used by serve.js.
// Deploys still build their pages, but leave them out of the blog, the series
// chapter lists and the sitemap, and mark them noindex: online, reachable only by URL.
const SHOW_DRAFTS = process.argv.includes('--drafts');

// Load pubs.js globals into this context (pure string functions, no DOM calls)
vm.runInThisContext(fs.readFileSync('./pubs.js', 'utf8'));

const bibRaw  = fs.readFileSync('./publications.bib', 'utf8');
const yamlRaw = fs.readFileSync('./pub_links.yaml',   'utf8');

const entries = parseBibTeX(bibRaw);
const linkMap = parseSimpleYAML(yamlRaw);

function sortedEntries(ents) {
  return ents
    .map((e, i) => ({ e, i }))
    .sort((a, b) => {
      const diff = (parseInt(clean(b.e.entryTags.YEAR), 10) || 0)
                 - (parseInt(clean(a.e.entryTags.YEAR), 10) || 0);
      return diff !== 0 ? diff : a.i - b.i;
    })
    .map(x => x.e);
}

function renderYearGroup(year, ents, startNum) {
  return [
    '<div class="pub-year-group">',
    '  <div class="pub-year-label">' + esc(year) + '</div>',
    ents.map((e, i) => renderEntry(e, linkMap[e.citationKey], startNum + i)).join('\n'),
    '</div>'
  ].join('\n');
}

function renderAllPubs(ents) {
  const byYear = Object.create(null);
  ents.forEach(e => {
    const y = clean(e.entryTags.YEAR) || 'n.d.';
    (byYear[y] = byYear[y] || []).push(e);
  });
  const years = Object.keys(byYear).sort((a, b) => Number(b) - Number(a));
  let idx = 1;
  return years.map(y => {
    const html = renderYearGroup(y, byYear[y], idx);
    idx += byYear[y].length;
    return html;
  }).join('');
}

function renderRecentPubs(ents) {
  const top3 = ents.slice(0, 3);
  let abstractShown = false;
  return top3.map((e, i) => {
    const num = i + 1;
    if (!abstractShown) {
      const abs = clean(e.entryTags.ABSTRACT || '');
      if (abs) {
        abstractShown = true;
        const absTitle  = clean(e.entryTags.TITLE || '');
        const absUrl    = primaryUrl(e.entryTags);
        const absTitleLinked = absUrl
          ? '<a href="' + esc(absUrl) + '" target="_blank" rel="noopener">' + esc(absTitle) + '</a>'
          : esc(absTitle);
        const absHeading =
          '    <p class="pub-abstract-heading"><span class="pub-abstract-title">' + absTitleLinked +
          '</span></p>\n' +
          '    <p class="pub-abstract"><span class="pub-abstract-label">Abstract.</span> ' + esc(abs) + '</p>\n';
        let h = renderEntry(e, linkMap[e.citationKey], num);
        h = h.replace(/    <p class="pub-title">[\s\S]*?<\/p>\n/, absHeading);
        return h;
      }
    }
    return renderEntry(e, linkMap[e.citationKey], num);
  }).join('');
}

function inject(html, startMarker, endMarker, content) {
  const s = html.indexOf(startMarker);
  const e = html.indexOf(endMarker);
  if (s === -1 || e === -1) throw new Error('Marker not found: ' + startMarker);
  return html.slice(0, s + startMarker.length) + content + html.slice(e);
}

// --- Blog posts ---

// Parses a leading "---\nkey: value\n---" block. Returns { meta, body }.
// Indented "- YYYY-MM-DD: text" lines below "changelog:" become meta.changelog.
function parseFrontMatter(src, file) {
  const m = src.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  if (!m) throw new Error(file + ': missing front matter (--- title/date/summary ---)');
  const meta = {};
  let key = '';
  m[1].split(/\r?\n/).forEach(line => {
    const kv = line.match(/^(\w+):\s*(.*)$/);
    if (kv) key = kv[1];
    if (key === 'changelog') {
      if (kv) meta.changelog = [];
      const entry = line.match(/^\s*-\s+(\d{4}-\d{2}-\d{2}):\s*(\S.*)$/);
      if (entry) meta.changelog.push({ date: entry[1], text: entry[2].trim() });
      else if (kv ? kv[2].trim() : line.trim()) {
        throw new Error(file + ': changelog entries need the form "  - YYYY-MM-DD: what changed", got: ' + line);
      }
      return;
    }
    if (kv) meta[kv[1]] = kv[2].replace(/^(["'])(.*)\1$/, '$2').trim();
  });
  return { meta, body: src.slice(m[0].length) };
}

// {% include "name" %} → contents of that file, resolved next to the Markdown
// file. Inserted verbatim, so wrap it in a code fence to show source code.
function expandIncludes(body, file) {
  return body.replace(/^\{%\s*paper\s+["']([^"']+)["']\s+(\d+)\s*%\}$/gm, (_, key, num) => renderPaper(key, num, file))
    .replace(/\{%\s*include\s+["']([^"']+)["']\s*%\}/g, (_, name) => {
    const target = path.join(path.dirname(file), name);
    if (!fs.existsSync(target)) throw new Error(file + ': include not found: ' + target);
    return fs.readFileSync(target, 'utf8').replace(/\n+$/, '');
  });
}

// {% paper "bibkey" %} (numbered by cite.js) → the paper's entry as on the Publications
// page, with the number used in the text. The abstract is left out of the BibTeX, and
// <code> lets the copy button (code.js) find it.
function renderPaper(key, num, file) {
  const entry = entries.find(e => e.citationKey === key);
  if (!entry) throw new Error(file + ': unknown paper key ' + key);
  const { ABSTRACT, ...entryTags } = entry.entryTags;
  return '<div class="post-paper">\n' + renderEntry({ ...entry, entryTags }, linkMap[key], num)
    .replace('<pre>', '<pre><code>').replace('</pre>', '</code></pre>') + '\n</div>';
}

// Reads one Markdown file. Missing date/tags fall back to `defaults` (a series,
// for its chapters).
function loadMarkdown(file, defaults = {}) {
  const { meta, body: raw } = parseFrontMatter(fs.readFileSync(file, 'utf8'), file);
  const body = expandIncludes(cite(raw, file), file);
  if (!meta.title) throw new Error(file + ': front matter needs "title"');
  const date = meta.date || defaults.date;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date || '')) {
    throw new Error(file + ': front matter needs "date: YYYY-MM-DD"');
  }
  const draft = meta.draft === 'true' || !!defaults.draft;
  if (draft && meta.changelog?.length) {
    throw new Error(file + ': a draft cannot have changelog entries, add them after publishing');
  }
  const versions = loadVersions(meta.changelog, date, file);
  return {
    title:   meta.title,
    date,
    versions,
    modified: versions.at(-1).date,
    summary: meta.summary || '',
    tags:    meta.tags ? meta.tags.split(',').map(t => t.trim()).filter(Boolean) : (defaults.tags || []),
    draft:   meta.draft === 'true',
    hidden:  meta.draft === 'true' && !SHOW_DRAFTS,
    html:    marked.parse(body),
    source:  { raw, file }
  };
}

// The first entry is the publication on `date`, followed by the changelog, oldest first.
// Drafts (and chapters of a draft series) have only the first.
function loadVersions(changelog = [], date, file) {
  const versions = [{ date, text: 'First published.' }, ...changelog];
  versions.forEach((v, i) => {
    if (i && v.date < versions[i - 1].date) {
      throw new Error(file + ': changelog must be oldest first and not start before "date" (' + v.date + ')');
    }
  });
  return versions;
}

// Changelog at the end of a post, chapter or one-page view, newest version first.
// Changes on the same day share one version.
function renderChangelog(changes) {
  const days = [...new Set(changes.map(c => c.date))];
  return [
    '        <section class="changelog" aria-label="Changelog">',
    '          <p class="changelog-title">Changelog</p>',
    '          <ol reversed>',
    days.map((day, i) => '            <li><span class="version-num">v' + (i + 1) + '</span>' +
      renderDate(day) + '<span>' + changes.filter(c => c.date === day)
        .map(c => marked.parseInline(c.text)).join('<br>') + '</span></li>').reverse().join('\n'),
    '          </ol>',
    '        </section>'
  ].join('\n');
}

// A series has its own version: 1 is its first publication, and every later change to a
// part, or a part published after the series, adds one (one per day, see renderChangelog).
function seriesVersions(s) {
  const changes = s.chapters.flatMap(c => c.versions
    .filter((v, i) => i > 0 || v.date > s.date)
    .map(v => ({ ...v, text: 'Part ' + c.num + ': ' + v.text })));
  const [first, ...own] = s.versions;
  return [first, ...[...own, ...changes].sort((a, b) => a.date.localeCompare(b.date))];
}

// _ai_statement.md, shown once at the end of every post, chapter and one-page view.
// A series uses posts/<series>/_ai_statement.md if it has one, else posts/_ai_statement.md.
const aiStatementCache = {};
function renderAiStatement(dir = POSTS_DIR) {
  const file = [path.join(dir, '_ai_statement.md'), path.join(POSTS_DIR, '_ai_statement.md')]
    .find(f => fs.existsSync(f));
  if (!file) return '';
  return aiStatementCache[file] ??= '        <footer class="ai-statement">\n' +
    marked.parse(fs.readFileSync(file, 'utf8')) + '        </footer>';
}

// posts/<slug>.md → posts/<slug>.html
function loadPost(f) {
  const slug = f.replace(/\.md$/, '');
  return { kind: 'post', slug, url: POSTS_DIR + '/' + slug + '.html', sortDate: null,
           ...loadMarkdown(path.join(POSTS_DIR, f)) };
}

// posts/<slug>/ holds _series.md (title, date, summary, tags, intro text) and one
// file per chapter, ordered by filename. Builds posts/<slug>.html (overview),
// posts/<slug>/<chapter>.html and posts/<slug>/all.html (every chapter on one page).
function loadSeries(dir) {
  const base = path.join(POSTS_DIR, dir);
  const indexFile = path.join(base, '_series.md');
  if (!fs.existsSync(indexFile)) throw new Error(base + ': series folder needs _series.md');
  const series = loadMarkdown(indexFile);
  const chapters = fs.readdirSync(base)
    .filter(f => f.endsWith('.md') && !f.startsWith('_'))
    .sort()
    .map(f => {
      if (f === 'all.md') throw new Error(base + ': "all" is reserved for the one-page view');
      const slug = f.replace(/\.md$/, '');
      return withSectionIds({ slug, url: POSTS_DIR + '/' + dir + '/' + slug + '.html',
                              ...loadMarkdown(path.join(base, f), series) });
    });
  if (!chapters.length) return null;
  const shown = chapters.filter(c => !c.hidden);
  // A hidden series shows all its chapters; a listed one only its listed chapters
  const hidden = series.hidden || !shown.length;
  const s = withChapters({
    kind: 'series', slug: dir, url: POSTS_DIR + '/' + dir + '.html',
    allUrl: POSTS_DIR + '/' + dir + '/all.html', pdfUrl: POSTS_DIR + '/' + dir + '/' + dir + '.pdf',
    ...series, hidden,
    aiStatement: renderAiStatement(base)
  }, hidden ? chapters : shown);
  // Hidden chapters of a listed series get their pages from a view with every chapter
  s.fullView = hidden || shown.length === chapters.length ? null : withChapters(s, chapters);
  return s;
}

// Gives each h2 of a chapter an id and lists them as `sections` for the contents sidebar
function withSectionIds(c) {
  const sections = [];
  const html = c.html.replace(/<h2>([\s\S]*?)<\/h2>/g, (_, inner) => {
    const title = inner.replace(/<[^>]*>/g, '').trim();
    const base = title.toLowerCase()
      .replace(/&[a-z]+;|&#\d+;/g, '')
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '') || 'section';
    let id = base;
    for (let n = 2; sections.some(x => x.id === id); n++) id = base + '-' + n;
    sections.push({ id, title });
    return '<h2 id="' + id + '">' + inner + '</h2>';
  });
  return { ...c, html, sections };
}

// Copy of series `s` showing `chapters`, numbered from 1
function withChapters(s, chapters) {
  chapters = chapters.map((c, i) => ({ ...c, num: i + 1 }));
  // A new chapter moves the series back to the top of the blog
  return { ...s, chapters, sortDate: chapters.reduce((d, c) => c.date > d ? c.date : d, s.date) };
}

// Posts and series, newest first
function loadEntries() {
  if (!fs.existsSync(POSTS_DIR)) return [];
  return fs.readdirSync(POSTS_DIR, { withFileTypes: true })
    .filter(e => !e.name.startsWith('_') && !e.name.startsWith('.'))
    .map(e => e.isDirectory() ? loadSeries(e.name) : e.name.endsWith('.md') ? loadPost(e.name) : null)
    .filter(Boolean)
    .map(p => ({ ...p, sortDate: p.sortDate || p.date }))
    .sort((a, b) => b.sortDate.localeCompare(a.sortDate));
}

function formatDate(iso) {
  const [y, m, d] = iso.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d))
    .toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
}

function draftBadge(p) {
  return p.draft ? ' <span class="draft-badge">Draft</span>' : '';
}

function partsBadge(s) {
  return ' <span class="series-badge">' + s.chapters.length + ' part' +
    (s.chapters.length === 1 ? '' : 's') + '</span>';
}

function renderTags(tags) {
  if (!tags.length) return '';
  return '<div class="blog-tags">' +
    tags.map(t => '<span class="blog-tag">' + esc(t) + '</span>').join('') + '</div>';
}

function renderDate(iso) {
  return '<time class="post-date" datetime="' + iso + '">' + formatDate(iso) + '</time>';
}

// Numbered chapter list; `current` is highlighted, `summaries` adds each teaser.
// `sections` makes each chapter expandable to its h2 sections (`current` starts open)
// and leaves out draft badges, since the sidebar is narrow.
// `anchors` links within the one-page view, where section ids carry a chapter prefix.
// Links are root-relative like everything else (see renderPage).
function renderChapterList(s, { current = null, summaries = false, anchors = false, sections = false } = {}) {
  const chapterLink = c => '<a href="' + (anchors ? '#chapter-' + c.num : c.url) + '"' +
    (c === current ? ' aria-current="page"' : '') + '>' + esc(c.title) + '</a>' + (sections ? '' : draftBadge(c));
  const sectionHref = (c, sec) => anchors ? '#chapter-' + c.num + '-' + sec.id
                                : (c === current ? '' : c.url) + '#' + sec.id;
  return [
    '<ol class="series-chapters' + (summaries ? ' series-chapters-full' : '') + '">',
    s.chapters.map(c => [
      '  <li' + (c === current ? ' class="current"' : '') + '>',
      sections && c.sections.length ? [
        '    <details class="toc-part"' + (c === current ? ' open' : '') + '>',
        '      <summary>' + chapterLink(c) + '</summary>',
        '      <ul class="toc-sections">',
        c.sections.map(sec =>
          '        <li><a href="' + sectionHref(c, sec) + '">' + sec.title + '</a></li>').join('\n'),
        '      </ul>',
        '    </details>'
      ].join('\n') : '    ' + chapterLink(c),
      summaries && c.summary ? '    <p class="series-summary">' + esc(c.summary) + '</p>' : '',
      '  </li>'
    ].filter(Boolean).join('\n')).join('\n'),
    '</ol>'
  ].join('\n');
}

// Chapter pages and the one-page view: title, sticky sidebar and content in one grid
// (the blog page uses the same grid, see renderBlogContent).
// The sidebar holds the way back, the series contents, the keywords and a link to the
// other view of the series (one page or overview); on narrow
// screens it sits between title and content. theme.js handles the collapse button.
const SIDEBAR_ICON = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="none" ' +
  'stroke="currentColor" stroke-width="1.3"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/>' +
  '<path d="M10 2.5v11"/></svg>';

const SIDEBAR_TOGGLE = '<button type="button" class="toc-toggle" aria-expanded="true" aria-label="Hide sidebar" ' +
  'title="Hide sidebar">' + SIDEBAR_ICON + '</button>';

function renderTocLayout(s, { head, heading, links, tags, listOpts }, content) {
  return [
    '        <div class="toc-layout">',
    '          <header class="toc-head">',
    head.filter(Boolean).join('\n'),
    '          </header>',
    '          <nav class="post-index toc-side" aria-label="Series">',
    '            <div class="toc-bar">',
    '              <a class="toc-back" href="blog.html">&larr; All posts</a>',
    '              ' + SIDEBAR_TOGGLE,
    '            </div>',
    '            <div class="toc-body">',
    '              <h2' + (heading.startsWith('<a') ? ' class="toc-series"' : '') + '>' + heading + '</h2>',
    renderChapterList(s, { ...listOpts, sections: true }),
    tags.length ? '              <h2 class="toc-keywords">Keywords</h2>\n              ' + renderTags(tags) : '',
    '              <p class="series-all">' + links + '</p>',
    '            </div>',
    '          </nav>',
    '          <div class="toc-main">',
    content.filter(Boolean).join('\n'),
    '          </div>',
    '        </div>'
  ].filter(Boolean).join('\n');
}

function renderSeriesActions(s) {
  return '<p class="series-actions"><a href="' + s.chapters[0].url + '">Start reading &rarr;</a>' +
    ' &middot; <a href="' + s.allUrl + '">Read the whole series on one page</a></p>';
}

// Intro text, chapter list and reading options of the overview page
function renderSeriesOverview(s) {
  return [
    s.html.trim() ? '<div class="post-body">\n' + s.html + '</div>' : '',
    '<h2 class="series-heading">Chapters</h2>',
    renderChapterList(s, { summaries: true }),
    renderSeriesActions(s)
  ].filter(Boolean).join('\n');
}

// Previous/next links at the end of a chapter; the last one leads back to the overview
function renderChapterNav(s, c) {
  const prev = s.chapters[c.num - 2];
  const next = s.chapters[c.num];
  const navLink = (ch, cls, label) => ch
    ? '  <a class="' + cls + '" href="' + ch.url + '"><span class="series-nav-label">' + label +
      '</span>' + esc(ch.title) + '</a>'
    : '';
  return [
    '        <nav class="series-nav" aria-label="Chapter navigation">',
    navLink(prev, 'prev', '&larr; Previous'),
    next ? navLink(next, 'next', 'Next &rarr;')
         : '  <a class="next" href="' + s.url + '"><span class="series-nav-label">End of series</span>' +
           'Back to overview</a>',
    '        </nav>'
  ].filter(Boolean).join('\n');
}

// Sidebar with all posts and the chapters of each series; `current` (a post or chapter)
// is the one being shown in full.
function renderPostIndex(posts, current) {
  return [
    '        <aside class="post-index toc-side" aria-label="All posts">',
    '          <div class="toc-bar">',
    '            <h2>All posts</h2>',
    '            ' + SIDEBAR_TOGGLE,
    '          </div>',
    '          <ul class="toc-body">',
    posts.map(p => [
      '            <li' + (p === current ? ' class="current"' : '') + '>',
      '              <a href="' + p.url + '"' + (p === current ? ' aria-current="page"' : '') + '>' +
        esc(p.title) + '</a>' + (p.kind === 'series' ? partsBadge(p) : '') + draftBadge(p),
      '              ' + renderDate(p.sortDate),
      p.kind === 'series' ? renderChapterList(p, { current }) : '',
      '            </li>'
    ].filter(Boolean).join('\n')).join('\n'),
    '          </ul>',
    '        </aside>'
  ].join('\n');
}

// Newest chapter of a series; of several with the same date, the last one
function latestChapter(s) {
  return s.chapters.reduce((latest, c) => c.date >= latest.date ? c : latest);
}

// Blog page: newest post (or newest chapter of the newest series) in full, with an
// index of all posts beside it (between title and text on narrow screens). Bodies use root-relative
// paths, so they work as-is on blog.html.
function renderBlogContent(posts) {
  if (!posts.length) return '\n      <p class="blog-intro">No posts yet.</p>\n      ';
  const series = posts[0].kind === 'series' ? posts[0] : null;
  const latest = series ? latestChapter(series) : posts[0];
  return [
    '',
    '      <article class="post">',
    '      <div class="toc-layout">',
    '        <header class="toc-head">',
    series ? '          <p class="series-kicker">Part ' + latest.num + ' of ' + series.chapters.length +
             ' in <a href="' + series.url + '">' + esc(series.title) + '</a></p>' : '',
    '          <h1><a href="' + latest.url + '">' + esc(latest.title) + '</a>' + draftBadge(latest) + '</h1>',
    '          ' + renderDate(latest.date),
    '          ' + renderTags(latest.tags),
    '        </header>',
    renderPostIndex(posts, latest),
    '        <div class="toc-main">',
    '          <div class="post-body">\n' + latest.html + '\n          </div>',
    series ? renderChapterNav(series, latest) : '',
    '        </div>',
    '      </div>',
    '      </article>',
    '      '
  ].filter(Boolean).join('\n');
}

// Post pages drop the name, affiliations and avatar from the header; they reappear
// as an author card at the end of the post, before the AI statement (if any) and changelog.
function moveAuthorToPostEnd(html) {
  // Same name/affiliation markup as the header, superscripts included
  const nameSup = (html.match(/class="brand-name-link">[\s\S]*?<\/a>(<sup>[\s\S]*?<\/sup>)/) || [, ''])[1];
  const aff = html.match(/<span class="brand-affiliations">([\s\S]*?)<\/span>/);
  const affiliations = aff ? aff[1].trim().split(/\s*<br>\s*/) : [];
  const avatar = (html.match(/<div class="avatar-slot">([\s\S]*?)<\/div>/) || [, ''])[1];
  html = html
    .replace(/\s*<div class="brand-name">[\s\S]*?<\/ul>\s*<\/div>/, '')
    .replace(/\s*<span class="brand-affiliations">[\s\S]*?<\/span>/, '')
    .replace(/\s*<div class="avatar-slot">[\s\S]*?<\/div>/, '')
    .replace('<header class="site-nav">', '<header class="site-nav site-nav-minimal">');
  const card = [
    '        <aside class="post-author" aria-label="Author">',
    '          ' + avatar,
    '          <div class="post-author-text">',
    '            <span><a href="index.html" class="post-author-name"><strong>Pascal</strong> Wullschleger</a>' + nameSup + '</span>',
    affiliations.map(a => '            <span class="post-author-aff">' + a + '</span>').join('\n'),
    '          </div>',
    '        </aside>'
  ].filter(Boolean).join('\n') + '\n';
  const next = html.match(/ *<footer class="ai-statement">| *<section class="changelog"| *<\/article>/)[0];
  return html.replace(next, () => card + next);
}

// Link previews: the first figure of a page on a white 1200x630 card. Social sites do not
// show SVGs, so renderPreview makes a PNG of every figure collected here.
const PREVIEW_DIR = 'images/previews';
const PREVIEW_SIZE = { width: 1200, height: 630 };
const previewFigures = new Set();

const previewUrl = figure => PREVIEW_DIR + '/' + path.basename(figure).replace(/\.\w+$/, '') + '.png';

function firstFigure(html) {
  const [, src, alt] = html.match(/<img src="(images\/[^"]+)" alt="([^"]*)"/) || [];
  return src && { src, alt };
}

// Search/social metadata for a blog page: keywords, Open Graph article tags,
// and schema.org JSON-LD (BlogPosting, or a Blog for a series overview, linked
// to its series via isPartOf so search engines see chapters as one work).
function renderArticleMeta(page, url) {
  const tags = page.tags || [];
  const author = { '@type': 'Person', name: 'Pascal Wullschleger', url: SITE_URL + '/' };
  const figure = firstFigure(page.figureHtml || page.main);
  const image = figure && SITE_URL + '/' + previewUrl(figure.src);
  if (figure) previewFigures.add(figure.src);
  const ld = {
    '@context': 'https://schema.org',
    '@type': page.type === 'series' ? 'Blog' : 'BlogPosting',
    headline: page.title,
    description: page.desc,
    image,
    url,
    mainEntityOfPage: url,
    datePublished: page.date,
    dateModified: page.modified || page.date,
    author,
    keywords: tags.join(', '),
    inLanguage: 'en'
  };
  if (page.series) {
    ld.isPartOf = { '@type': 'Blog', name: page.series.title, url: SITE_URL + '/' + page.series.url };
    if (page.part) ld.position = page.part;
  }
  return [
    '  <meta property="og:site_name" content="Pascal Wullschleger">',
    ...(figure ? [
      '  <meta property="og:image" content="' + image + '">',
      '  <meta property="og:image:width" content="' + PREVIEW_SIZE.width + '">',
      '  <meta property="og:image:height" content="' + PREVIEW_SIZE.height + '">',
      '  <meta property="og:image:alt" content="' + figure.alt + '">',
      '  <meta name="twitter:card" content="summary_large_image">'
    ] : ['  <meta name="twitter:card" content="summary">']),
    tags.length ? '  <meta name="keywords" content="' + esc(tags.join(', ')) + '">' : '',
    page.date ? '  <meta property="article:published_time" content="' + page.date + '">' : '',
    page.modified ? '  <meta property="article:modified_time" content="' + page.modified + '">' : '',
    '  <meta property="article:author" content="Pascal Wullschleger">',
    page.series ? '  <meta property="article:section" content="' + esc(page.series.title) + '">' : '',
    ...tags.map(t => '  <meta property="article:tag" content="' + esc(t) + '">'),
    '  <script type="application/ld+json">' + JSON.stringify(ld).replace(/</g, '\\u003c') + '</script>',
    ''
  ].filter(Boolean).join('\n') + '\n';
}

// Builds a page from blog.html: swaps head metadata and <main> content, and
// prefixes relative URLs with ../ per directory level below the site root.
function renderPage(template, page) {
  const desc = esc(page.desc);
  const url  = SITE_URL + '/' + page.url;
  // Function replacers so "$" in post content isn't treated as a pattern
  const setAttr = (h, prefix, value) =>
    h.replace(new RegExp('(' + prefix + ')[^"]*'), (_, pre) => pre + value);
  let html = template.replace(/<title>[\s\S]*?<\/title>/,
    () => '<title>' + esc(page.title) + ' - Pascal Wullschleger</title>');
  html = setAttr(html, '<meta name="description" content="', desc);
  html = setAttr(html, '<link rel="canonical" href="', url);
  html = setAttr(html, '<meta property="og:type" content="', 'article');
  html = setAttr(html, '<meta property="og:title" content="', esc(page.title));
  html = setAttr(html, '<meta property="og:description" content="', desc);
  html = setAttr(html, '<meta property="og:url" content="', url);
  html = html.replace('</head>', () => renderArticleMeta(page, url) + '</head>');
  if (page.hidden || page.noindex) html = html.replace('</head>', () => '  <meta name="robots" content="noindex">\n</head>');
  html = html.replace(/<main>[\s\S]*<\/main>/, () => [
    '<main>',
    '    <div class="container">',
    '      <article class="post">',
    page.main,
    '      </article>',
    '    </div>',
    '  </main>'
  ].join('\n'));
  html = moveAuthorToPostEnd(html);
  const prefix = '../'.repeat(page.url.split('/').length - 1);
  html = html.replace(/\b(href|src)="(?![a-z][a-z0-9+.-]*:|\/|#)([^"]*)"/gi,
    (_, attr, ref) => attr + '="' + prefix + ref + '"');
  return hasMath(page.main) ? withKatexCss(html, prefix) : html;
}

function renderPostPage(template, p) {
  return renderPage(template, { hidden: p.hidden, url: p.url, title: p.title, desc: p.summary || p.title,
                                date: p.date, modified: p.modified, tags: p.tags, main: [
    '        <p class="post-back"><a href="blog.html">&larr; All posts</a></p>',
    '        <h1>' + esc(p.title) + draftBadge(p) + '</h1>',
    '        ' + renderDate(p.date),
    '        ' + renderTags(p.tags),
    '        <div class="post-body">',
    p.html,
    '        </div>',
    renderAiStatement(),
    renderChangelog(p.versions)
  ].filter(Boolean).join('\n') });
}

function renderSeriesPage(template, s) {
  return renderPage(template, { hidden: s.hidden, url: s.url, title: s.title, desc: s.summary || s.title,
                                date: s.date, modified: s.sortDate, tags: s.tags, type: 'series',
                                figureHtml: s.chapters.map(c => c.html).join(''), main: [
    '        <p class="post-back"><a href="blog.html">&larr; All posts</a></p>',
    '        <p class="series-kicker">Series' + partsBadge(s) + '</p>',
    '        <h1>' + esc(s.title) + draftBadge(s) + '</h1>',
    '        ' + renderDate(s.date),
    '        ' + renderTags(s.tags),
    renderSeriesOverview(s)
  ].join('\n') });
}

function renderChapterPage(template, s, c) {
  return renderPage(template, {
    hidden: s.hidden || c.hidden, url: c.url, title: c.title + ' · ' + s.title, desc: c.summary || s.summary || c.title,
    date: c.date, modified: c.modified, tags: c.tags, series: s, part: c.num,
    main: [
      renderTocLayout(s, {
        head: ['        <h1>' + esc(c.title) + draftBadge(c) + '</h1>', '        ' + renderDate(c.date)],
        heading: '<a href="' + s.url + '">' + esc(s.title) + '</a>',
        links: '<a href="' + s.allUrl + '">Read the whole series on one page</a>',
        tags: c.tags, listOpts: { current: c }
      }, [
        '        <div class="post-body">',
        c.html,
        '        </div>',
        s.aiStatement,
        renderChangelog(c.versions),
        renderChapterNav(s, c)
      ])
    ].filter(Boolean).join('\n')
  });
}

const PDF_ICON = '<svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true" fill="none" ' +
  'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">' +
  '<path d="M4.5 9.5V3.5a1.5 1.5 0 0 1 1.5-1.5h8.5l5 5v2.5M14.5 2v5h5M4.5 20.5a1.5 1.5 0 0 0 1.5 1.5h12a1.5 1.5 0 0 0 1.5-1.5"/>' +
  '<path d="M4 18v-5.5h1.7a1.6 1.6 0 0 1 0 3.2H4M10.2 12.5v5.5h1.3a2.4 2.4 0 0 0 2.4-2.4v-.7a2.4 2.4 0 0 0-2.4-2.4zM17 18v-5.5h3.2M17 15.2h2.6"/></svg>';

// One-page view: chapter titles become h2, so each chapter's headings move down a level.
// Citations are numbered across the whole series and listed once at the end.
// Always noindex and not in the sitemap: it repeats the chapters and would compete with them in search.
function renderSeriesAllPage(template, series) {
  const demote = html => html.replace(/<(\/?)h([2-5])\b/g, (_, slash, n) => '<' + slash + 'h' + (+n + 1));
  const citations = citer('ref-' + series.slug);
  const s = { ...series, chapters: series.chapters.map(c => ({ ...c, ...withSectionIds({
    html: marked.parse(expandIncludes(citations.link(c.source.raw, c.source.file), c.source.file))
  }) })) };
  const bibliography = citations.references();
  return renderPage(template, {
    hidden: s.hidden, noindex: true, url: s.allUrl, title: s.title + ' (all chapters)', desc: s.summary || s.title,
    date: s.date, modified: s.sortDate, tags: s.tags, series: s,
    main: [
      renderTocLayout(s, {
        head: [
          '        <div class="title-row"><h1>' + esc(s.title) + draftBadge(s) + '</h1>' +
            '<a class="pdf-download" href="' + s.pdfUrl + '" download aria-label="Download PDF" title="Download PDF">' +
            PDF_ICON + '</a></div>',
          '        <p class="print-byline">Pascal Wullschleger</p>',
          '        ' + renderDate(s.date),
          '        <p class="print-source">Online version: <a href="' + SITE_URL + '/' + s.allUrl + '">' +
            SITE_URL + '/' + s.allUrl + '</a></p>'
        ],
        heading: 'Contents',
        links: '<a href="' + s.url + '">Series overview</a>',
        tags: s.tags, listOpts: { anchors: true }
      }, [
        s.chapters.map(c => [
          '        <section class="series-chapter" id="chapter-' + c.num + '">',
          '          <h2 class="chapter-title"><span class="chapter-num">Part ' + c.num + '</span>' +
            esc(c.title) + draftBadge(c) + '</h2>',
          '          <div class="post-body">',
          demote(c.html.replace(/<h2 id="/g, '<h2 id="chapter-' + c.num + '-')),
          '          </div>',
          '        </section>'
        ].join('\n')).join('\n'),
        bibliography && [
          '        <section class="series-chapter" id="references">',
          '          <h2 class="chapter-title">References</h2>',
          '          <div class="post-body">',
          bibliography,
          '          </div>',
          '        </section>'
        ].join('\n'),
        s.aiStatement,
        renderChangelog(seriesVersions(s))
      ])
    ].filter(Boolean).join('\n')
  });
}

// TikZ figures: images/tikz/<name>.tex (standalone documents) → _site/images/<name>.svg,
// so posts reference them as images/<name>.svg. Rendered with latex + dvisvgm and
// cached in .tikz-cache/ by content hash; LaTeX only runs for changed figures.
// Files starting with _ are shared includes (the preamble), not figures.
const TIKZ_DIR   = path.join('images', 'tikz');
const TIKZ_CACHE = '.tikz-cache';

function run(cmd, args, cwd) {
  const r = spawnSync(cmd, args, { cwd, encoding: 'utf8' });
  if (r.error) throw new Error(cmd + ' failed: ' + r.error.message + ' (is TeX Live installed?)');
  if (r.status !== 0) throw new Error(cmd + ' ' + args.join(' ') + ' failed:\n' + (r.stdout + r.stderr).slice(-3000));
}

function renderTikz(destDir) {
  if (!fs.existsSync(TIKZ_DIR)) return 0;
  const files = fs.readdirSync(TIKZ_DIR).sort();
  // Includes are part of every hash, so editing the preamble re-renders all figures
  const shared = files.filter(f => f.startsWith('_')).map(f => fs.readFileSync(path.join(TIKZ_DIR, f)));
  const figures = files.filter(f => f.endsWith('.tex') && !f.startsWith('_'));
  fs.mkdirSync(TIKZ_CACHE, { recursive: true });
  fs.mkdirSync(destDir, { recursive: true });
  const keep = new Set();
  figures.forEach(f => {
    const name = f.replace(/\.tex$/, '');
    const hash = crypto.createHash('sha256')
      .update(Buffer.concat([...shared, fs.readFileSync(path.join(TIKZ_DIR, f))]))
      .digest('hex').slice(0, 16);
    const cached = name + '-' + hash + '.svg';
    keep.add(cached);
    if (!fs.existsSync(path.join(TIKZ_CACHE, cached))) {
      console.log('Rendering ' + path.join(TIKZ_DIR, f));
      // Work dir inside the cache so the final rename is atomic (serve.js may build concurrently)
      const tmp = path.resolve(fs.mkdtempSync(path.join(TIKZ_CACHE, 'tmp-')));
      try {
        run('latex', ['-interaction=nonstopmode', '-halt-on-error', '-output-directory=' + tmp, f], TIKZ_DIR);
        // --no-fonts turns glyphs into paths; papersize keeps standalone's border
        run('dvisvgm', ['--no-fonts', '--bbox=papersize', '--verbosity=1',
                        '-o', path.join(tmp, name + '.svg'), path.join(tmp, name + '.dvi')]);
        fs.renameSync(path.join(tmp, name + '.svg'), path.join(TIKZ_CACHE, cached));
      } finally {
        fs.rmSync(tmp, { recursive: true, force: true });
      }
    }
    fs.copyFileSync(path.join(TIKZ_CACHE, cached), path.join(destDir, name + '.svg'));
  });
  fs.readdirSync(TIKZ_CACHE).forEach(f => {
    if (f.endsWith('.svg') && !keep.has(f)) fs.rmSync(path.join(TIKZ_CACHE, f), { force: true });
  });
  return figures.length;
}

// PNG card of a figure for link previews, cached in .preview-cache/ by a hash of the
// figure and the card markup.
const PREVIEW_CACHE = '.preview-cache';

function renderPreview(figure) {
  const image = fs.readFileSync(path.join(outDir, figure));
  const copy = 'figure' + path.extname(figure);
  const card = '<!DOCTYPE html><style>body{margin:0;background:#fff}' +
    'img{display:block;box-sizing:border-box;width:' + PREVIEW_SIZE.width + 'px;height:' + PREVIEW_SIZE.height +
    'px;padding:40px;object-fit:contain}</style><img src="' + copy + '">';
  const hash = crypto.createHash('sha256').update(card).update(image).digest('hex').slice(0, 16);
  const name = path.basename(previewUrl(figure), '.png');
  const cached = path.join(PREVIEW_CACHE, name + '-' + hash + '.png');
  fs.mkdirSync(PREVIEW_CACHE, { recursive: true });
  if (!fs.existsSync(cached)) {
    console.log('Rendering ' + previewUrl(figure));
    const tmp = path.resolve(fs.mkdtempSync(path.join(PREVIEW_CACHE, 'tmp-')));
    try {
      fs.writeFileSync(path.join(tmp, copy), image);
      fs.writeFileSync(path.join(tmp, 'card.html'), card);
      run(findChrome(), ['--headless', '--disable-gpu', '--user-data-dir=' + path.join(tmp, 'profile'),
                         '--hide-scrollbars', '--force-device-scale-factor=1',
                         '--window-size=' + PREVIEW_SIZE.width + ',' + PREVIEW_SIZE.height,
                         '--screenshot=' + path.join(tmp, 'out.png'), pathToFileURL(path.join(tmp, 'card.html')).href]);
      fs.renameSync(path.join(tmp, 'out.png'), cached);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    }
    fs.readdirSync(PREVIEW_CACHE).forEach(f => {
      if (f.endsWith('.png') && f.slice(0, -21) === name && f !== path.basename(cached)) {
        fs.rmSync(path.join(PREVIEW_CACHE, f), { force: true });
      }
    });
  }
  const dest = path.join(outDir, previewUrl(figure));
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(cached, dest);
}

// PDF of a series: its one-page view printed with headless Chrome, styled by the
// @media print rules in style.css. Cached in .pdf-cache/ by a hash of the page, the
// stylesheet and the images, so Chrome only runs when one of them changed.
const PDF_CACHE = '.pdf-cache';
const CHROME_NAMES = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'];

function findChrome() {
  const found = [process.env.CHROME_PATH, ...CHROME_NAMES]
    .find(cmd => cmd && spawnSync(cmd, ['--version']).status === 0);
  if (!found) throw new Error('Series PDFs and link previews need Chrome or Chromium (set CHROME_PATH if it is not on the PATH)');
  return found;
}

function renderSeriesPdf(page, pdfUrl) {
  const pageDir = path.join(outDir, path.dirname(page.url));
  // Links to other pages must work outside the site; #anchors stay inside the PDF
  const html = page.html.replace(/(<a\b[^>]*?\bhref=")(?![a-z][a-z0-9+.-]*:|#)([^"]*)"/gi,
    (_, pre, ref) => pre + esc(new URL(ref, SITE_URL + '/' + page.url).href) + '"');
  const hash = crypto.createHash('sha256').update(html).update(fs.readFileSync(path.join(outDir, 'style.css')));
  [...html.matchAll(/<img\b[^>]*?\bsrc="(?![a-z][a-z0-9+.-]*:)([^"]+)"/gi)]
    .map(m => path.join(pageDir, m[1])).filter(f => fs.existsSync(f))
    .forEach(f => hash.update(fs.readFileSync(f)));
  const name = path.basename(pdfUrl, '.pdf');
  const cached = path.join(PDF_CACHE, name + '-' + hash.digest('hex').slice(0, 16) + '.pdf');
  fs.mkdirSync(PDF_CACHE, { recursive: true });
  if (!fs.existsSync(cached)) {
    console.log('Printing ' + pdfUrl);
    const tmp = path.resolve(fs.mkdtempSync(path.join(PDF_CACHE, 'tmp-')));
    const source = path.join(pageDir, '.print-' + process.pid + '.html');  // next to the page, so relative paths resolve
    try {
      fs.writeFileSync(source, html);
      run(findChrome(), ['--headless', '--disable-gpu', '--user-data-dir=' + path.join(tmp, 'profile'),
                         '--no-pdf-header-footer', '--generate-pdf-document-outline', '--virtual-time-budget=10000',
                         '--print-to-pdf=' + path.join(tmp, 'out.pdf'), pathToFileURL(path.resolve(source)).href]);
      // Another build deletes _site, and Chrome then prints an error page without failing
      if (!fs.existsSync(source)) throw new Error(pdfUrl + ': another build ran at the same time, build again');
      fs.renameSync(path.join(tmp, 'out.pdf'), cached);
    } finally {
      fs.rmSync(source, { force: true });
      fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    }
    fs.readdirSync(PDF_CACHE).forEach(f => {
      if (f.endsWith('.pdf') && f.slice(0, -21) === name && f !== path.basename(cached)) {
        fs.rmSync(path.join(PDF_CACHE, f), { force: true });
      }
    });
  }
  fs.copyFileSync(cached, path.join(outDir, pdfUrl));
}

const sorted = sortedEntries(entries);
const posts  = loadEntries();

// Copy source to _site/
const outDir = '_site';
if (fs.existsSync(outDir)) fs.rmSync(outDir, { recursive: true });
fs.mkdirSync(outDir);

const skip = new Set(['_site', 'node_modules', '.git', 'build.js', 'Makefile',
                      'package.json', 'package-lock.json', '.github', 'serve.js', POSTS_DIR]);
fs.readdirSync('.').forEach(f => {
  if (skip.has(f) || f.startsWith('.')) return;
  // TikZ sources stay out of the site; renderTikz writes their SVGs
  fs.cpSync(f, path.join(outDir, f), { recursive: true, filter: src => src !== TIKZ_DIR });
});
const figureCount = renderTikz(path.join(outDir, 'images'));

// Patch publications.html
let pubsHtml = fs.readFileSync(path.join(outDir, 'publications.html'), 'utf8');
pubsHtml = inject(pubsHtml, '<!-- PUBS_STATIC_START -->', '<!-- PUBS_STATIC_END -->', renderAllPubs(sorted));
fs.writeFileSync(path.join(outDir, 'publications.html'), pubsHtml);

// Patch index.html
let indexHtml = fs.readFileSync(path.join(outDir, 'index.html'), 'utf8');
indexHtml = inject(indexHtml, '<!-- PUBS_RECENT_START -->', '<!-- PUBS_RECENT_END -->', renderRecentPubs(sorted));
const citeNums = citeNumbers(sorted);
indexHtml = indexHtml.replace(/<a class="cite-ref" data-cite="([^"]+)"><\/a>/g, (_, key) => {
  if (!citeNums[key]) throw new Error('index.html cites unknown publication key: ' + key);
  const ref = citeRefAttrs(key, citeNums);
  return '<a class="cite-ref" data-cite="' + esc(key) + '" href="' + esc(ref.href) + '">' + esc(ref.text) + '</a>';
});
// Show more-link (build makes it immediately visible)
indexHtml = indexHtml.replace(
  /(<a href="publications\.html" class="more-link" id="more-link") style="display:none"/,
  '$1'
);
fs.writeFileSync(path.join(outDir, 'index.html'), indexHtml);

// KaTeX stylesheet + fonts (only linked from pages that contain math)
const katexDist = path.join(path.dirname(require.resolve('katex/package.json')), 'dist');
fs.mkdirSync(path.join(outDir, 'katex'));
fs.copyFileSync(path.join(katexDist, 'katex.min.css'), path.join(outDir, KATEX_CSS));
fs.cpSync(path.join(katexDist, 'fonts'), path.join(outDir, 'katex', 'fonts'), { recursive: true });

// Blog: post/series/chapter pages, post list, sitemap
const blogTemplate = fs.readFileSync('blog.html', 'utf8');
const pages = [];  // { url, html, lastmod, hidden, noindex, pdfUrl }
posts.forEach(p => {
  if (p.kind === 'post') {
    pages.push({ url: p.url, html: renderPostPage(blogTemplate, p), lastmod: p.modified, hidden: p.hidden });
    return;
  }
  pages.push({ url: p.url, html: renderSeriesPage(blogTemplate, p), lastmod: p.sortDate, hidden: p.hidden });
  p.chapters.forEach(c => {
    pages.push({ url: c.url, html: renderChapterPage(blogTemplate, p, c), lastmod: c.modified,
                 hidden: p.hidden || c.hidden });
  });
  if (p.fullView) p.fullView.chapters.filter(c => c.hidden).forEach(c => {
    pages.push({ url: c.url, html: renderChapterPage(blogTemplate, p.fullView, c), lastmod: c.date, hidden: true });
  });
  pages.push({ url: p.allUrl, html: renderSeriesAllPage(blogTemplate, p), lastmod: p.sortDate, hidden: p.hidden,
               noindex: true, pdfUrl: p.pdfUrl });
});
pages.forEach(pg => {
  const file = path.join(outDir, pg.url);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, pg.html);
});
previewFigures.forEach(renderPreview);
pages.filter(pg => pg.pdfUrl).forEach(pg => renderSeriesPdf(pg, pg.pdfUrl));

let blogHtml = fs.readFileSync(path.join(outDir, 'blog.html'), 'utf8');
const listed = posts.filter(p => !p.hidden);
const blogContent = renderBlogContent(listed);
blogHtml = inject(blogHtml, '<!-- POSTS_START -->', '<!-- POSTS_END -->', blogContent);
if (hasMath(blogContent)) blogHtml = withKatexCss(blogHtml, '');
fs.writeFileSync(path.join(outDir, 'blog.html'), blogHtml);

let sitemap = fs.readFileSync(path.join(outDir, 'sitemap.xml'), 'utf8');
sitemap = sitemap.replace('</urlset>', () => pages.filter(pg => !pg.hidden && !pg.noindex).map(pg => [
  '  <url>',
  '    <loc>' + SITE_URL + '/' + pg.url + '</loc>',
  '    <lastmod>' + pg.lastmod + '</lastmod>',
  '    <priority>0.6</priority>',
  '  </url>\n'
].join('\n')).join('') + '</urlset>');
fs.writeFileSync(path.join(outDir, 'sitemap.xml'), sitemap);

console.log('Built ' + entries.length + ' publications, ' + listed.length + ' posts/series (' +
            (posts.length - listed.length) + ' unlisted drafts), ' +
            pages.length + ' blog pages (' + pages.filter(pg => pg.hidden).length + ' unlisted), ' + figureCount + ' TikZ figures → _site/');
