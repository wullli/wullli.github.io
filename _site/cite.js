'use strict';

// Citations in post Markdown: [@key] or [@a; @b] → IEEE numbers in order of first
// use, linked to a References section appended to the post. Keys come from
// publications.bib and refs.bib; an unknown key fails the build.

const fs   = require('fs');
const path = require('path');
const { Cite, plugins } = require('@citation-js/core');
require('@citation-js/plugin-bibtex');
require('@citation-js/plugin-csl');

const BIB_FILES = ['publications.bib', 'refs.bib'];
const STYLE = 'ieee';
plugins.config.get('@csl').styles.add(STYLE, fs.readFileSync(path.join(__dirname, 'csl', 'ieee.csl'), 'utf8'));

// citation-js drops eprint/archiveprefix, so arXiv ids are read from the raw entries
function arxivIds(text) {
  return new Map(plugins.input.chain(text, { target: '@biblatex/entries+list' })
    .filter(e => /^arxiv$/i.test(e.properties.archiveprefix || '') && e.properties.eprint)
    .map(e => [e.label, e.properties.eprint]));
}

function loadLibrary() {
  const library = new Map();
  for (const file of BIB_FILES.filter(f => fs.existsSync(f))) {
    const text = fs.readFileSync(file, 'utf8');
    const arxiv = arxivIds(text);
    for (const item of new Cite(text).data) {
      if (library.has(item.id)) throw new Error(file + ': duplicate citation key ' + item.id);
      const id = arxiv.get(item.id);
      library.set(item.id, id ? { ...item, type: 'article', number: 'arXiv:' + id } : item);
    }
  }
  return library;
}

let library;
const CITATION = /\[(@[^\s;\]]+(?:\s*;\s*@[^\s;\]]+)*)\]/g;
// {% paper "key" %} gets its citation number here; build.js renders the box
const PAPER = /^(\{%\s*paper\s+["']([^"']+)["'])\s*%\}$/gm;
const CODE = /(^(?:```|~~~)[\s\S]*?^(?:```|~~~)[ \t]*$|`[^`\n]+`)/m;

function linkUrls(html) {
  return html.replace(/https?:\/\/[^\s<"]+[^\s<".,;]/g, url => '<a href="' + url + '">' + url + '</a>');
}

// One numbering shared by every text passed to `link`; `references` renders the list.
function citer(prefix) {
  library ??= loadLibrary();
  const order = [];
  const number = (key, file) => {
    if (!library.has(key)) throw new Error(file + ': unknown citation key @' + key);
    if (!order.includes(key)) order.push(key);
    return order.indexOf(key) + 1;
  };
  const link = (markdown, file) => markdown.split(CODE).map((part, i) => i % 2 ? part : part.replace(CITATION, (_, keys) =>
    keys.split(';').map(k => {
      const n = number(k.trim().slice(1), file);
      return '<a class="cite-ref" href="#' + prefix + '-' + n + '">[' + n + ']</a>';
    }).join(', ')
  ).replace(PAPER, (_, tag, key) => tag + ' ' + number(key, file) + ' %}')).join('');
  const references = () => order.length ? new Cite(order.map(k => library.get(k)))
    .format('bibliography', { format: 'html', template: STYLE, lang: 'en-US' })
    .replace(/data-csl-entry-id="([^"]+)"/g, (m, key) => 'id="' + prefix + '-' + (order.indexOf(key) + 1) + '" ' + m)
    .replace(/<div class="csl-right-inline">([\s\S]*?)<\/div>/g, (_, entry) =>
      '<div class="csl-right-inline">' + linkUrls(entry) + '</div>')
    .replace(/class="csl-bib-body"/, 'class="csl-bib-body references"')
    .trim() : '';
  return { link, references };
}

// Links the citations of one post and appends its References section
function cite(markdown, file) {
  const c = citer('ref-' + path.basename(file, '.md').replace(/[^\w-]+/g, '-'));
  const body = c.link(markdown, file);
  const bibliography = c.references();
  return bibliography ? body.replace(/\s*$/, '\n\n## References\n\n' + bibliography + '\n') : markdown;
}

module.exports = { cite, citer };
