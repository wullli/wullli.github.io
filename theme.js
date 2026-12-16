/* Init immediately in <head> to avoid flash */
(function () {
  var theme = (function () { try { return localStorage.getItem('theme') || 'light'; } catch (e) { return 'light'; } }());
  document.documentElement.setAttribute('data-theme', theme);

  var ACCENTS = {
    jade:       { dot: '#2f9e78',
      light: { accent: '#038461', 'accent-muted': '#93cdb5', 'accent-dark': '#017354', 'link-vis': '#017354' },
      dark:  { accent: '#4fb892', 'accent-muted': '#1a4636', 'accent-dark': '#72d3b0', 'link-vis': '#3f9e7c' } },
    sapphire:   { dot: '#2a7fd4',
      light: { accent: '#0474d9', 'accent-muted': '#90b8e8', 'accent-dark': '#0265bf', 'link-vis': '#0265bf' },
      dark:  { accent: '#5a9fe0', 'accent-muted': '#1a3a5a', 'accent-dark': '#78b8f0', 'link-vis': '#4a8fd0' } },
    terracotta: { dot: '#c05a38',
      light: { accent: '#d04403', 'accent-muted': '#e09a80', 'accent-dark': '#b63b03', 'link-vis': '#b63b03' },
      dark:  { accent: '#e07858', 'accent-muted': '#5a2818', 'accent-dark': '#f09070', 'link-vis': '#c06040' } }
  };

  window._ACCENTS = ACCENTS;
  window._currentAccent = (function () {
    try {
      var stored = localStorage.getItem('accent');
      return ACCENTS[stored] ? stored : 'jade';
    } catch (e) { return 'jade'; }
  }());

  function applyAccentVars(name, themeOverride) {
    var dark = (themeOverride || document.documentElement.getAttribute('data-theme')) === 'dark';
    var vars = ACCENTS[name][dark ? 'dark' : 'light'];
    var root = document.documentElement;
    Object.keys(vars).forEach(function (k) { root.style.setProperty('--' + k, vars[k]); });
  }

  window._applyAccentVars = applyAccentVars;
  applyAccentVars(window._currentAccent, theme);

  try {
    if (localStorage.getItem('toc') === 'collapsed') document.documentElement.setAttribute('data-toc', 'collapsed');
  } catch (e) {}
}());

function applyAccent(name) {
  window._currentAccent = name;
  window._applyAccentVars(name);
  document.querySelectorAll('.accent-dot').forEach(function (d) {
    d.classList.toggle('active', d.dataset.accent === name);
  });
  try { localStorage.setItem('accent', name); } catch (e) {}
}

function toggleTheme() {
  var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('theme', next); } catch (e) {}
  window._applyAccentVars(window._currentAccent);
  syncToggleBtn();
}

function syncToggleBtn() {
  var btn = document.getElementById('theme-btn');
  if (!btn) return;
  var dark = document.documentElement.getAttribute('data-theme') === 'dark';
  btn.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
}

document.addEventListener('DOMContentLoaded', function () {
  var root = document.documentElement;
  document.querySelectorAll('.toc-toggle').forEach(function (btn) {
    function sync() {
      var open = root.getAttribute('data-toc') !== 'collapsed';
      var label = open ? 'Hide sidebar' : 'Show sidebar';
      btn.setAttribute('aria-expanded', String(open));
      btn.setAttribute('aria-label', label);
      btn.title = label;
    }
    sync();
    btn.addEventListener('click', function () {
      var collapse = root.getAttribute('data-toc') !== 'collapsed';
      if (collapse) root.setAttribute('data-toc', 'collapsed');
      else root.removeAttribute('data-toc');
      try { localStorage.setItem('toc', collapse ? 'collapsed' : 'open'); } catch (e) {}
      sync();
    });
  });

  syncToggleBtn();

  var host = document.querySelector('.header-settings');
  if (!host) return;

  var picker = document.createElement('div');
  picker.className = 'accent-picker';
  picker.setAttribute('role', 'group');
  picker.setAttribute('aria-label', 'Accent color');

  Object.keys(window._ACCENTS).forEach(function (name) {
    var dot = document.createElement('button');
    dot.className = 'accent-dot';
    dot.dataset.accent = name;
    dot.style.setProperty('--dot-color', window._ACCENTS[name].dot);
    dot.setAttribute('aria-label', name.charAt(0).toUpperCase() + name.slice(1));
    dot.title = name.charAt(0).toUpperCase() + name.slice(1);
    if (name === window._currentAccent) dot.classList.add('active');
    dot.addEventListener('click', function () { applyAccent(name); });
    picker.appendChild(dot);
  });

  host.appendChild(picker);
});
