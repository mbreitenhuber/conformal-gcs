// Time sliders (004): size each slider iframe to its own document, so it needs no inner
// scrollbar, and narrow it until it fits on the screen; again when the window size changes.
// Needs same origin; otherwise the CSS height stays and the iframe scrolls.
(function () {
  var MIN_W = 320;  // never narrower than a phone screen
  // Narrowest width at which the slider's panels still sit next to each other: its CSS gives a panel
  // flex-basis 320 px, 12 px gaps and 16 px body padding on each side (+2 px iframe border).
  function rowWidth(doc) {
    var n = doc.querySelectorAll('.panel').length || 1;
    return n * 320 + (n - 1) * 12 + 32 + 2;
  }
  function bodyHeight(frame) {
    // the body's own height: documentElement.scrollHeight never drops below the frame height
    var h = Math.ceil(frame.contentDocument.body.getBoundingClientRect().height) + 2;
    frame.style.height = h + 'px';
    return h;
  }
  function fit(frame) {
    try {
      var doc = frame.contentDocument;
      if (!doc || !doc.body) return;
      var fig = frame.parentNode, cap = fig.querySelector('figcaption');
      if (fig.closest('.row3, .side')) { bodyHeight(frame); return; }  // in a row with a 3D view / table
      // The box that is narrowed: a slider above [3D view | table] takes the whole box along, so the three
      // stay aligned at both edges; two sliders side by side (.pair) are narrowed together, so each ends
      // up as large as one panel of the two-panel sliders.
      var pair = fig.closest('.pair');
      var box = fig.closest('.fit-box') || pair || fig;
      var inBox = box.querySelectorAll('figure.slider iframe');
      function heights() {  // height of the tallest slider in the box, after re-sizing all of them
        var m = 0;
        inBox.forEach(function (f) { if (f.contentDocument && f.contentDocument.body) m = Math.max(m, bodyHeight(f)); });
        return m;
      }
      box.style.maxWidth = '';
      var h = heights();
      // keep the panels in one row (and a pair side by side) whenever the column is wide enough for that
      var need = pair ? 2 * rowWidth(doc) + 28 : rowWidth(doc);
      var minW = Math.max(MIN_W, Math.min(need, box.parentNode.getBoundingClientRect().width));
      // Narrow the box until slider + caption fit on the screen below the sticky header. The
      // canvases scale with the width, the controls do not, so a few steps converge from above.
      for (var i = 0; i < 4; i++) {
        var header = document.querySelector('header');
        var avail = window.innerHeight - (header ? header.offsetHeight : 0) - (cap ? cap.offsetHeight : 0) - 24;
        var w = box.getBoundingClientRect().width;
        if (h <= avail || w <= minW) break;
        box.style.maxWidth = Math.max(minW, Math.floor(w * avail / h)) + 'px';
        h = heights();
      }
    } catch (e) { /* cross-origin: keep the CSS height */ }
  }
  var frames = document.querySelectorAll('figure.slider iframe');
  frames.forEach(function (frame) {
    frame.addEventListener('load', function () { fit(frame); });
    if (frame.contentDocument && frame.contentDocument.readyState === 'complete') fit(frame);
  });
  var timer;
  window.addEventListener('resize', function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      frames.forEach(function (f) { f.style.height = ''; fit(f); });  // fit() also resets the width
    }, 150);
  });
})();

// Embedded 3D views: hide the Plotly legend and title INSIDE the iframe so the plot gets the
// full frame (the legend is already described below each example). Display-only: the copied
// view3d.html stays byte-for-byte identical, and "Open 3D view (new tab)" shows the original.
// Needs same origin (true on GitHub Pages and http.server); silently does nothing otherwise.
(function () {
  function stripChrome(frame, triesLeft) {
    try {
      var win = frame.contentWindow, doc = frame.contentDocument;
      var gd = doc && doc.querySelector('.plotly-graph-div');
      if (win && win.Plotly && gd && gd._fullLayout) {
        win.Plotly.relayout(gd, { showlegend: false, 'title.text': '', 'margin.t': 0 });
        return;
      }
    } catch (e) { return; }  // cross-origin (e.g. opened via file://): keep the original view
    // Plotly draws asynchronously after the iframe's load event; retry briefly (~3 s max).
    if (triesLeft > 0) setTimeout(function () { stripChrome(frame, triesLeft - 1); }, 100);
  }
  document.querySelectorAll('.view3d iframe').forEach(function (frame) {
    // Iframes are loading="lazy", so most load after this script runs.
    frame.addEventListener('load', function () { stripChrome(frame, 30); });
    if (frame.contentDocument && frame.contentDocument.readyState === 'complete') stripChrome(frame, 30);
  });
})();

// Highlights the row-2 link of the section currently in view. The page works without it.
(function () {
  // Keep --header-h equal to the real (wrapping) sticky header so deep links are not hidden under it.
  var header = document.querySelector('header');
  function setH() { if (header) document.documentElement.style.setProperty('--header-h', header.offsetHeight + 'px'); }
  setH(); window.addEventListener('resize', setH); window.addEventListener('load', setH);
  var links = {};
  document.querySelectorAll('.subnav a[href^="#"]').forEach(function (a) {
    links[a.getAttribute('href').slice(1)] = a;
  });
  var sections = document.querySelectorAll('section[id], h2.group[id]');  // a collapsed group links to its heading
  if (!('IntersectionObserver' in window) || !sections.length) return;
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      var a = links[e.target.id];
      if (!a || !e.isIntersecting) return;
      Object.keys(links).forEach(function (k) {
        links[k].classList.remove('active');
        links[k].removeAttribute('aria-current');
      });
      a.classList.add('active');
      a.setAttribute('aria-current', 'location');
    });
  }, { rootMargin: '-30% 0px -60% 0px' });
  sections.forEach(function (s) { io.observe(s); });
})();
