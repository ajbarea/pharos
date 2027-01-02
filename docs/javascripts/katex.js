// Typeset the `\(...\)` and `\[...\]` spans arithmatex leaves in the page. KaTeX is loaded
// only by a page that has one, so the home page does not pay for it. Subscribed to
// `document$` so pages reached by instant navigation are typeset too.
(function () {
  const BASE = "https://cdn.jsdelivr.net/npm/katex@0.18.9/dist/";
  let ready = null;

  function script(path) {
    return new Promise((resolve, reject) => {
      const tag = document.createElement("script");
      tag.src = BASE + path;
      tag.onload = resolve;
      tag.onerror = () => reject(new Error(`could not load ${tag.src}`));
      document.head.append(tag);
    });
  }

  function load() {
    const style = document.createElement("link");
    style.rel = "stylesheet";
    style.href = BASE + "katex.min.css";
    document.head.append(style);
    return script("katex.min.js").then(() => script("contrib/auto-render.min.js"));
  }

  document$.subscribe(({ body }) => {
    if (!body.querySelector(".arithmatex")) return;
    ready ??= load();
    ready.then(
      () =>
        renderMathInElement(body, {
          delimiters: [
            { left: "\\(", right: "\\)", display: false },
            { left: "\\[", right: "\\]", display: true },
          ],
        }),
      (error) => {
        ready = null;
        console.warn(error.message);
      },
    );
  });
})();
