(function () {
  function ensureToprowButton(id, label, title, targetSelector, afterEl) {
    const app = gradioApp();
    if (!app) return null;
    const existing = app.querySelector("#" + id);
    if (existing) return existing;
    if (!afterEl) return null;
    if (!afterEl.parentNode) return null;       // anchor detached mid-rerender; retry next tick
    const btn = document.createElement("button");
    btn.id = id;
    btn.className = afterEl.className;          // match neighbour ToolButton styling
    btn.textContent = label;
    btn.title = title;
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      const real = gradioApp().querySelector(targetSelector);
      if (real) real.click();
    });
    afterEl.parentNode.insertBefore(btn, afterEl.nextSibling);
    return btn;
  }

  function refreshButtons() {
    const app = gradioApp();
    if (!app) return;
    const stylesBtn = app.querySelector("#img2img_style_apply");
    if (!stylesBtn) return;
    const wd14 = ensureToprowButton(
      "wd14_i2i_toprow_btn", "🏷️",
      "WD14: tag the loaded img2img image into the prompt",
      "#wd14_i2i_run", stylesBtn
    );
    ensureToprowButton(
      "florence_i2i_toprow_btn", "💬",
      "Florence-2: natural-language caption into the prompt",
      "#florence_i2i_run", wd14 || stylesBtn
    );
  }

  let _observer = null;
  function installObserver() {
    if (_observer) return;
    const app = gradioApp();
    if (!app) return;
    _observer = new MutationObserver(function () { refreshButtons(); });
    _observer.observe(app, { childList: true, subtree: true });
  }

  if (typeof onUiLoaded === "function") {
    onUiLoaded(function () { refreshButtons(); installObserver(); });
  }
  if (typeof onUiUpdate === "function") onUiUpdate(refreshButtons);
})();
