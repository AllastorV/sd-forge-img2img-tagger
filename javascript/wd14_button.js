(function () {
  function insertWd14Button() {
    const app = gradioApp();
    if (!app) return;
    const anchor = app.querySelector("#img2img_style_apply");
    if (!anchor) return;
    if (app.querySelector("#wd14_i2i_toprow_btn")) return;  // idempotent
    const btn = document.createElement("button");
    btn.id = "wd14_i2i_toprow_btn";
    btn.className = anchor.className;          // match ToolButton styling
    btn.textContent = "🏷️";   // label emoji
    btn.title = "WD14: tag the loaded img2img image into the prompt";
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      const real = gradioApp().querySelector("#wd14_i2i_run");
      if (real) real.click();
    });
    anchor.parentNode.insertBefore(btn, anchor.nextSibling);
  }
  if (typeof onUiLoaded === "function") onUiLoaded(insertWd14Button);
  if (typeof onUiUpdate === "function") onUiUpdate(insertWd14Button);
})();
