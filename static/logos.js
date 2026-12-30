(function () {
  "use strict";
  const themeBtn = document.getElementById("themeBtn");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const html = document.documentElement;
      html.setAttribute(
        "data-theme",
        html.getAttribute("data-theme") === "dark" ? "light" : "dark"
      );
    });
  }
  document.querySelectorAll(".mask-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mask-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.body.setAttribute("data-mask", btn.dataset.mask);
    });
  });
})();
