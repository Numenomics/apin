// Theme control in the header. An empty string means auto.
// flywheel/public/assets and eval/web hold identical copies.
(() => {
  const key = "apin-theme";
  const root = document.documentElement;
  const control = document.querySelector(".theme");
  const select = control.querySelector("select");

  function read() {
    try {
      const theme = localStorage.getItem(key);
      return theme === "light" || theme === "dark" ? theme : "";
    } catch {
      return root.dataset.theme ?? "";
    }
  }

  function apply(theme) {
    if (theme) root.dataset.theme = theme;
    else delete root.dataset.theme;
    select.value = theme;
  }

  select.addEventListener("change", () => {
    apply(select.value);
    try {
      localStorage.setItem(key, select.value);
    } catch {
      // Without storage the choice lasts for this page only.
    }
  });
  addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) apply(read());
  });
  // The back button can restore a page from before the theme changed.
  addEventListener("pageshow", (event) => {
    if (event.persisted) apply(read());
  });

  apply(read());
  control.hidden = false;
})();
