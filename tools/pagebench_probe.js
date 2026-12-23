// Appended to a copy of the map page by pagebench.py. Each step is timed several
// times and the median kept. The page and Leaflet both put drawing off to the
// next frame, so each timing forces both to draw now, inside the measurement.
(() => {
  const REPEATS = 7;
  const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const timed = (step) => median(Array.from({ length: REPEATS }, () => {
    const start = performance.now();
    step();
    flush();
    renderer._redraw();
    return performance.now() - start;
  }));
  // Real input and change events bubble; the page listens for them on a parent.
  const fire = (id, type, value) => {
    const el = document.getElementById(id);
    el.value = value;
    el.dispatchEvent(new Event(type, { bubbles: true }));
  };
  const press = (container, label) =>
    [...document.querySelectorAll(`#${container} button`)].find((b) => b.textContent === label).click();
  let weight = 0;
  const dragWeight = () => fire("w-tree_cover", "input", (weight = (weight + 0.25) % 3));
  const otherLayer = () => document.getElementById("layer").value === "score" ? "tree_cover" : "score";
  const results = {
    boot_ms: performance.now(),
    cells: CELLS.length,
    dom_nodes: document.querySelectorAll("*").length,
    weight_slider_ms: timed(dragWeight),
    layer_change_ms: timed(() => fire("layer", "change", otherLayer())),
    ranking_all_ms: (press("rank-tabs", "All"), timed(() => press("rank-tabs", "All"))),
    weight_slider_with_all_ms: timed(dragWeight),
    pin_ms: timed(() => update({ pinned: CELLS[Math.floor(Math.random() * CELLS.length)] })),
  };
  for (const key of Object.keys(results)) results[key] = Math.round(results[key] * 10) / 10;
  document.title = "BENCH" + JSON.stringify(results);
})();
