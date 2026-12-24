"use strict";
// The page keeps one `state` object. Controls never redraw anything themselves:
// they call update() with what changed, and the RENDERERS table says which parts
// of the page depend on it. Changes made within one frame are drawn once.

const $ = (id) => document.getElementById(id);

if (!window.L || !window.h3) {
  $("map").innerHTML = `<p class="fatal">The map could not load. This page fetches its map library from
    the internet, so check your connection and reload.</p>`;
  throw new Error("map libraries did not load");
}

const DATA = JSON.parse($("payload").textContent);
const SIGNALS = DATA.signals;
const VALUES = DATA.values;
const RANKS = DATA.ranks;
const CELLS = DATA.cells.map((id, i) => ({ id, i, locality: DATA.localities[DATA.locality_of[i]], score: null }));
const CELL_BY_ID = new Map(CELLS.map((cell) => [cell.id, cell]));
const GROUPS = Object.entries(DATA.groups).map(([key, title]) => ({
  key, title, signals: SIGNALS.filter((s) => s.group === key) })).filter((g) => g.signals.length);
const SCORE = "score";
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
// How finely the ramp is cut: a number of equal-count classes, or 0 for a continuous blend.
const STEP_CHOICES = { "7": 7, "14": 14, "Smooth": 0 };
// Where along the range the legend prints a value, as percentiles.
const LEGEND_TICKS = [0, 25, 50, 75, 100];
const HOME_PRICE = "home_price_per_sqft";
const HOME_GAP = "home_price_gap";
const HAS_GAP = HOME_GAP in VALUES && HOME_PRICE in VALUES;
// The last list needs the price-gap layer, which a city without sale listings does not have.
const RANK_TABS = { "Richest-looking": "top", "Poorest-looking": "bottom",
  ...(HAS_GAP ? { "Cheaper than it looks": "bargain" } : {}), "All": "all" };
// The panel's sections; one shows at a time.
const TABS = { "Map": "map", "Rankings": "rank", "Weights": "weights", "About": "about" };
// The numbers shown large for a selected place.
const FACTS = [
  { key: SCORE, label: "Score", unit: "of 100" },
  { key: HOME_PRICE, label: "Home price", unit: "Rs per sq ft" },
  { key: HOME_GAP, label: "Price gap", unit: "% below expected" },
].filter((fact) => fact.key === SCORE || fact.key in VALUES);
const LABELS = Object.values(DATA.labels);
const NEUTRAL_GROUPS = new Set(DATA.neutral_groups);
const MIN_LOCALITY_CELLS = DATA.min_locality_cells;
const RANKING_ROWS = 15;
const PIN_ZOOM = 15;
const NO_DATA_OPACITY = 0.25;
const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;
// Locality names come from OpenStreetMap and the search box from the reader; neither may inject markup.
const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (ch) => ESCAPES[ch]);
const placeName = (cell) => escapeHtml(cell.locality || "Unnamed area");
const TOKENS = getComputedStyle(document.documentElement);
const token = (name) => TOKENS.getPropertyValue(name).trim();

// Esri tile services load from a page opened straight off disk; place names sit in
// their own layer so they can be drawn on top of the hexagons.
const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services";
const tiles = (service, options = {}) => L.tileLayer(`${ESRI}/${service}/MapServer/tile/{z}/{y}/{x}`, {
  attribution: "Basemap &copy; Esri and its data providers", maxZoom: 19, ...options });
const BASEMAPS = {
  Light: () => L.layerGroup([
    tiles("Canvas/World_Light_Gray_Base", { maxNativeZoom: 16 }),
    tiles("Canvas/World_Light_Gray_Reference", { maxNativeZoom: 16, pane: "labels" })]),
  Streets: () => L.layerGroup([tiles("World_Street_Map")]),
  Satellite: () => L.layerGroup([
    tiles("World_Imagery"),
    tiles("Reference/World_Boundaries_and_Places", { pane: "labels" })]),
};

const signalByKey = Object.fromEntries(SIGNALS.map((s) => [s.key, s]));
const labelOf = (key) => key === SCORE ? "Affluence score" : signalByKey[key].label;
const unitOf = (key) => key === SCORE ? "0-100" : signalByKey[key].unit;
const noteOf = (key) => key === SCORE
  ? "Weighted average of the signal ranks below, using the weights you set."
  : signalByKey[key].note;
const valueOf = (cell, key) => key === SCORE ? cell.score : VALUES[key][cell.i];
const DEFAULT_WEIGHTS = Object.fromEntries(SIGNALS.map((s) => [s.key, s.weight]));

/* ---------- state, and what survives a reload ---------- */
const DEFAULTS = {
  layer: SCORE, steps: 0, basemap: "Light", opacity: 0.7, weights: DEFAULT_WEIGHTS,
  pinned: null, rankingEnd: "top", rankingQuery: "", view: null, tab: "map",
  // Groups unfolded in the selected-place panel: at first, the ones that feed the score.
  openGroups: GROUPS.filter((g) => g.signals.some((s) => s.weight > 0)).map((g) => g.key),
};

// Each saved field: how it is written to the address bar and how it is read back.
// A reader returns undefined for anything it does not recognise, so a stale or
// hand-edited link falls back to the default instead of breaking the page.
const oneOf = (allowed) => (text) => allowed.includes(text) ? text : undefined;
const SAVED = {
  layer: { write: String, read: oneOf([SCORE, ...SIGNALS.map((s) => s.key)]) },
  steps: { write: String, read: (text) => Object.values(STEP_CHOICES).find((n) => String(n) === text) },
  basemap: { write: String, read: oneOf(Object.keys(BASEMAPS)) },
  opacity: { write: String, read: (text) => (Number(text) >= 0 && Number(text) <= 1 ? Number(text) : undefined) },
  rankingEnd: { write: String, read: oneOf(Object.values(RANK_TABS)) },
  tab: { write: String, read: oneOf(Object.values(TABS)) },
  pinned: { write: (cell) => cell.id, read: (text) => CELL_BY_ID.get(text) },
  view: {
    write: (view) => [view.lat.toFixed(5), view.lng.toFixed(5), view.zoom].join(","),
    read: (text) => {
      const [lat, lng, zoom] = text.split(",").map(Number);
      return [lat, lng, zoom].every(Number.isFinite) ? { lat, lng, zoom } : undefined;
    },
  },
  // Only the weights that differ from their defaults are written, as key:value pairs.
  weights: {
    write: (weights) => SIGNALS.filter((s) => weights[s.key] !== s.weight)
      .map((s) => `${s.key}:${weights[s.key]}`).join(","),
    read: (text) => {
      const changed = text.split(",").map((pair) => pair.split(":"))
        .filter(([key, value]) => key in DEFAULT_WEIGHTS && Number(value) >= 0 && Number(value) <= 3)
        .map(([key, value]) => [key, Number(value)]);
      return { ...DEFAULT_WEIGHTS, ...Object.fromEntries(changed) };
    },
  },
};

function savedState() {
  const params = new URLSearchParams(location.hash.slice(1));
  const found = {};
  for (const [key, { read }] of Object.entries(SAVED)) {
    const value = params.has(key) ? read(params.get(key)) : undefined;
    if (value !== undefined) found[key] = value;
  }
  return found;
}

function saveState() {
  const params = new URLSearchParams();
  for (const [key, { write }] of Object.entries(SAVED)) {
    const text = state[key] == null ? "" : write(state[key]);
    if (text && text !== (DEFAULTS[key] == null ? "" : write(DEFAULTS[key]))) params.set(key, text);
  }
  history.replaceState(null, "", `#${params}`);
}

const state = { ...DEFAULTS, ...savedState() };

/* ---------- numbers ---------- */
function rescore() {
  const active = SIGNALS.filter((s) => state.weights[s.key] > 0)
    .map((s) => ({ ranks: RANKS[s.key], weight: state.weights[s.key] }));
  for (const cell of CELLS) {
    let total = 0, weight = 0;
    for (const signal of active) {
      const rank = signal.ranks[cell.i];
      if (rank == null) continue;
      total += rank * signal.weight;
      weight += signal.weight;
    }
    cell.score = weight > 0 ? total / weight : null;
  }
}

// Position of each value within the sorted list, as 0-100, so colour classes hold equal numbers of hexagons.
function percentileOf(values) {
  const order = values.map((v, i) => [v, i]).filter(([v]) => v != null).sort((a, b) => a[0] - b[0]);
  const result = new Array(values.length).fill(null);
  order.forEach(([, i], position) => { result[i] = 100 * (position + 0.5) / order.length; });
  return result;
}

function format(value, key) {
  if (value == null) return "n/a";
  const digits = key === SCORE ? 0 : signalByKey[key].digits;
  return value.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

// Layers outside the score are plain facts, so the legend says which way the colour runs.
const darkerMeans = (key) => key === SCORE || !NEUTRAL_GROUPS.has(signalByKey[key].group)
  ? "darker looks richer" : `darker is ${signalByKey[key].higher_is_richer ? "higher" : "lower"}`;
const isFlipped = () => state.layer !== SCORE && !signalByKey[state.layer].higher_is_richer;

/* ---------- colour ---------- */
const RAMP_RGB = RAMP.map((hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)));

// Colour at a fraction 0-1 along the ramp, blending between its neighbouring stops.
function blend(fraction) {
  const at = Math.min(Math.max(fraction, 0), 1) * (RAMP_RGB.length - 1);
  const low = Math.floor(at), high = Math.min(low + 1, RAMP_RGB.length - 1);
  const mixed = RAMP_RGB[low].map((channel, i) => Math.round(channel + (RAMP_RGB[high][i] - channel) * (at - low)));
  return `rgb(${mixed.join(",")})`;
}

// Colour for a 0-100 position: one of a few classes, or a continuous blend.
function colourAt(position) {
  if (!state.steps) return blend(position / 100);
  const step = Math.min(state.steps - 1, Math.floor(position / 100 * state.steps));
  return blend(step / (state.steps - 1));
}

/* ---------- map ---------- */
const map = L.map("map", { preferCanvas: true, zoomSnap: 0.5 });
map.createPane("labels").style.zIndex = 450;
map.getPane("labels").style.pointerEvents = "none";
const renderer = L.canvas({ padding: 0.5 });
const shapes = CELLS.map((cell) => {
  const shape = L.polygon(h3.cellToBoundary(cell.id), { renderer, weight: 0, fillOpacity: state.opacity });
  shape.on("click", () => update({ pinned: cell, tab: "map" }));
  shape.bindTooltip(() => tooltip(cell), { sticky: true, direction: "top", opacity: 0.95 });
  return shape.addTo(map);
});
const HOME = L.featureGroup(shapes).getBounds();
const pinRing = L.polygon([], { color: token("--pin"), weight: 3, fill: false, interactive: false }).addTo(map);
let basemapLayer = null;

function showBasemap() {
  if (basemapLayer) map.removeLayer(basemapLayer);
  basemapLayer = BASEMAPS[state.basemap]().addTo(map);
}

// Move the map to a saved view, or to the whole city when there is none.
function showView(view) {
  if (view) map.setView([view.lat, view.lng], view.zoom, { animate: false });
  else map.fitBounds(HOME, { animate: false });
}

function tooltip(cell) {
  const lines = [`<b>${placeName(cell)}</b>`, `Affluence score: <b>${format(cell.score, SCORE)}</b>`];
  if (state.layer !== SCORE) {
    lines.push(`${labelOf(state.layer)}: <b>${format(valueOf(cell, state.layer), state.layer)}</b> ${unitOf(state.layer)}`);
  }
  return lines.join("<br>");
}

function paint() {
  const position = percentileOf(CELLS.map((cell) => valueOf(cell, state.layer)));
  const flipped = isFlipped();
  const noData = token("--no-data");
  CELLS.forEach((cell, i) => {
    const p = position[i];
    shapes[i].setStyle(p == null
      ? { fillColor: noData, fillOpacity: state.opacity * NO_DATA_OPACITY }
      : { fillColor: colourAt(flipped ? 100 - p : p), fillOpacity: state.opacity });
  });
}

function legend() {
  const known = CELLS.map((cell) => valueOf(cell, state.layer)).filter((v) => v != null).sort((a, b) => a - b);
  const missing = CELLS.length - known.length;
  if (state.steps) {
    $("legend").style.background = "none";
    $("legend").innerHTML = Array.from({ length: state.steps },
      (_, i) => `<i style="background:${blend(i / (state.steps - 1))}"></i>`).join("");
  } else {
    $("legend").innerHTML = "";
    $("legend").style.background = `linear-gradient(to right, ${RAMP.join(",")})`;
  }
  // Colour follows rank, so the values under the bar are the ones found a quarter, half and so on of the way along.
  const ticks = LEGEND_TICKS.map((tick) => known[Math.round(tick / 100 * (known.length - 1))]);
  $("legend-ends").innerHTML = (isFlipped() ? ticks.reverse() : ticks)
    .map((value) => `<span>${format(value, state.layer)}</span>`).join("");
  $("legend-note").innerHTML = `${unitOf(state.layer)} - ${darkerMeans(state.layer)}` + (missing
    ? ` &middot; <span class="swatch" style="background:${token("--no-data")};opacity:.5"></span> no data
       (${missing.toLocaleString("en-IN")} hexagons)` : "");
  $("layer-note").textContent = noteOf(state.layer);
}

/* ---------- side panel ---------- */
function pinOnMap() {
  pinRing.setLatLngs(state.pinned ? h3.cellToBoundary(state.pinned.id) : []);
}

function signalRow(s, cell) {
  const rank = RANKS[s.key][cell.i];
  return `<tr><td title="${escapeHtml(s.note)}">${s.label}<small>${s.unit}</small></td>
    <td class="num">${format(VALUES[s.key][cell.i], s.key)}</td>
    <td class="rank"><div class="bar" title="Rank ${rank ?? "n/a"} of 100"><b style="width:${rank ?? 0}%"></b></div></td></tr>`;
}

function detail() {
  const cell = state.pinned;
  if (!cell) {
    $("detail").innerHTML = `<p>Click a hexagon on the map, or a locality under Rankings, to see its numbers here.</p>`;
    return;
  }
  const [lat, lng] = h3.cellToLatLng(cell.id);
  const areas = LABELS.map((label) => [label.title, label.names[label.of[cell.i]]]).filter(([, name]) => name)
    .map(([title, name]) => `<div><dt>${title}</dt><dd>${escapeHtml(name)}</dd></div>`).join("");
  const facts = FACTS.map((fact) => `<div class="fact"><span>${fact.label}</span>
    <b>${format(valueOf(cell, fact.key), fact.key)}</b><small>${fact.unit}</small></div>`).join("");
  const groups = GROUPS.map((g) => `<details data-group="${g.key}"${state.openGroups.includes(g.key) ? " open" : ""}>
    <summary>${g.title}</summary><table>${g.signals.map((s) => signalRow(s, cell)).join("")}</table></details>`).join("");
  $("detail").innerHTML = `<div class="place-head"><h3>${placeName(cell)}</h3><button id="unpin">Clear selection</button></div>
    ${areas ? `<dl class="areas">${areas}</dl>` : ""}
    <div class="facts">${facts}</div>
    <p><a href="https://www.google.com/maps/@${lat.toFixed(5)},${lng.toFixed(5)},350m/data=!3m1!1e3" target="_blank" rel="noopener">Open in Google satellite view</a></p>
    <p class="note">Each row shows the value and, as a bar, its rank within the city.</p>
    ${groups}`;
}

function rankedLocalities() {
  const groups = new Map();
  for (const cell of CELLS) {
    if (!cell.locality || cell.score == null) continue;
    const group = groups.get(cell.locality)
      ?? { name: cell.locality, total: 0, count: 0, best: cell, gapTotal: 0, expectedTotal: 0, priced: 0 };
    group.total += cell.score; group.count += 1;
    const gap = HAS_GAP ? VALUES[HOME_GAP][cell.i] : null;
    const price = HAS_GAP ? VALUES[HOME_PRICE][cell.i] : null;
    if (gap != null && price != null && gap < 100) {
      // The gap is the share by which the listed price falls short of the expected one.
      group.gapTotal += gap; group.expectedTotal += price / (1 - gap / 100); group.priced += 1;
    }
    if (cell.score > group.best.score) group.best = cell;
    groups.set(cell.locality, group);
  }
  const rows = [...groups.values()].filter((g) => g.count >= MIN_LOCALITY_CELLS)
    .map((g) => ({ ...g, mean: g.total / g.count,
      gap: g.priced ? g.gapTotal / g.priced : null, expected: g.priced ? g.expectedTotal / g.priced : null }))
    .sort((a, b) => b.mean - a.mean);
  rows.forEach((g, i) => { g.rank = i + 1; });
  return rows;
}

// Localities whose signals point to prices in the city's top third but whose homes list for less.
function bargains(rows) {
  const priced = rows.filter((g) => g.gap != null);
  const expected = priced.map((g) => g.expected).sort((a, b) => a - b);
  const bar = expected[Math.floor(DATA.expensive_quantile * (expected.length - 1))];
  return priced.filter((g) => g.expected >= bar && g.gap > 0).sort((a, b) => b.gap - a.gap);
}

function ranking() {
  const rows = rankedLocalities();
  // A search looks through every locality; otherwise the chosen tab decides how much of the list shows.
  const query = state.rankingQuery.trim().toLowerCase();
  const pick = {
    top: () => rows.slice(0, RANKING_ROWS),
    bottom: () => rows.slice(-RANKING_ROWS).reverse(),
    bargain: () => bargains(rows),
    all: () => rows,
  };
  const shown = query ? rows.filter((g) => g.name.toLowerCase().includes(query)) : pick[state.rankingEnd]();
  const gapList = !query && state.rankingEnd === "bargain";
  $("rank-count").textContent = gapList
    ? `${shown.length} of ${rows.length} localities should be in the dearest third by their signals but list
       homes for less. A gap is a lead to check, not a verdict.`
    : `Showing ${shown.length} of ${rows.length} localities`;
  const last = gapList
    ? { title: "Below expected", cell: (g) => `${g.gap.toFixed(0)}%` }
    : { title: "Hexagons", cell: (g) => g.count };
  const body = shown.length
    ? shown.map((g, i) => `<tr class="place"><td>${gapList ? i + 1 : g.rank}</td>
        <td><button class="link" data-cell="${g.best.id}">${escapeHtml(g.name)}</button></td>
        <td class="num">${g.mean.toFixed(0)}</td><td class="num">${last.cell(g)}</td></tr>`).join("")
    : `<tr><td class="empty" colspan="4">${query
      ? `No locality name contains "${escapeHtml(state.rankingQuery.trim())}".
        Try a shorter spelling, or pick the All tab to browse.`
      : "No locality fits this list with the current data."}</td></tr>`;
  $("ranking").innerHTML = `<tr><th>#</th><th>Locality</th><th class="num">Score</th>
    <th class="num">${last.title}</th></tr>${body}`;
}

// A row of choices of which one is pressed. Built once, so a keyboard user keeps their place.
function buttons(container, names, isActive, onPick) {
  const box = $(container);
  if (!box.children.length) {
    box.append(...names.map((name) => {
      const button = document.createElement("button");
      button.textContent = name;
      button.onclick = () => onPick(name);
      return button;
    }));
  }
  [...box.children].forEach((button, i) => button.setAttribute("aria-pressed", isActive(names[i])));
}

function toggles() {
  buttons("tabs", Object.keys(TABS), (name) => TABS[name] === state.tab, (name) => update({ tab: TABS[name] }));
  buttons("steps", Object.keys(STEP_CHOICES), (name) => STEP_CHOICES[name] === state.steps,
    (name) => update({ steps: STEP_CHOICES[name] }));
  buttons("basemaps", Object.keys(BASEMAPS), (name) => name === state.basemap, (name) => update({ basemap: name }));
  buttons("rank-tabs", Object.keys(RANK_TABS), (name) => RANK_TABS[name] === state.rankingEnd,
    (name) => update({ rankingEnd: RANK_TABS[name] }));
}

function showTab() {
  for (const tab of Object.values(TABS)) $(`tab-${tab}`).hidden = tab !== state.tab;
  $("panel").scrollTop = 0;
}

function sliders() {
  for (const s of SIGNALS) {
    $(`w-${s.key}`).value = state.weights[s.key];
    $(`o-${s.key}`).textContent = state.weights[s.key];
  }
}

/* ---------- drawing what changed ---------- */
// Each part of the page and the state it reads, in the order they must run:
// scores first, because the map, legend, ranking and detail panel all show them.
const RENDERERS = [
  { reads: ["weights"], draw: rescore },
  { reads: ["weights"], draw: sliders },
  { reads: ["weights", "layer", "steps", "opacity"], draw: paint },
  { reads: ["weights", "layer", "steps"], draw: legend },
  { reads: ["weights", "rankingEnd", "rankingQuery"], draw: ranking },
  { reads: ["weights", "pinned"], draw: detail },
  { reads: ["pinned"], draw: pinOnMap },
  { reads: ["basemap"], draw: showBasemap },
  { reads: ["tab"], draw: showTab },
  { reads: ["tab", "steps", "basemap", "rankingEnd"], draw: toggles },
  { reads: Object.keys(SAVED), draw: saveState },
];
const changed = new Set();
let frame = 0;

// Draw every part whose state changed since the last draw. Dragging a slider
// fires many changes a frame; they are all drawn together, once.
function flush() {
  cancelAnimationFrame(frame);
  frame = 0;
  for (const { reads, draw } of RENDERERS) {
    if (reads.some((key) => changed.has(key))) draw();
  }
  changed.clear();
}

function update(patch) {
  Object.assign(state, patch);
  for (const key of Object.keys(patch)) changed.add(key);
  if (!frame) frame = requestAnimationFrame(flush);
}

/* ---------- controls ---------- */
function controls() {
  $("layer").innerHTML = `<option value="${SCORE}">${labelOf(SCORE)}</option>` + GROUPS.map((g) =>
    `<optgroup label="${g.title}">${g.signals.map((s) => `<option value="${s.key}">${s.label}</option>`).join("")}</optgroup>`).join("");
  $("layer").value = state.layer;
  $("layer").onchange = (event) => update({ layer: event.target.value });
  $("opacity").value = state.opacity;
  $("opacity").oninput = (event) => update({ opacity: Number(event.target.value) });

  const weightRows = (g) => `<div class="weights">${g.signals.map((s) => `<label for="w-${s.key}" title="${escapeHtml(s.note)}">${s.label}</label>
    <input id="w-${s.key}" data-signal="${s.key}" type="range" min="0" max="3" step="0.25">
    <output id="o-${s.key}"></output>`).join("")}</div>`;
  // Groups that start with no weight are folded away so the working sliders stay in view.
  $("weights").innerHTML = GROUPS.map((g) => g.signals.some((s) => s.weight > 0)
    ? `<h4>${g.title}</h4>${weightRows(g)}`
    : `<details><summary>${g.title}</summary>${weightRows(g)}</details>`).join("");
  // One listener for every slider and one for every ranking row, however many there are.
  $("weights").oninput = (event) => {
    const key = event.target.dataset.signal;
    if (key) update({ weights: { ...state.weights, [key]: Number(event.target.value) } });
  };
  $("reset").onclick = () => update({ weights: DEFAULT_WEIGHTS });
  // Fitting the city fires a move, which records a view; clearing it afterwards keeps the link clean.
  $("reset-view").onclick = () => { showView(null); update({ view: null }); };

  $("rank-search").oninput = (event) => update({ rankingQuery: event.target.value });
  $("ranking").onclick = (event) => {
    const cell = CELL_BY_ID.get(event.target.closest("button[data-cell]")?.dataset.cell);
    if (!cell) return;
    map.setView(h3.cellToLatLng(cell.id), PIN_ZOOM, { animate: !CALM });
    update({ pinned: cell, tab: "map" });
  };
  $("detail").onclick = (event) => { if (event.target.id === "unpin") update({ pinned: null }); };
  // Folding a group is remembered, so the next place opens the same way. Toggle events do not bubble.
  $("detail").addEventListener("toggle", (event) => {
    if (!event.target.dataset.group) return;
    update({ openGroups: [...$("detail").querySelectorAll("details[open]")].map((d) => d.dataset.group) });
  }, true);
  // Leaflet reports a move after every pan and zoom, including the ones made above.
  map.on("moveend", () => {
    const centre = map.getCenter();
    update({ view: { lat: centre.lat, lng: centre.lng, zoom: map.getZoom() } });
  });

  // Name only the kinds of layer this city has; "(not in the score)" is dropped from each heading.
  const extras = GROUPS.filter((g) => !g.signals.some((s) => s.weight > 0))
    .map((g) => g.title.replace(/ \(.*\)$/, "").toLowerCase());
  $("summary").textContent = `${CELLS.length.toLocaleString("en-IN")} built-up hexagons, scored on street plan, ` +
    `homes, greenery and access. Layers to compare against: ${extras.join(", ")}.`;
  $("crime-note").hidden = !("crimes_per_km2" in VALUES);
  $("gap-note").hidden = !HAS_GAP;
  $("min-cells").textContent = MIN_LOCALITY_CELLS;
  $("sources").textContent = DATA.sources;
}

showView(state.view);
controls();
for (const key of Object.keys(DEFAULTS)) changed.add(key);
flush();
