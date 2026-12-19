import {
  STEP_LABELS, XP_PER_LEVEL, toggleStep, isComplete, isUnlocked,
  currentLevel, xp, load, save, STORAGE_KEY, emptyProgress, trailEnd, stepHelp,
} from "./progress.js";

const $ = (id) => document.getElementById(id);
const storage = (() => {
  try { return window.localStorage; } catch { return null; }
})() ?? { getItem: () => null, setItem: () => {}, removeItem: () => {} };

let levels = [];
let guide = null;
let progress = load(storage);

function state(level) {
  if (isComplete(progress, level)) return "reussi";
  if (isUnlocked(progress, levels, level.id)) return "ouvert";
  return "verrouille";
}

const STATE_TEXT = { reussi: "réussi", ouvert: "ouvert", verrouille: "verrouillé" };

function renderHeader() {
  const total = levels.reduce((sum, l) => sum + l.steps.length * 100 + XP_PER_LEVEL, 0);
  const points = xp(progress, levels);
  $("xp").textContent = points.toLocaleString("fr-FR");
  $("jauge").style.width = `${(100 * points) / total}%`;
  $("niveau-actuel").textContent = `Niveau ${currentLevel(progress, levels)}`;
}

function renderMap() {
  const current = currentLevel(progress, levels);
  const list = $("bornes");
  list.replaceChildren();
  for (const level of [...levels].reverse()) {
    const s = state(level);
    const li = document.createElement("li");
    li.className = `borne borne--${s}${level.id === current && s !== "reussi" ? " borne--actuelle" : ""}`;
    if (level.id === levels.length - 1) li.classList.add("borne--sommet");
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.level = level.id;
    button.disabled = s === "verrouille";
    button.setAttribute("aria-label", `Niveau ${level.id} : ${level.title}, ${STATE_TEXT[s]}`);
    button.innerHTML = `
      <span class="borne-marque" aria-hidden="true">${s === "reussi" ? "✓" : s === "verrouille" ? "🔒" : level.id}</span>
      <span class="borne-texte">
        <span class="borne-numero">${level.id === levels.length - 1 ? `Sommet, niveau ${level.id}` : `Niveau ${level.id}`}</span>
        <span class="borne-titre"></span>
      </span>`;
    button.querySelector(".borne-titre").textContent = level.title;
    button.addEventListener("click", () => { location.hash = `niveau-${level.id}`; });
    li.append(button);
    list.append(li);
  }
  requestAnimationFrame(drawTrail);
}

// Le sentier relie les bornes par des lacets, du départ (en bas) au sommet.
function drawTrail() {
  const svg = $("sentier");
  const box = svg.parentElement.getBoundingClientRect();
  const marks = [...document.querySelectorAll(".borne-marque")].reverse();
  if (!marks.length || !box.width) return;
  const pts = marks.map((m) => {
    const r = m.getBoundingClientRect();
    return [r.left + r.width / 2 - box.left, r.top + r.height / 2 - box.top];
  });
  const end = trailEnd(progress, levels);
  const segment = (from, to) => {
    let d = `M${pts[from][0]},${pts[from][1]}`;
    for (let i = from + 1; i <= to; i++) {
      const [x0, y0] = pts[i - 1];
      const [x1, y1] = pts[i];
      const my = (y0 + y1) / 2;
      d += ` C${x0},${my} ${x1},${my} ${x1},${y1}`;
    }
    return d;
  };
  svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  svg.innerHTML = `<path class="sentier-trace" d="${segment(0, pts.length - 1)}"/>`
    + (end > 0 ? `<path class="sentier-fait" d="${segment(0, end)}"/>` : "");
}

function renderLevel(level) {
  $("niveau-numero").textContent = level.id === levels.length - 1 ? `Niveau ${level.id}, le sommet` : `Niveau ${level.id}`;
  $("titre-niveau").textContent = level.title;
  $("niveau-enonce").innerHTML = level.html;
  const list = $("etapes");
  list.replaceChildren();
  const done = progress.done[level.id] ?? [];
  for (const step of level.steps) {
    const li = document.createElement("li");
    const id = `etape-${step}`;
    const help = stepHelp(step, level.id);
    li.innerHTML = `<input type="checkbox" id="${id}" aria-describedby="${id}-aide">
      <div class="etape-corps">
        <label for="${id}"></label>
        <p class="etape-aide" id="${id}-aide"></p>
        <a class="etape-lien" href="#guide-${help.guide}">En savoir plus</a>
      </div>
      <span class="etape-xp">+100 XP</span>`;
    li.querySelector("label").textContent = STEP_LABELS[step];
    help.text.split("`").forEach((part, i) => {
      const node = i % 2 ? document.createElement("code") : document.createTextNode(part);
      if (i % 2) node.textContent = part;
      li.querySelector(".etape-aide").append(node);
    });
    const box = li.querySelector("input");
    box.checked = done.includes(step);
    box.addEventListener("change", () => onToggle(level, step));
    list.append(li);
  }
}

function onToggle(level, step) {
  const wasComplete = isComplete(progress, level);
  progress = toggleStep(progress, level.id, step);
  save(storage, progress);
  renderHeader();
  if (!wasComplete && isComplete(progress, level)) celebrate(level);
}

let bravoTimer;
function celebrate(level) {
  const bravo = $("bravo");
  const next = levels[level.id + 1];
  bravo.hidden = false;
  bravo.innerHTML = `<strong>Niveau réussi ! +${XP_PER_LEVEL} XP</strong><span></span>`;
  bravo.querySelector("span").textContent = next
    ? `Le niveau ${next.id} est ouvert : ${next.title}.`
    : "Tu as atteint le sommet du parcours.";
  bravo.classList.remove("bravo--anime");
  void bravo.offsetWidth;
  bravo.classList.add("bravo--anime");
  clearTimeout(bravoTimer);
  bravoTimer = setTimeout(() => { bravo.hidden = true; }, 2600);
}

let lastOpened = null;

function showOnly(id) {
  for (const section of ["carte", "niveau", "guide"]) $(section).hidden = section !== id;
}

function showGuide(anchor) {
  $("titre-guide").textContent = guide.title;
  if (!$("guide-contenu").childElementCount) $("guide-contenu").innerHTML = guide.html;
  showOnly("guide");
  const target = anchor && $("guide-contenu").querySelector(`[id="${anchor}"]`);
  if (target) {
    target.scrollIntoView({ block: "start" });
  } else {
    window.scrollTo(0, 0);
    $("titre-guide").focus({ preventScroll: true });
  }
}

function route() {
  const guideMatch = location.hash.match(/^#guide(?:-([a-z-]+))?$/);
  if (guideMatch && guide) {
    showGuide(guideMatch[1]);
    return;
  }
  const match = location.hash.match(/^#niveau-(\d+)$/);
  const level = match && levels.find((l) => l.id === Number(match[1]));
  if (level && isUnlocked(progress, levels, level.id)) {
    renderLevel(level);
    lastOpened = level.id;
    showOnly("niveau");
    window.scrollTo(0, 0);
    $("titre-niveau").focus({ preventScroll: true });
    return;
  }
  if (location.hash && location.hash !== "#") history.replaceState(null, "", location.pathname);
  showOnly("carte");
  renderMap();
  const quittee = lastOpened !== null && document.querySelector(`[data-level='${lastOpened}']`);
  if (quittee) {
    quittee.focus({ preventScroll: true });
    quittee.scrollIntoView({ block: "center" });
  } else {
    document.querySelector(".borne--actuelle")?.scrollIntoView({ block: "center" });
  }
  lastOpened = null;
}

async function start() {
  try {
    const response = await fetch("levels.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    levels = await response.json();
    const guideResponse = await fetch("guide.json");
    if (guideResponse.ok) guide = await guideResponse.json();
  } catch {
    $("bornes").innerHTML = '<li class="intro">Impossible de charger les niveaux. Recharge la page ; si ça continue, préviens Baptiste.</li>';
    return;
  }
  $("titre-niveau").tabIndex = -1;
  for (const button of document.querySelectorAll("[data-retour]")) {
    button.addEventListener("click", () => { location.hash = ""; });
  }
  $("recommencer").addEventListener("click", () => {
    if (!confirm("Effacer toute ta progression et repartir du niveau 0 ?")) return;
    try { storage.removeItem(STORAGE_KEY); } catch { /* rien à effacer */ }
    progress = emptyProgress();
    save(storage, progress);
    renderHeader();
    renderMap();
  });
  window.addEventListener("hashchange", route);
  window.addEventListener("resize", () => { if (!$("carte").hidden) drawTrail(); });
  renderHeader();
  route();
}

start();
