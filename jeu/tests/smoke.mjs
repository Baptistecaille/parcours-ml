// Test de fumée, à la racine du dépôt : python jeu/build_levels.py && node jeu/tests/smoke.mjs
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import assert from "node:assert/strict";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const PORT = 8765;
const URL = `http://127.0.0.1:${PORT}/`;
const shots = process.env.SHOTS_DIR;

const SITE = `${import.meta.dirname}/../site`;
const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1", "-d", SITE], { stdio: "ignore" });
await new Promise((r) => setTimeout(r, 800));

const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 360, height: 740 } });
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));

  // Une progression laissée par l'ancien site à 9 niveaux (autre numérotation) ne doit pas réapparaître.
  await page.goto(URL);
  await page.evaluate(() => localStorage.setItem("parcours-ml-jeu/v1", JSON.stringify({ done: { 0: ["enonce"], 1: ["enonce", "explorer"] } })));
  await page.reload();
  await page.waitForSelector("[data-level='9']");
  assert.equal(await page.isDisabled("[data-level='1']"), true, "niveau 1 verrouillé au départ");
  assert.match(await page.textContent("#xp"), /^0$/, "l'ancienne progression est ignorée");
  assert.match(await page.textContent("[data-level='9']"), /Sommet, niveau 9/);
  if (shots) await page.screenshot({ path: `${shots}/carte.png`, fullPage: true });

  // Un niveau verrouillé ne s'ouvre pas par l'adresse.
  await page.goto(`${URL}#niveau-5`);
  await page.waitForSelector("#carte:not([hidden])");
  assert.equal(await page.isVisible("#niveau"), false, "niveau 5 refusé par l'URL");

  await page.click("[data-level='0']");
  await page.waitForSelector("#niveau:not([hidden])");
  const boxes = page.locator("#etapes input[type=checkbox]");
  assert.equal(await boxes.count(), 4, "4 étapes au niveau 0");
  for (let i = 0; i < 4; i++) await boxes.nth(i).check();
  await page.waitForSelector("#bravo:not([hidden])");
  assert.match(await page.textContent("#bravo"), /Niveau réussi/);
  await page.waitForTimeout(700);
  if (shots) await page.screenshot({ path: `${shots}/niveau.png` });

  await page.click("#retour");
  await page.waitForSelector("#carte:not([hidden])");
  await page.waitForSelector("#bravo", { state: "hidden" });
  assert.equal(await page.isDisabled("[data-level='1']"), false, "niveau 1 débloqué");
  assert.equal(await page.evaluate(() => document.activeElement?.dataset.level), "0", "le focus revient sur la borne quittée");
  assert.match(await page.textContent("#xp"), /600/);

  // Les étapes s'expliquent et renvoient au guide.
  await page.click("[data-level='1']");
  await page.waitForSelector("#niveau:not([hidden])");
  assert.match(await page.textContent("#etapes"), /pytest tests\/test_p01\.py/);
  await page.click("#etapes li:nth-child(4) .etape-lien");
  await page.waitForSelector("#guide:not([hidden])");
  assert.equal(await page.isVisible("#guide-contenu #duel"), true, "le guide s'ouvre sur le duel");
  assert.match(await page.textContent("#guide-contenu"), /classes abstraites/i);
  if (shots) await page.screenshot({ path: `${shots}/guide.png` });
  await page.goto(`${URL}#guide-classes-abstraites`);
  await page.waitForSelector("#guide:not([hidden])");
  if (shots) await page.screenshot({ path: `${shots}/guide-python.png` });
  const guideWidth = await page.evaluate(() => document.documentElement.scrollWidth);
  assert.ok(guideWidth <= 360, `guide sans défilement horizontal (${guideWidth}px)`);
  await page.click("#guide [data-retour]");
  await page.waitForSelector("#carte:not([hidden])");

  await page.reload();
  await page.waitForSelector("[data-level='9']");
  assert.equal(await page.isDisabled("[data-level='1']"), false, "progression conservée");

  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  assert.ok(width <= 360, `pas de défilement horizontal (${width}px)`);
  assert.deepEqual(errors, [], "aucune erreur console");

  const broken = await browser.newPage();
  await broken.route("**/levels.json", (r) => r.fulfill({ status: 404, body: "" }));
  await broken.goto(URL);
  await broken.waitForSelector("text=Impossible de charger les niveaux");

  if (shots) {
    const desktop = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    await desktop.goto(URL);
    await desktop.waitForSelector("[data-level='9']");
    await desktop.screenshot({ path: `${shots}/carte-ordi.png` });
    await desktop.click("[data-level='0']");
    await desktop.waitForSelector("#niveau:not([hidden])");
    await desktop.screenshot({ path: `${shots}/niveau-ordi.png` });
  }
  console.log("smoke ok");
} finally {
  await browser.close();
  server.kill();
}
