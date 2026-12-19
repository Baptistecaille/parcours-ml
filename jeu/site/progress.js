// Logique pure de la progression : aucune dépendance au DOM.

// v2 : dix niveaux. La clé v1 de l'ancien site (neuf niveaux, autre numérotation) est ignorée.
export const STORAGE_KEY = "parcours-ml/v2";
export const XP_PER_STEP = 100;
export const XP_PER_LEVEL = 200;

export const STEP_LABELS = {
  enonce: "Lire l'énoncé",
  explorer: "Explorer les données",
  tests: "Faire passer les tests",
  duel: "Gagner le duel",
  rapport: "Écrire le rapport",
};

export function emptyProgress() {
  return { done: {} };
}

function doneSteps(progress, levelId) {
  return progress.done[levelId] ?? [];
}

export function toggleStep(progress, levelId, stepId) {
  const current = doneSteps(progress, levelId);
  const next = current.includes(stepId)
    ? current.filter((s) => s !== stepId)
    : [...current, stepId];
  const done = { ...progress.done };
  if (next.length) done[levelId] = next;
  else delete done[levelId];
  return { ...progress, done };
}

export function isComplete(progress, level) {
  const done = doneSteps(progress, level.id);
  return level.steps.every((s) => done.includes(s));
}

export function isUnlocked(progress, levels, levelId) {
  if (levelId === 0) return true;
  if (doneSteps(progress, levelId).length > 0) return true;
  const previous = levels.find((l) => l.id === levelId - 1);
  return Boolean(previous) && isComplete(progress, previous);
}

export function currentLevel(progress, levels) {
  const open = levels.find(
    (l) => isUnlocked(progress, levels, l.id) && !isComplete(progress, l),
  );
  return open ? open.id : levels[levels.length - 1].id;
}

export function xp(progress, levels) {
  return levels.reduce((total, level) => {
    const steps = doneSteps(progress, level.id).filter((s) => level.steps.includes(s));
    return total + steps.length * XP_PER_STEP + (isComplete(progress, level) ? XP_PER_LEVEL : 0);
  }, 0);
}

function isValid(value) {
  if (!value || typeof value !== "object") return false;
  const { done } = value;
  if (!done || typeof done !== "object" || Array.isArray(done)) return false;
  return Object.entries(done).every(
    ([key, steps]) => /^\d+$/.test(key) && Array.isArray(steps)
      && steps.every((s) => typeof s === "string" && s in STEP_LABELS),
  );
}

export function load(storage) {
  try {
    const parsed = JSON.parse(storage.getItem(STORAGE_KEY));
    return isValid(parsed) ? { done: parsed.done } : emptyProgress();
  } catch {
    return emptyProgress();
  }
}

export function save(storage, progress) {
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(progress));
  } catch {
    // Stockage indisponible (navigation privée) : la partie continue sans sauvegarde.
  }
}

// Jusqu'où le sentier est fait : la suite ininterrompue de niveaux réussis depuis le départ.
export function trailEnd(progress, levels) {
  let end = 0;
  for (const level of levels) {
    if (!isComplete(progress, level)) break;
    end = Math.min(level.id + 1, levels[levels.length - 1].id);
  }
  return end;
}

// Ce qu'il faut faire à chaque étape (le code est entre accents graves), en une ou deux phrases, et la section du guide qui l'explique.
export function stepHelp(stepId, levelId) {
  const nn = String(levelId).padStart(2, "0");
  const texts = {
    enonce: "Lis l'énoncé en entier, en bas de cette page : le contexte, ce qu'il faut faire et ce que tu sauras faire à la fin.",
    explorer: "Dans un notebook, charge les données et regarde-les : taille, colonnes, valeurs manquantes ou bizarres, distribution de la cible, quelques graphiques.",
    tests: `Dans un terminal, à la racine du dépôt, lance \`pytest tests/test_p${nn}.py -v\`. L'étape est faite quand tous les tests sont verts (PASSED).`,
    duel: "Fais s'affronter un modèle de base et 2 ou 3 candidats sur les mêmes données avec la fonction `duel`, puis note le gagnant une seule fois sur le jeu de test.",
    rapport: "Écris une page en suivant `rapport_modele.md` : la question, la métrique, les résultats du duel, ton choix et ses limites.",
  };
  return { text: texts[stepId], guide: stepId };
}
