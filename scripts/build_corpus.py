"""Rebuild the RAG corpus from public sources (you do not need to run it: the result is in data/corpus/).

    python scripts/build_corpus.py

1. data/corpus/rules/ : official "fiches pratiques" from service-public.gouv.fr about internships
   and work-study contracts (Licence Ouverte / Etalab 2.0). The article is converted to markdown
   with pandoc.
2. data/corpus/jobs/  : job descriptions ("fiches métiers") from the ROME open data of France Travail
   (Licence Ouverte / Etalab 2.0), for the jobs that engineering / business students target.
"""
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RULES_DIR = ROOT / "data" / "corpus" / "rules"
JOBS_DIR = ROOT / "data" / "corpus" / "jobs"
HEADERS = {"User-Agent": "Mozilla/5.0 (student project)"}

SERVICE_PUBLIC = [
    "F16734",  # Stage d'un étudiant en milieu professionnel
    "F32131",  # Gratification minimale d'un stagiaire
    "F13881",  # Stagiaire et comité social et économique
    "F382",    # Faire un stage dans une entreprise en Europe
    "F637",    # Stage dans la fonction publique
    "F19846",  # Remboursement des frais de transport
    "F2918",   # Contrat d'apprentissage
    "F15478",  # Contrat de professionnalisation
    "F31704",  # Apprentissage ou professionnalisation : différences
    "F34153",  # Contrat de professionnalisation : tuteur
    "F31633",  # Médiateur de l'apprentissage
    "F3059",   # Apprentissage dans la fonction publique
    "F13609",  # Permis de conduire d'un apprenti
    "F33173",  # Aide Mobili-Jeune
]

ROME_CODES = [
    "M1405", "M1419", "M1811", "M1805", "M1855", "M1827", "M1856", "M1812", "M1814", "M1828",
    "M1853", "M1824", "M1851", "M1815", "M1806", "M1841", "M1201", "M1202", "M1204", "M1203",
    "M1502", "M1501", "M1703", "M1705", "M1718", "M1707", "M1429", "M1101", "H1406", "H1206",
    "H1520", "K1906", "K1903", "E1112",
]


def fetch_service_public(fiche_id):
    url = f"https://www.service-public.gouv.fr/particuliers/vosdroits/{fiche_id}"
    page = requests.get(url, headers=HEADERS, timeout=30).text
    title = re.search(r"<title>([^<|]*)", page).group(1).strip().replace("&#39;", "'")
    article = page[page.find("<article"): page.find("</article>") + 10]
    markdown = subprocess.run(["pandoc", "-f", "html", "-t", "gfm-raw_html", "--wrap=none"],
                              input=article, capture_output=True, text=True, check=True).stdout
    markdown = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown)          # images
    markdown = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", markdown)      # keep link text only
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    # keep only the content: cut the footer (laws, online services, help, feedback form)
    footer = re.search(r"^## (Textes de loi|Services en ligne|Qui peut m'aider|Questions \? Réponses|"
                       r"Cette page vous a-t-elle|Vos remarques)", markdown, re.M)
    markdown = markdown[: footer.start()] if footer else markdown
    noise = (r"Vérifié le|Direction de l'information légale|Imprimer|Partager|Voir aussi|Allo Service Public|"
             r"Le lien vers cette page|Tout déplier|Répondez aux questions successives|^# ")
    lines = [l.replace(": titleContent", "") for l in markdown.splitlines() if not re.search(noise, l)]
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    body = body.replace("\xa0", " ").replace("\u202f", " ")  # non-breaking spaces -> spaces
    return f"# {title}\n\nSource : service-public.gouv.fr, fiche {fiche_id} ({url})\n\n{body}\n"


def items(block, key):
    return [item["libelle"] for group in (block or {}).get(key, []) for item in group.get("items", [])]


def rome_to_markdown(fiche):
    rome = fiche["rome"]
    comp = fiche.get("competences") or {}
    lines = [f"# Fiche métier {rome['code_rome']} : {rome['intitule']}", "",
             f"Source : répertoire ROME de France Travail, code {rome['code_rome']}.", "",
             "## Définition", "", fiche.get("definition", "").strip(), "",
             "## Accès au métier", "", (fiche.get("acces_metier") or "").strip(), "",
             "## Autres appellations", "", ", ".join(a["libelle"] for a in fiche.get("appellations", [])[:15]), ""]
    for title, block, key in [("Savoir-faire", comp.get("savoir_faire"), "enjeux"),
                              ("Savoir-être professionnels", comp.get("savoir_etre_professionnel"), "enjeux"),
                              ("Savoirs", comp.get("savoirs"), "categories")]:
        values = items(block, key)
        if values:
            lines += [f"## {title}", "", *[f"- {v}" for v in values[:40]], ""]
    contexts = [f"{g['libelle']} : {', '.join(i['libelle'] for i in g.get('items', []))}"
                for g in fiche.get("contextes_travail") or []]
    if contexts:
        lines += ["## Contextes de travail", "", *[f"- {c}" for c in contexts], ""]
    sectors = [s["libelle"] for s in fiche.get("secteurs_activite") or []]
    if sectors:
        lines += ["## Secteurs d'activité", "", ", ".join(sectors), ""]
    return "\n".join(lines)


def main():
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for fiche_id in SERVICE_PUBLIC:
        (RULES_DIR / f"{fiche_id}.md").write_text(fetch_service_public(fiche_id), encoding="utf-8")
        print("rules", fiche_id)
    raw = requests.get("https://api.francetravail.fr/api-nomenclatureemploi/v1/open-data/json", timeout=120).content
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name = next(n for n in archive.namelist() if "fiche_emploi_metier" in n)
        fiches = json.loads(archive.read(name).decode("latin-1"))
    by_code = {f["rome"]["code_rome"]: f for f in fiches}
    for code in ROME_CODES:
        (JOBS_DIR / f"{code}.md").write_text(rome_to_markdown(by_code[code]), encoding="utf-8")
        print("jobs ", code)


if __name__ == "__main__":
    sys.exit(main())
