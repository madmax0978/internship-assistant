# Data sources and licences

| Folder / file | Content | Source | Licence |
|---|---|---|---|
| `corpus/rules/` | 14 official "fiches pratiques" on internships (stage) and work-study contracts (apprentissage, professionnalisation) | service-public.gouv.fr (Direction de l'information légale et administrative) | Licence Ouverte / Open Licence Etalab 2.0 |
| `corpus/jobs/` | 34 job descriptions (fiches métiers) | ROME open data, France Travail (https://www.data.gouv.fr/datasets/repertoire-operationnel-des-metiers-et-des-emplois-rome/) | Licence Ouverte / Open Licence Etalab 2.0 |
| `offers.json` | 27 internship / work-study offers | **Fictional**, written for this project (invented companies), in a format inspired by the France Travail offers API | — |
| `profile.json` | the student's CV | **Fictional** (no real personal data) | — |
| `applications.json` | applications already sent at the start | **Fictional** | — |

The corpus can be rebuilt with `python scripts/build_corpus.py` (downloads the pages again and converts them to markdown).
The offers are fictional on purpose: a live API returns different offers every day, so the task results could not be
checked by code or reproduced. The search tool could be pointed at the France Travail API (free key) without changing the agent.
