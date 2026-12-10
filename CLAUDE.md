# Epitech-copilot — contexte pour Claude Code

Récap écrit le 10 décembre 2026, à partir de la conversation claude.ai (projet « Agent IA ») où l'idée 1 a été construite.

## Qui, quoi, pourquoi

- **Tom**, étudiant EPITECH (spécialité IA, touche au web). Projet perso pour **découvrir le RAG et le MCP** en construisant un premier agent IA.
- **Deux idées liées :**
  - **Idée 1 (ce repo, TERMINÉE)** : un RAG local sur le dossier `~/EPITECH` (sujets PDF, notes, notebooks, code), exposé via un serveur MCP.
  - **Idée 3 (repo `~/PERSONNAL-PROJECT/Portfolio-agent`, À FAIRE)** : un agent qui détecte un nouveau repo GitHub, rédige la fiche du projet grâce au RAG de l'idée 1, et la propose au portfolio ; plus un chatbot public « Ask Tom » sur le portfolio. **L'idée 3 réutilise le module `rag/` de ce repo tel quel.**
- Docs de référence dans le projet claude.ai « Agent IA » : *Idée 1 Copilote projets EPITECH* et *Idée 3 Pipeline GitHub → Portfolio + chatbot « Ask Tom »*.

## Règles de travail (importantes)

- **Claude écrit tout le code. Tom ne code pas** : son but est de comprendre. À chaque étape, expliquer ce que fait le code, pourquoi ce choix, quelle notion (RAG, MCP, agent) il illustre, et **comment observer le résultat** (script de test, sortie à regarder).
- Questions d'organisation (structure, prochaine étape) : répondre directement, sans questions inutiles.
- Échanges en **français**, informels et concis.
- **Git autorisé sur ces deux repos perso** : schéma `main` ← `dev` ← `feat/xxx` ou `fix/xxx`. Travailler sur une branche `feat/`/`fix/` créée depuis `dev`, la fusionner dans `dev` (`--no-ff`) une fois validée par Tom, puis `dev` dans `main` quand une étape est stable. Supprimer en local les branches fusionnées (Tom les supprime sur GitHub).
- **Commits** : une seule ligne courte, ex. `feat(rag): indexation incrémentale`. **Pas de corps, aucune mention de Claude ou d'une IA, pas de `Co-Authored-By` ni de lien de session.** Auteur : Tom Ostermann.
- Tester avant de livrer, et dire honnêtement quand une prédiction était fausse.

## Ce qui a été construit (idée 1)

Stack, tout en local, aucune API payante :

| Brique | Choix | Pourquoi |
|---|---|---|
| Python | 3.12 via `uv` (`.python-version`, `requires-python <3.14`) | 3.15 trop récent pour ChromaDB/onnxruntime |
| LLM | Ollama `qwen2.5:7b`, température 0,1, `num_ctx` 8192 | Local, bon en appel d'outils (utile pour l'agent de l'idée 3) |
| Embeddings | Ollama `bge-m3` (1024 dim), sans préfixe | Multilingue : question FR → sujet EN. nomic-embed-text classait les notes FR avant les sujets EN |
| PDF | PyMuPDF + normalisation Unicode NFKC | pypdf collait les mots des sujets EPITECH (« Youarepartof… ») |
| Base vectorielle | ChromaDB 1.5, `data/chroma`, collection `epitech-bge-m3`, cosinus | Persistante, métadonnées filtrables |
| MCP | SDK Python **v2.3** : `from mcp.server.mcpserver import MCPServer` | En v2, `FastMCP` a été renommé `MCPServer`. **Lire le paquet installé plutôt que supposer l'API v1** |

Arborescence :

```
config.yaml            # tout le paramétrage (chemins, extensions, exclusions, chunking, modèles, k, langue)
rag/
  __init__.py          # API publique : rag.index(path), rag.search(query, k, project=, ext=), rag.load_config
  config.py            # dataclass Config chargée depuis le YAML (chemins relatifs résolus depuis le fichier)
  loaders.py           # parcours + lecture (PDF, .ipynb sans sorties, texte/code), métadonnées, hash SHA-256
  chunking.py          # découpage récursif (titres > paragraphes > lignes > phrases ; class/def pour le code)
  embeddings.py        # Embedder Ollama par paquets ; en-tête "Projet X — chemin" ajouté avant vectorisation
  store.py             # VectorStore Chroma : ids "chemin#n", query avec filtres, état pour l'incrémental
  indexer.py           # indexation incrémentale (mtime puis hash), reconstruction si réglages changent
  search.py            # recherche + filtres projet / extension, list_projects
  answer.py            # génération : prompt à extraits numérotés, citations [n], refus d'inventer
servers/docs_server.py # serveur MCP stdio : list_epitech_projects, search_epitech_docs
scripts/               # un script de test/observation par étape (voir plus bas)
```

Étapes réalisées, chacune testée :

1. **Environnement** : `scripts/check_env.py`.
2. **Chargement** : environ 770 fichiers gardés sur 38 000 (exclusions `.next`, `node_modules`, `data`, `cache`, `*.min.js`…). La limite de taille ne s'applique qu'au texte brut : les notebooks sont gros à cause de leurs sorties, qu'on jette. `scripts/inspect_docs.py`.
3. **Chunking** : 1000 caractères, overlap 150, page de départ gardée pour les PDF. `scripts/inspect_chunks.py`.
4. **Embeddings et stockage** : `scripts/peek.py` (recherche brute, sans LLM), `scripts/compare_prefixes.py`.
5. **Indexation incrémentale** : relance sans changement en environ 0,5 s ; un sous-dossier n'affecte jamais les autres ; un fichier n'est jamais coupé entre deux paquets (reprise propre après plantage) ; reconstruction auto si modèle/préfixe/chunking changent (`PIPELINE_VERSION` dans `indexer.py`). `scripts/build_index.py [chemin] [--full] [--duplicates]`.
6. **Recherche + génération** : `scripts/ask.py` (mode conversation sans argument ; `--project`, `--ext`, `--context`). Test de référence sur START TREK : 4/4 justes et sourcées, dont un piège (nom du prof) où il refuse d'inventer. La consigne de langue est répétée **en fin de prompt** (sinon qwen répondait en anglais après des extraits anglais).
7. **Serveur MCP** : descriptions de paramètres via `Annotated[..., Field(description=...)]` (c'est ce que lit le LLM client), `k` borné 1–20 dans le schéma, `readOnlyHint`, erreurs prévues via `ToolError` (le SDK v2 masque le message des autres exceptions). Testé avec `scripts/mcp_client.py` **et avec l'app Claude desktop** (config `~/Library/Application Support/Claude/claude_desktop_config.json`, entrée `epitech-docs` lancée par `/opt/homebrew/bin/uv run --directory <ce repo> python servers/docs_server.py`) : le modèle a appelé `list_epitech_projects` puis `search_epitech_docs(project="STARTTREK", file_types=["pdf"])` tout seul et a trouvé le bon passage.

**Les 6 critères de réussite de l'idée 1 sont validés.** Tout est dans `main` (dernier merge : `e073173 merge dev into main: serveur mcp`).

Décisions de périmètre : le MCP Notion et l'agent de l'idée 1 ont été **retirés** (ils ne servaient qu'à l'idée 1 ; l'idée 3 a son propre agent).

Pour tout lancer (app Ollama ouverte) :

```bash
uv sync
uv run python scripts/build_index.py
uv run python scripts/ask.py
uv run python scripts/mcp_client.py "..." --project STARTTREK
npx @modelcontextprotocol/inspector uv run python servers/docs_server.py
```

## Ce qu'il reste à faire, dans l'ordre

### 0. Petits restes (5 minutes)

- Vérifier que `main` et `dev` sont poussés (`git status -sb`, `git log origin/main..main`).
- Le terminal de Tom a une variable `VIRTUAL_ENV` qui pointe vers `EPITECH/BACH-2-ANNEE/STARTTREK/.venv` (warning `uv` à chaque commande) : retirer la ligne `export VIRTUAL_ENV=...` de `~/.zshrc`.
- Optionnel : supprimer l'ancienne collection nomic (`epitech`) dans `data/chroma`.

### 1. Rendre `rag/` installable comme paquet — BLOQUANT pour l'idée 3

La doc de l'idée 3 impose de **réutiliser `rag/` en l'installant comme dépendance depuis ce repo, pas en le copiant** (et de faire toute modification de `rag/` ici). Aujourd'hui `pyproject.toml` a `[tool.uv] package = false` : le repo n'est pas installable. À faire, sur une branche `feat/package` :

- ajouter un `[build-system]` (ex. hatchling) et déclarer seulement le paquet `rag` (pas `scripts/` ni `servers/`) ;
- vérifier que `rag` n'a aucune dépendance cachée vers ce repo (chemins, `config.yaml` par défaut lu depuis le dossier courant : l'idée 3 passera toujours son propre config via `rag.load_config(chemin)` / `config=`) ;
- garder `mcp` hors des dépendances de `rag` si possible (dépendance optionnelle ou groupe à part) ;
- tester depuis un dossier vide : `uv add git+https://github.com/tomostermann/Epitech-copilot@v0.1.0` puis `import rag` ;
- poser un tag `v0.1.0` pour que l'idée 3 épingle une version.

### 2. Améliorations optionnelles (non bloquantes, à faire seulement si un besoin apparaît)

- Logs `httpx` du serveur MCP (une ligne INFO par appel Ollama, sur stderr) : les baisser.
- Recherche hybride (vecteurs + BM25) : la recherche vectorielle rate les identifiants exacts (code `84`, nom de fonction).
- Comparer les tailles de chunks 500 / 1000 / 2000 sur les mêmes questions.

### 3. Idée 3 — prérequis

- **Tom doit choisir la version du portfolio** à utiliser. Le dossier `PORTFOLIO` a été sorti d'`EPITECH` (il en garde 2–3 versions ailleurs) et il prépare une nouvelle version. La doc de l'idée 3 cite encore l'ancien chemin `EPITECH/BACH-1-ANNEE/PORTFOLIO/portfolio-tom-ostermann-v2` (Vite + vanilla JS) : à mettre à jour une fois le choix fait.
- Lire la doc de l'idée 3 en entier avant de commencer.

### 4. Idée 3 — volet A : pipeline GitHub → portfolio (agent admin, local)

Décisions déjà prises : détection par **polling** de l'API GitHub (pas de webhook, l'agent tourne en local) ; lien repo ↔ dossier local par **même nom** (attention : les dossiers EPITECH sont en MAJUSCULES, ex. `STARTTREK`, comparer sans tenir compte de la casse) ; seuls les repos avec le **topic GitHub `portfolio`** ; contenu du site sorti dans `content/projects.json` ; **validation Pydantic** avant toute écriture ; **human-in-the-loop** (l'agent propose sur une branche ou en brouillon, Tom relit, fusionne et déploie) ; **serveur MCP GitHub écrit à la main** (objectif d'apprentissage).

1. **Contenu du portfolio en JSON** : sortir les projets dans `content/projects.json`, adapter le JS pour l'afficher, définir le schéma d'une fiche (Pydantic).
2. **Serveur MCP Portfolio** : `list_projects`, `get_project` (lecture, `readOnlyHint`) ; `add_project`, `update_project` (écriture validée par le schéma, sur une branche à part ou en brouillon, sans `readOnlyHint`).
3. **Serveur MCP GitHub** : `list_repos` (avec topics) et `get_repo` (nom, README, langages).
4. **Rédaction de la fiche** : repo GitHub + `rag.search(..., project=<dossier du même nom>)` → brouillon de fiche conforme au schéma.
5. **Agent admin lancé à la main** : boucle agent avec qwen2.5 (appel d'outils) qui orchestre MCP GitHub → RAG (via `servers/docs_server.py` de ce repo) → rédaction → MCP Portfolio, puis présente le brouillon à Tom.
6. **Automatisation** : polling, mémorisation des repos déjà traités, filtre topic `portfolio`, `rag.index("<chemin du nouveau projet>")` incrémental, message clair si le dossier local est introuvable.

### 5. Idée 3 — volet B : chatbot public « Ask Tom »

7. **RAG du portfolio** : indexer `projects.json`, le CV et les compétences avec le module `rag/` (config et collection séparées).
8. **Chatbot** : backend léger, recherche dans ce RAG, **outils de lecture seule uniquement** (`list_projects`, `get_project`).
9. **Intégration au site** : widget de chat dans la direction artistique du portfolio.
10. **Mise en ligne** : hébergement du backend, clé d'API côté serveur seulement, limite de requêtes par visiteur. **Décision ouverte** : Ollama ne tourne que sur le Mac de Tom, donc un chatbot en ligne demandera soit un LLM hébergé/API, soit un hébergement capable de faire tourner un modèle.

Critères de réussite de l'idée 3 : voir la doc (topic `portfolio` → déclenchement au prochain polling ; repo sans topic ou déjà traité ignoré ; erreur claire si dossier introuvable ; fiche conforme au schéma et validée par Tom ; rien en ligne sans validation ; chatbot sans aucun outil d'écriture ; une tentative de prompt injection ne modifie rien).
