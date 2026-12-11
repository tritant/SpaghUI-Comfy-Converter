# SpaghUI Comfy Converter 2.0.0

Converts ComfyUI custom-node packs (ZIP or GitHub) into native SpaghUI packs and installs them. The original Python and JavaScript run unchanged on a private bridge runtime embedded in each converted pack; no ComfyUI install, Node.js or SpaghUI patch is needed. Tested with rgthree-comfy, ComfyUI-KJNodes, ComfyUI_essentials, WAS Node Suite v3 and several model packs. Nodes that patch ComfyUI model internals only work where SpaghUI has a native engine for that model family.

Documentation below is in French.

Un seul moteur d'exécution : sources Python originales (`source/`, inchangées), contrat natif SpaghUI, runtime privé autonome par pack. Les scripts JS sont copiés dans `web/` avec de petites réécritures (voir plus bas). Le rapport de compatibilité lit le pack sans l'exécuter et vérifie les noms d'API ComfyUI contre le pont lui-même. Aucun Node.js, ComfyUI ni patch de SpaghUI requis pour la conversion.

## Installation et mise à jour

Installer le ZIP du convertisseur via le Manager et redémarrer. Ajouter **ComfyUI Pack Converter** (Utilities / Developer Tools). Choisir le ZIP original ou l'URL GitHub du pack et les dépendances éventuelles.

**Mise à jour d'un pack chargé :** cocher `Replace` et reconvertir, sans rien désactiver. Le convertisseur fusionne les données utilisateur et prépare la nouvelle version à côté du pack (`data/custom_nodes/.<pack>.pending`). Elle est appliquée au prochain redémarrage de SpaghUI, avant le chargement du pack, en reprenant les fichiers utilisateur modifiés entre-temps (presets, caches). Un seul redémarrage suffit. Exception : un pack converti avec une version antérieure à DEV16.1 ne sait pas encore appliquer une mise à jour préparée. Pour lui, une seule fois : désactiver le pack, redémarrer, reconvertir avec `Replace`, réactiver, redémarrer. En CLI : `python convert.py MonPack.zip -o <SpaghUI>/data/custom_nodes --force` (même comportement). `--zip` exporte un ZIP propre sans les données utilisateur de l'installation précédente.

Les ZIP de plus de 150 Mo sont envoyés par morceaux depuis l'interface. Le bouton **Check installed packs** liste les packs convertis : état de chargement, erreurs, mise à jour en attente, dépendances Python et installation de celles qui manquent.

Les packs générés sont autonomes. La DEV16 doit reconvertir les sources originales pour appliquer les corrections au runtime embarqué. Aucun ancien moteur statique n'est distribué.

## Corrections conservées depuis DEV15

- Les patches de poids arbitraires, wrappers UNet, CFG et options de modèle non supportés et modifications CLIP non supportées sont refusés explicitement au lieu d'être ignorés. Les LoRA natives et les deux hooks de masque réellement utilisés par FaceRefine sont conservés dans le moteur H3. Ce refus n'est pas une implémentation de ces API.
- Les images et batches conservent une copie CPU exacte des tenseurs sur la valeur native elle-même, avec contrôle des modifications de pixels pour les images PIL individuelles. Les runtimes indépendants peuvent lire ce contrat commun sans dépendre du convertisseur. Les séries reconstruites à partir de frames conservent également leur précision. Les opérations natives qui recréent des images peuvent naturellement changer les valeurs. Les autres objets, modèles et caches ne sont pas soumis à une garantie générale de libération VRAM.
- L'installation transactionnelle fusionne les données avant de régénérer les copies du frontend, les dépendances et les diagnostics. Inventaire SHA256, suppressions utilisateur conservées, conflits upstream refusés, sauvegarde intégrale pour la première migration sans inventaire. Les fichiers générés `_compat`, `web`, `_native` ne sont pas des dossiers de stockage utilisateur. `.bridge-data` est temporaire. Le ZIP exporté reste propre.
- Verrou système tenu pendant le chargement du pack : le convertisseur ne peut plus le remplacer tant que le processus le conserve. Il exclut aussi ses propres installations concurrentes. Pas de garantie contre les modifications externes ou opérations d'autres installateurs ignorant ce verrou. Ne pas manipuler le fichier `.install.lock` pendant l'exécution.
- DynamicCombo distingue les champs homonymes dont les contrats diffèrent. MultiCombo simple : entrée JSON validée (pas de widget multisélection graphique). Les INT dont le contrat dépasse 53 bits gardent un champ numérique borné aux entiers exacts de JavaScript ; le backend les lit toujours comme int Python exacts. Les scripts originaux qui imposent eux-mêmes un Number JavaScript restent limités.
- Validation `input_types` des producteurs convertis d'autres packs lorsque le contexte workflow est fourni par l'exécution native. Les ports natifs ambigus et les graphes sans contexte sont refusés plutôt que devinés.
- Visibilité des widgets par instance, préservation des sockets connectés, LiteGraph lexical privé, événements synchrones isolés et événements ambigus ignorés, nettoyage des graphes observés devenus vides, diagnostic des erreurs d'import frontend. Le registre global résiduel ne sert qu'aux constantes ; les scripts imposant explicitement un registre global ne sont pas entièrement compatibles.
- Archives illisibles signalées, recherche de modèles protégée contre les cycles de liens, transferts temporaires abandonnés purgés au démarrage et après expiration, rapports d'import généré et réexports V3 améliorés. Les états du rapport restent des diagnostics, pas une certification.

## DEV16 : extension des contrats

- DynamicCombo imbriqué, DynamicSlot et Autogrow dans les branches : projection finie des champs et validation des branches actives. Les sélecteurs restent des widgets locaux. La validation de tous les schémas V3 arbitraires n'est pas garantie.
- GraphBuilder et expansion V1/V3 : exécution des sous-graphes locaux en réutilisant le même adaptateur, avec détection des cycles, limites de profondeur (16), de nodes (256) et de listes (4096). Les IDs sont éphémères. Les références externes, raw links, classes non enregistrées dans le pack et propagation d'ExecutionBlocker ne sont pas pris en charge.
- Qwen Image 2.1 / Krea 2 : adaptateur expérimental pour conditioning, latents image, VAE, sampling explicite du bruit et des sigmas, LoRA fichier via le chargeur natif. Aucun moteur de poids concurrent. Image seule, batch 1, pas de masques ni conditioning par zones. Les formes latentes non identifiées ne sont pas converties arbitrairement en latents natifs. Parité GPU non vérifiée. Le sampling Krea a été testé avec un prédicteur synthétique, pas avec les vrais poids. Le chemin Qwen 2.1 n'a pas été validé en inférence.
- Patches additifs de poids sur les modules torch ordinaires du pack, avec restauration et changement de clone. CFG et post-CFG personnalisés appliqués par l'adaptateur image-flow. Un MODEL avec callbacks reste un objet bridge pour les consommateurs convertis : un sampler natif ne peut pas les exécuter. Les patches de poids arbitraires de modèles natifs, wrappers UNet, hooks AV H3 non portés et formats complexes restent explicitement refusés. Les demandes de tiling et d'options VAE qui ne sont pas réellement appliquées sont refusées.
- KSampler Advanced transmet disable_noise, start_step, last_step et force_full_denoise ; contrôle des indices de bruit et correction du débordement de seed. Les options de sampler non portées sont refusées.
- H3 : réutilisation des poids DiT CPU entre appels consécutifs du même node, si le budget RAM le permet. Les hooks et LoRA restent limités à chaque sampling ; le cache est libéré avant l'encodage texte/VAE et en fin d'exécution. Le test vérifie les chargements simulés, pas le gain réel Full Batch. Les clips passant par d'autres composants peuvent toujours recharger le DiT.
- Les timers lexicaux, microtasks, requestAnimationFrame et menus contextuels du bridge restaurent le graphe propriétaire. Ne couvre pas les continuations arbitraires après await, les appels explicites à window ou les callbacks tiers non encapsulés.

## Proposition native facultative

Le convertisseur fonctionne sans patch. L'accès aux nodes jamais montés, la lecture de la topologie complète et les éditions natives sont disponibles si l'hôte expose `getGraphSnapshot` et `editGraph`. La proposition séparée `SpaghUI_Node_Editor_Graph_API_Proposal.patch` (non incluse dans cette archive) ajoute ces API à la version SpaghUI de référence (main du ZIP fourni). Elle utilise les règles natives de compatibilité/cycles et l'historique, filtre les champs password dans les snapshots et limite les éditions à la toile active. Sans cette API, le graphe observé actuel reste utilisé. Le patch n'est pas appliqué automatiquement. Les tests de pont utilisent une fixture simulée de cette API ; intégration dans le vrai navigateur non validée. Les modifications complexes de clusters et l'import d'un workflow ComfyUI ne sont pas implémentés.

## Limites et validation

Un seul runtime et aucun changement automatique à SpaghUI. Pas de sandbox pour les packs Python/JS non fiables. RelayVSR reste désactivé en attente de WAN natif (le rapport le classe « différé », pas « manquant ») ; flash hors chantier. L'ensemble des moteurs natifs, des hooks ComfyUI, des contrats V3 et des callbacks JS asynchrones ne peut pas être annoncé compatible. `IS_CHANGED` reste prudent (volatile). Les vrais tests Windows/GPU restent nécessaires.

Les tests de développement (`dev16_dynamic.py`, `dev16_models.py`, `dev16_graph.mjs`) et le patch de proposition ne sont pas inclus dans cette archive. Utiliser une installation SpaghUI jetable pour les tests qui installent des packs, et lancer les tests de serveur séquentiellement (verrou de chargement des packs). Les tests CPU sur modèles miniatures et les fixtures Chromium ne remplacent pas une génération GPU ni une session complète dans SpaghUI.

## DEV16.1 : corrections

- Requêtes DELETE/PUT/PATCH sans corps (fetch et XHR des scripts du pack) : envoyées avec `{}`, SpaghUI refusant un POST vide (ex. « Delete Categories Preset » de CreaPrompt).
- `VALIDATE_INPUTS(input_types)` : un producteur natif SpaghUI donne son type ComfyUI (IMAGE, STRING, MODEL...; INT ou FLOAT d'après la valeur), un type inconnu donne `"*"`. Plus de refus pour les nodes « any type » branchés sur un node natif. Sans contexte de workflow, les types sont déduits des valeurs.
- Rapport de compatibilité : l'AST ne sert plus qu'à lire le pack. Les noms trouvés sont vérifiés en important les shims du pont dans un processus séparé (`converter/probe.py`) : `ok`, `missing`, `not_bridged` (lève `NotBridged`), `deferred` (mis de côté volontairement, ex. RelayVSR), `unknown`. Fin des faux « manquants » (ex. `KSampler.SAMPLERS`) et du bruit `partial`/`unverified`. Hors de SpaghUI (CLI), les modules de SpaghUI absents sont remplacés par des valeurs inertes pendant la vérification.
- Champs texte multilignes : un node qui en a au moins un visible reprend la mise en page texte de SpaghUI (grandes cases qui suivent la taille du node), comme dans ComfyUI. Les champs internes `*_json` / `*_config` ne comptent pas.
- Mise à jour d'un pack chargé : préparée puis appliquée au redémarrage (voir plus haut).
- ZIP > 150 Mo envoyés par morceaux ; bouton **Check installed packs** de retour.
- URL `/extensions/<dossier du pack>/…` : servies par le pont (nom du dossier d'origine, sans `-main`/`-master`, nom du projet, identifiant du pack) et réécrites dans les chaînes JS, les `url()` CSS et le HTML du dossier web.
- Réécriture des scripts : les `import` (fetch, LiteGraph, timers) ne sont ajoutés qu'aux modules ES ; un script classique (bibliothèque chargée par `<script src>`) n'est plus cassé. `window.fetch(…)`, `globalThis.fetch(…)` et `self.fetch(…)` passent aussi par le fetch du pack.
- Seeds 64 bits (`max: 0xffffffffffffffff`) : champ numérique, borné aux entiers exacts de JavaScript ; le backend lit toujours des entiers exacts.
- Verrou du pack : au démarrage, jusqu'à 15 s d'attente que l'ancien processus le libère (redémarrage sous Linux).

## DEV16.2 : fusion de modèles

- `comfy.lora` (réécrit pour le pont) : `load_lora`, `calculate_weight`, `model_lora_keys_unet`. LoRA (alpha, LoCon avec poids `mid`, DoRA), LoHa, LoKr, `diff`, `diff_b`, `set`. Résultats identiques à ComfyUI sur un jeu de tests synthétique (écart 0). Non pris en charge (erreur explicite) : cœurs Tucker LoHa/LoKr, `reshape_weight`, GLoRA.
- `comfy.quant_ops` : layouts de `comfy_kitchen` (déjà dépendance de SpaghUI) et table `QUANT_ALGOS` (`int8_tensorwise`, `w6a8_int8`, `asym_w4a8_int8`, `convrot_w4a4`, `float8_e4m3fn`, `nvfp4`, `mxfp8`).
- `comfy.model_detection.unet_prefix_from_state_dict` ; `model_config_from_unet` répond `None` (pas de classes de modèles ComfyUI dans SpaghUI).
- `comfy.utils.convert_old_quants`, `comfy.model_management.total_ram`, `comfy.memory_management.extra_ram_release` (voir DEV16.3).
- `comfy.sd.load_diffusion_model_state_dict` : les chargeurs de SpaghUI lisent des fichiers. Le MODEL est construit depuis le fichier que le node vient d'écrire (sauvegarde activée, retrouvé par ses tenseurs et métadonnées), sinon depuis une copie temporaire (`tmp/comfy_bridge/bridge_models`) écrite tenseur par tenseur (voir DEV16.4). La famille (H3, Krea 2, Qwen) est détectée par SpaghUI.
- Pack sans aucun node : le message cite les modules ComfyUI que le pack n'a pas pu importer (souvent masqués par un `try/except` dans son `__init__`). Le rapport de conversion les liste aussi.

## DEV16.3 : libération de la mémoire de SpaghUI

SpaghUI garde le transformer, l'encodeur de texte et les VAE résidents entre deux rendus. Les demandes de libération des packs agissent maintenant sur eux, avec le sens qu'elles ont dans ComfyUI :

- `comfy.model_management.unload_all_models()` : vide la VRAM (`park_inactive` de SpaghUI). Les poids gérés dynamiquement gardent leur copie en RAM ; un modèle que SpaghUI ne garde que sur le GPU est déchargé. Ex. FaceRefine avant la détection YOLO.
- `comfy.model_management.free_memory(octets, device)` : si la place manque, vide la VRAM, puis décharge complètement si ça ne suffit pas (RAM directement pour `cpu`).
- `comfy.memory_management.extra_ram_release()` : décharge complètement (RAM et VRAM) et renvoie la RAM rendue. Ex. TotalMerger avant la fusion (1,3 Go libérés sur le test).
- Rien n'est importé ni créé si SpaghUI n'a pas encore chargé de modèle. Les modèles déchargés sont relus sur disque au rendu suivant.

## DEV16.4 : copie temporaire du MODEL fusionné

- Un node inchangé n'est pas réexécuté (cache de résultats de SpaghUI) : ni fusion ni écriture. La copie temporaire n'est écrite que quand la fusion tourne vraiment (paramètres ou entrées changés), et jamais si `save` est activé.
- La copie temporaire vit tant qu'un résultat la référence (cache de SpaghUI compris), puis est supprimée. Plus d'élagage « 2 plus récentes » qui pouvait supprimer le fichier d'un résultat encore en cache. Les restes d'un processus précédent sont supprimés au premier usage.
- Réutilisation du fichier sauvé : seulement un fichier écrit pendant l'exécution en cours du node (même tenseurs, mêmes métadonnées). Un fichier plus ancien avec la même recette n'est plus repris (ses entrées ont pu changer sur le disque).

## DEV16.5 : événements sans long polling

Chaque pack converti présent sur la page tenait une requête d'événements ouverte 8 s (long polling). Un navigateur n'ouvre que 6 connexions par serveur : à partir de 5 ou 6 packs, toutes étaient prises et les autres requêtes des packs attendaient (ex. CreaPrompt ne chargeait plus ses catégories par défaut). Les événements sont maintenant relevés par requêtes immédiates : toutes les 150 ms quand il s'en passe, jusqu'à 1,75 s au repos, 5 s quand l'onglet est caché. Vérifié avec 7 packs chargés : requêtes des packs en 3 à 5 ms.

## DEV16.6 : imports `/scripts/…` à la racine

Les packs anciens importent `"/scripts/app.js"` (racine du serveur ComfyUI) au lieu de `"../../scripts/app.js"`. Ces chemins sont maintenant réécrits vers le pont du pack ; avant, les scripts ne se chargeaient pas (404). Trouvé avec ComfyUI_Custom_Switch.

## DEV16.7 : nodes de base ComfyUI et fichiers servis par le pack

Testé avec rgthree-comfy.

- Le module `nodes` fournit maintenant `LoraLoader`, `LoraLoaderModelOnly`, `CLIPTextEncode`, `EmptyLatentImage`, `ImageScale`, `ImageBatch`, `SaveImage` et `PreviewImage`, que certains packs appellent directement. Ce sont des réécritures : LoRA et encodage passent par le moteur natif du modèle.
- Nouveaux modules : `execution` (vide), `comfy_extras.nodes_latent.LatentBatch`, et `comfy_extras.nodes_clip_sdxl.CLIPTextEncodeSDXL`, qui renvoie une erreur claire faute d'encodeur SDXL.
- `aiohttp.TCPConnector` donne la même erreur explicite que `ClientSession`.
- Un fichier demandé sous `__web/` et absent du dossier web est cherché parmi les routes GET du pack. C'est l'équivalent ComfyUI de `../../x` depuis `/extensions/<pack>/`, par exemple `/rgthree/common/…` chez rgthree.

Limite constatée : les scripts qui dessinent sur le canvas LiteGraph (`LGraphCanvas`, `LiteGraph`, nodes virtuels sans Python) ne peuvent pas fonctionner, car SpaghUI n'a pas de LiteGraph.

### Nodes « ouverts » (entrées créées par le JavaScript)

Certains nodes déclarent un `optional` qui accepte n'importe quel nom (`FlexibleOptionalInputType` et ses copies). Dans ComfyUI, c'est leur JS qui ajoute les sockets. Dans SpaghUI, les ports d'un node sont fixés côté serveur, alors le pont les déduit de la façon dont la fonction lit ses `kwargs` (`runtime/open_inputs.py`, analyse AST au chargement) :

- `key.startswith("any_")` sur les clés donne une famille extensible `any_1…any_16`, avec un port de plus à chaque branchement ;
- `kwargs.get("x")` ou `"x" in kwargs` donne un port optionnel `x` ;
- `kwargs["x"]` donne un port obligatoire `x` ;
- une simple boucle sur tous les `kwargs`, sans nom lisible, donne la famille générique `input_1…input_16`.

Les noms déclarés dans `hidden` sont ignorés. Les ports de type `*` reçoivent maintenant la forme ComfyUI d'une valeur native : une image devient un tenseur IMAGE, et un latent, un modèle, un CLIP ou un VAE leur objet ComfyUI. À la sortie, une valeur ComfyUI reconnaissable redevient native.

Limite : les entrées que le JS crée comme widgets (valeurs saisies, pas câbles), par exemple chez Power Lora Loader, n'ont pas d'équivalent.

### Scripts qui utilisent LiteGraph directement (rgthree)

- `LGraphCanvas`, `LGraphNode`, `LGraph`, `LGraphGroup` et `LLink` sont importés dans chaque script du pack depuis sa façade, comme `LiteGraph`, et ne sont jamais partagés via `window`. `LGraphCanvas` est une coquille : ses prototypes peuvent être patchés sans effet sur l'éditeur. Nouvelles constantes LiteGraph : directions, formes, `isValidConnection`, etc.
- `LiteGraph.ContextMenu` est une fonction constructeur, comme dans LiteGraph, pour que les packs puissent l'envelopper (`existing.apply(this, arguments)`).
- Les types de nodes serveur sont enregistrés par `LiteGraph.registerNodeType` après `beforeRegisterNodeDef`, comme dans ComfyUI. Un pack qui remplace la classe (rgthree) voit ses nodes créés avec sa classe.
- Les widgets dessinés sur canvas reçoivent `pointerdown`, `pointermove` et `pointerup`, et gardent leurs propres `mouse` et `computeSize`.
- Les valeurs des widgets ajoutés par le JS sont relues à chaque sauvegarde (`widgets_values` et `extra` dans `__comfy_state`) et envoyées en `kwargs` aux nodes ouverts. À la réouverture, un node qui redéfinit `configure` reçoit ses `widgets_values` (reconstruction des lignes de Power Lora Loader).
- Les scripts que le pack sert lui-même (`../../rgthree/common/…`) reçoivent au vol la même réécriture que ceux de `WEB_DIRECTORY` (`runtime/jsrewrite.py`, partagé avec le convertisseur).
- Une chaîne JS qui commence par `extensions/<dossier>/` (sans `/` initial) pointe vers le pont.

### Testé avec ComfyUI-KJNodes (273 nodes)

- **Imports manquants sans repli.** Un import de module ou de nom que le pont ne fournit pas, hors `try/except ImportError`, donne un substitut (`runtime/missing.py`) au lieu de faire échouer tout le pack. Le fichier se charge ; un node qui utilise l'API manquante échoue à l'exécution avec une erreur NotBridged. Les substituts sont des classes : un pack peut en hériter. Les imports protégés par `try` échouent comme avant, pour que le pack prenne son propre repli.
- **V3 `accept_all_inputs`** : traité comme un node ouvert. Les sockets sont déduits de `execute` et des familles numérotées déjà déclarées (`image_1`, `image_2` jusqu'à `image_16`), et les entrées non déclarées arrivent dans `execute(**kwargs)`. Un schéma V3 non convertible n'empêche plus le reste du pack de se charger.
- **Scripts qui lisent `window.comfyAPI.<module>`** (frontend ComfyUI récent) : liés aux modules de la façade du pack, et traités comme des modules ES même sans import.
- **Dossiers servis par le pack à la racine** (`web.static("/kjweb_async", …)`) : les chaînes JS qui y mènent pointent vers le pont.
- **`app.canvas`** hérite des méthodes de `LGraphCanvas`, qu'une extension peut envelopper (`showConnectionMenu`…).
- **Valeurs des sockets multi-types** (`IMAGE,MASK`, MatchType) : converties vers la forme ComfyUI, dans les deux sens.
- **Résultat sans sorties** : un node qui ne renvoie que des données d'interface laisse ses sorties vides, comme dans ComfyUI.
- **Nouveaux shims** : `comfy.comfy_types.node_typing.IO`, `comfy.cli_args`, `comfy_extras.nodes_mask.composite`, `nodes.ConditioningCombine` et `ConditioningConcat`, `model_management.intermediate_dtype`, `cast_to`, `in_training`, `raise_non_oom`, et `Types.VideoContainer` / `VideoCodec`.
- **Dossiers de modèles** : un dossier ajouté par un pack (`add_model_folder_path`) accepte toutes les extensions (polices…).

### Testé avec ComfyUI_essentials (85 nodes)

- **`ExecutionBlocker`** (`comfy_execution.graph`) : une sortie bloquée devient une sortie inactive SpaghUI. En aval, une entrée optionnelle ne reçoit rien et un node à entrée obligatoire est sauté, comme dans ComfyUI.
- **Node qui renvoie moins de valeurs que ses `RETURN_TYPES`** : les sorties manquantes restent vides. ComfyUI ne vérifie pas ce nombre.
- **Nouveaux shims** : `nodes.ConditioningZeroOut` et `ConditioningSetTimestepRange`. La plage de pas est transmise dans le conditioning ; c'est au moteur de l'appliquer.

## DEV16.8 : WAS Node Suite v3 (733 nodes)

- **Dossier web lu dans `pyproject.toml`** (`[tool.comfy] web = "web"`) quand `__init__.py` ne définit pas `WEB_DIRECTORY`, comme ComfyUI.
- **Modules `.mjs`** réécrits comme les `.js` : liaison au pont, LiteGraph, `comfyAPI`, URLs.
- **Démarrage du runtime une seule fois par pack.** SpaghUI importe le module web une fois par type de node ; avant, chaque import retéléchargeait la description complète du pack (2 Mo × 733 pour WAS) et des modules échouaient à se charger.
- **Combos multi-types** (`COMBO,STRING`, V3) : affichés en liste déroulante, comme dans ComfyUI.
- **`setDirtyCanvas`, `setSize`, `addOutput` et `removeOutput`** rafraîchissent maintenant le node : lignes masquées par le script (`widget.hidden`) et sorties retirées par le script (lignes LoRA et sorties `name_N` de Power LoRA Loader chez WAS).
- **Nouveaux shims** : `folder_paths.filter_files_content_types`, `comfy_api.latest._util.video_types`, `ImageSaveHelper._create_webp_metadata`, `VideoComponents.alpha` et `model_management.get_torch_device_name`.
