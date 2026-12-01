# SIVAC — Document de conception

Date : 2026-11-21 · Source : CAHIER_DE_CHARGES.md · Statut : à valider

## 1. Intention
Projet de cours : refonte complète d'un script de reconnaissance faciale en une application
de bureau de vidéosurveillance (SIVAC) à architecture propre, conforme au cahier des charges.
Ce qui sera évalué : la structure (Clean Architecture), les fonctionnalités des 4 phases, et une
démo qui tourne sur le PC Windows d'Ahmed.

## 2. Objectifs / non-objectifs / anti-objectifs
**Objectifs** — les 4 phases du cahier des charges, livrées en une seule passe, avec les vrais
modèles (InsightFace buffalo_l, FAISS, YOLOv8 + ByteTrack, YOLOv8-Pose), PyQt5, SQLite/SQLAlchemy.

**Non-objectifs** — affichage simultané de plusieurs caméras (une source active à la fois, chaque
source a un `camera_id` et ses zones) ; comptes utilisateurs ; entraînement de modèles ;
détection de violence par réseau de neurones (règles cinématiques uniquement, comme spécifié).

**Anti-objectifs** — interface qui gèle pendant l'inférence ; alerte perdue si le réseau tombe ;
visages envoyés vers un service cloud ; logique métier dans les widgets Qt.

## 3. Contraintes
- Windows, Python 3.11, CPU ou GPU NVIDIA. CPU : ≥ 8-12 FPS de traitement visé.
- InsightFace sous Windows peut exiger « Build Tools for Visual Studio » (documenté dans le README).
- Le dossier projet est sous OneDrive : `data/` (SQLite, index FAISS, snapshots) et les poids de
  modèles sont dans un chemin configurable `SIVAC_DATA_DIR`, par défaut `~/SIVAC_data` (hors OneDrive).
- Je ne peux pas exécuter la webcam, le GPU ni l'interface sur le PC : je vérifie la logique par
  tests unitaires ; la démo réelle est lancée par Ahmed.

## 4. Approches considérées
- **A. Tout le cahier des charges en une passe, vrais modèles partout** — ✅ choisie par Ahmed.
- B. Hexagonale stricte avec faux détecteurs et mode démo — écartée : plus de code d'abstraction.
- C. Comme B, phase par phase avec arrêts — écartée : plus lent.

Conséquence assumée de A : rien ne tourne de bout en bout tant que toutes les dépendances ne
sont pas installées. Je garde quand même les règles de comportement en fonctions pures (testables
sans modèle), car c'est gratuit et c'est ce qui casse le plus souvent.

## 5. Arborescence
Exactement celle de la section 3.1 du cahier des charges (`config/`, `core/`, `database/`,
`services/`, `ui/`, `assets/`, `data/`, `main.py`), plus `tests/` et `README.md`.
Règle de dépendance : `ui → core, services, database` ; `core` n'importe jamais `ui` ni PyQt.

## 6. Conception par module

### 6.1 Capture (`core/capture`)
- `StreamReader` : thread de lecture, file de taille 1 (on garde la dernière image → pas de retard).
  RTSP : reconnexion automatique avec back-off (1, 2, 4… max 30 s), statut exposé.
- `VideoFileReader` : lecture séquentielle sans saut (mode forensique), FPS et chemin source
  conservés pour remuxer l'audio à l'export.

### 6.2 Détection (`core/detection`)
- **Mon choix** : un seul modèle `yolov8n-pose.pt` avec `model.track(tracker="bytetrack.yaml",
  classes=[0], persist=True)` donne à la fois boîtes, Track IDs ByteTrack et 17 keypoints.
  `person_tracker.py` expose les pistes, `pose_estimator.py` les squelettes, depuis le même résultat.
  Raison : un seul passage réseau → tient l'objectif CPU. Option config pour un modèle de détection séparé.
- `face_engine.py` : InsightFace `buffalo_l` (SCRFD + ArcFace), embeddings 512-D normalisés L2.
  Reconnaissance exécutée tous les N frames par piste (défaut 5), pas à chaque image.
- **Association visage ↔ piste** : un visage est rattaché à la piste dont la boîte contient le
  centre du visage dans son tiers supérieur. L'identité d'une piste = vote majoritaire sur les
  dernières reconnaissances (fenêtre 7) ; score affiché = moyenne des similarités gagnantes.

### 6.3 Index vectoriel (`database/vector_store.py`)
- `faiss.IndexIDMap(IndexFlatIP(512))`, ID FAISS = `FaceEmbedding.id` → suppression possible.
  (Recherche exhaustive O(N), < 1 ms pour quelques milliers de visages ; le « O(log N) » du cahier
  des charges ne s'applique pas à un index plat.)
- Seuil cosinus de reconnaissance : 0.45 (configurable). Index sauvé dans `faces.index`,
  reconstructible depuis la base si absent ou incohérent.

### 6.4 Comportements (`core/behavior`)
Chaque piste garde un historique `(x, y, t)` (2 s) et ses derniers keypoints. Vitesses normalisées
par la hauteur de la personne (pas de calibration caméra) : unité = « hauteurs de corps / seconde ».
- `zone_monitor.py` (Shapely, point testé = milieu bas de la boîte = les pieds) :
  zone `restricted` → INTRUSION immédiate (CRITICAL) ; zone `loitering` → LOITERING (WARNING) si
  présence continue > `max_loiter_seconds` (tolérance de 1 s de sortie/occultation).
- `motion_kinematics.py` :
  RUNNING (WARNING) si vitesse lissée > 1.5 h/s pendant ≥ 0.5 s ;
  CROUCHING (INFO) si ratio hauteur/largeur du squelette < 1.2 et angle hanche-genou-cheville < 110° pendant ≥ 1 s ;
  THREATENING_GESTURE (WARNING) si poignet au-dessus de la tête, ou bras tendu (angle coude > 150°)
  orienté vers une autre piste à moins de 1.5 h. **Type ajouté** à l'énumération du cahier des charges.
- `altercation.py` : VIOLENCE (CRITICAL) si deux pistes à moins de 0.6 h l'une de l'autre ET
  vitesse moyenne des poignets > 3 h/s ET oscillation des centres (inversions de direction) sur une
  fenêtre de 1 s, maintenu sur ≥ 60 % de la fenêtre.
- `event_detector.py` : crée les événements typés et applique un délai anti-répétition par
  (piste, type) (défaut 10 s). UNKNOWN_PERSON (INFO) une fois par piste dont le visage reste non
  reconnu sur 5 tentatives.
- Tous les seuils sont dans `config/settings.py` (Pydantic BaseSettings, surchargeables par `.env`).

### 6.5 Pipeline (`core/pipeline.py`)
`frame → tracking+pose → visages (stride) → règles → événements → annotation`.
**Saut de trames adaptatif** : en direct, le pipeline traite toujours la dernière image dispo ;
l'affichage montre chaque image avec les dernières annotations connues. En fichier, aucune image sautée.
Retourne un `FrameResult` (image annotée, pistes, événements, FPS).

### 6.6 Persistance (`database/`)
Modèles SQLAlchemy 2.0 exactement selon la section 4 (Person, FaceEmbedding, SecurityZone,
SecurityEvent) + `event_type` THREATENING_GESTURE. `zones_config.json` sert d'import/export ;
la base est la source de vérité.

### 6.7 Alertes & services (`services/`)
Ordre garanti : snapshot JPEG écrit → événement enregistré en base → alertes locales → envoi réseau.
- `notifier.py` : pool de threads ; Email via `smtplib` (SSL/STARTTLS, pièce jointe snapshot) ;
  Telegram via `requests` `sendPhoto`. Activés seulement si configurés ; échec journalisé, jamais bloquant.
  Notifications externes seulement pour WARNING et CRITICAL (configurable).
- `sound_alert.py` : `QSoundEffect` sur `assets/alarm.wav` (bip généré par le projet), repli `winsound`.
- Toast : `QSystemTrayIcon.showMessage`.
- `video_exporter.py` : `cv2.VideoWriter` annoté, puis si `ffmpeg` est trouvé, remux de l'audio
  d'origine. Rapports : CSV (module csv) et PDF (`reportlab`) filtrables par date/type.

### 6.8 Interface (`ui/`, PyQt5, thème sombre QSS)
- `video_worker.py` : `QThread` qui possède le pipeline ; signaux `frame_ready(QImage)`,
  `event_raised(dict)`, `stats(dict)`, `error(str)`. Aucun calcul IA dans le thread GUI.
- `LiveView` : choix de la source (webcam n°, URL RTSP, fichier), lecture/arrêt, overlays (boîte,
  ID, nom + score ou UNKNOWN), cadre rouge clignotant à chaque alerte, panneau d'alertes avec vignettes.
- `ZoneEditorView` : capture d'une image de la source, clic = ajout de sommet, double-clic = fermer,
  type + délai de flânerie, sauvegarde par `camera_id`. Coordonnées stockées normalisées (0-1)
  pour résister à un changement de résolution.
- `EnrollmentView` : nom, notes, capture guidée face / profil gauche / profil droit / libre
  (webcam ou fichier), refus si 0 ou plusieurs visages ; liste des personnes, modification, suppression
  (base + index FAISS).
- `HistoryView` : table filtrable des événements, aperçu du snapshot, acquittement, export CSV/PDF.
- Analyse par lots : sélection de plusieurs vidéos, traitement en arrière-plan, export annoté.

## 7. Vérification
- `pytest` sur : règles de comportement (trajectoires et squelettes synthétiques), base de données
  (SQLite en mémoire), vector store (vecteurs aléatoires), ordre snapshot→base→notification (notifier simulé).
- Vérification de l'import de tous les modules et compilation sans erreur.
- Démo réelle (webcam, modèles) : lancée par Ahmed ; instructions pas à pas dans le README.

## 8. Laissé au développeur
Noms internes, structure exacte des signaux, style QSS, mise en page précise des vues.
