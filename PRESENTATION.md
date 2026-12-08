# SIVAC — Système Intelligent de Vidéosurveillance et d'Analyse Comportementale

> **Document de présentation, architecture système et référence complète des fichiers**  
> *Prêt pour l'intégration des captures d'écran réelles du tableau de bord.*

---

## 1. Vue d'ensemble du projet

**SIVAC** (*Smart Home Vision / Système Intelligent de Vidéosurveillance et d'Analyse Comportementale*) est une application de bureau **PyQt5** dédiée à l'analyse vidéo intelligente en temps réel et en différé (forensique).

Elle combine :
- **Détection et suivi multi-personnes** avec estimation de squelette 17 points (*YOLOv8-Pose* + *ByteTrack*),
- **Reconnaissance faciale** par vecteurs d'embeddings (*InsightFace `buffalo_l`* : SCRFD + ArcFace) et indexation vectorielle rapide (*FAISS*),
- **Analyse comportementale géométrique et cinématique** (intrusion, flânerie, course, accroupissement, geste menaçant, altercation/violence),
- **Système d'alertes résilient** (capture instantanée sur disque, journalisation SQLite, alarme sonore, notification bureau, e-mail SMTP, Telegram) et **export de preuves** (vidéo annotée avec audio via FFmpeg, rapports CSV & PDF).

### Objectifs clés
1. **Temps réel fluide** : découplage total de l'acquisition vidéo, de l'inférence IA et de l'interface graphique avec saut de trames adaptatif sur flux en direct.
2. **Indépendance et résilience** : fonctionnement local (*offline-first*), persistance disque/base de données avant tout envoi réseau.
3. **Architecture modulaire (Clean Architecture)** : séparation stricte entre le cœur métier (`core/`), la persistance (`database/`), les services externes (`services/`) et l'interface utilisateur (`ui/`).

---

## 2. Pile technologique (Tech Stack)

| Domaine | Technologies utilisées |
| :--- | :--- |
| **Langage & Runtime** | Python 3.11 (64 bits) |
| **Interface graphique** | PyQt5 (`>= 5.15`), feuille de style QSS (`assets/style.qss`) |
| **Vision & Vidéo** | OpenCV (`opencv-python >= 4.8`), NumPy (`>= 1.24`), FFmpeg (optionnel, muxing audio) |
| **Détection & Suivi (Pose)** | Ultralytics `YOLOv8n-Pose` (`ultralytics >= 8.1`) + `ByteTrack` |
| **Reconnaissance faciale** | InsightFace (`>= 0.7.3`, pack `buffalo_l` : SCRFD + ArcFace), ONNX Runtime (`onnxruntime` / `onnxruntime-gpu`) |
| **Recherche vectorielle** | FAISS (`faiss-cpu >= 1.7.4`) — `IndexIDMap(IndexFlatIP)` sur vecteurs normalisés L2 (similarité cosinus) |
| **Géométrie & Zones** | Shapely (`>= 2.0`) — polygones normalisés `(0.0 - 1.0)` |
| **Persistance & Config** | SQLAlchemy (`>= 2.0`) + SQLite, Pydantic Settings (`pydantic-settings >= 2.0`, préfixe `SIVAC_`) |
| **Notifications & Rapports** | `smtplib` (SMTP/SSL), `requests` (API Telegram Bot), `reportlab >= 4.0` (export PDF), CSV |
| **Tests** | `pytest >= 7.4` (trajectoires et squelettes synthétiques sans dépendance caméra/GPU) |

---

## 3. Architecture du système

### 3.1 Clean Architecture et règle de dépendance

Le projet suit une séparation stricte en couches :
- **`config/`** : Configuration centralisée (`Settings` Pydantic chargée depuis `.env`).
- **`core/`** : Logique métier pure (capture, détection, identité, règles comportementales, pipeline, annotation). **N'importe jamais PyQt5, `ui/` ni `services/`.**
- **`database/`** : Modèles ORM SQLAlchemy (`database/models.py`), CRUD (`DatabaseManager`) et index FAISS (`VectorStore`).
- **`services/`** : Effets de bord et intégrations externes (alertes, SMTP/Telegram, alarme WAV, export vidéo et rapports PDF/CSV).
- **`ui/`** : Interface PyQt5, racine de composition (`AppContext`) et threads Qt (`VideoWorker`, `TaskWorker`).

```mermaid
flowchart TD
    UI["ui/ (PyQt5 : Vues, Widgets, VideoWorker, AppContext)"]
    SRV["services/ (AlertManager, Notifier, SoundAlert, VideoExporter, ReportExporter)"]
    DB["database/ (DatabaseManager SQLAlchemy, VectorStore FAISS)"]
    CORE["core/ (Pipeline, Capture, Detection, Identity, Behavior, Annotator)"]
    CFG["config/ (Settings Pydantic .env)"]

    UI --> SRV
    UI --> DB
    UI --> CORE
    SRV --> CORE
    DB --> CORE
    CORE --> CFG
    SRV --> CFG
    DB --> CFG
    UI --> CFG
```

---

### 3.2 Architecture temps réel et pipeline de traitement

Pour garantir la fluidité de l'interface même lorsque l'inférence IA est coûteuse sur CPU :
1. **`StreamReader`** lit le flux (webcam ou RTSP/HTTP) dans un thread dédié et maintient une **file de taille 1** (`_fresh` + dernière trame). Si l'IA est plus lente que la caméra, les images intermédiaires sont automatiquement ignorées (**saut de trames adaptatif**), éliminant toute latence accumulée. En cas de coupure RTSP, une reconnexion automatique avec *backoff* exponentiel (`1s` à `30s`) est appliquée.
2. **`VideoFileReader`** lit les fichiers vidéo image par image sans en sauter aucune (mode analyse/forensique).
3. **`VideoWorker` (`QThread`)** exécute la boucle `Pipeline.process()` hors du thread principal Qt et émet des signaux (`frame_ready`, `alert_triggered`, `finished`, `error`).

```mermaid
flowchart LR
    SRC["Source Vidéo<br/>(Webcam / RTSP / Fichier)"] --> READER["StreamReader / VideoFileReader"]
    READER -->|"Dernière trame"| TRACK["PersonTracker<br/>(YOLOv8n-Pose + ByteTrack)"]
    TRACK -->|"Tracks + 17 Keypoints"| FACE["FaceEngine<br/>(InsightFace buffalo_l)<br/>1 trame / face_stride (5)"]
    FACE -->|"Embeddings 512D"| ID["IdentityResolver<br/>(FAISS + Vote sur 7 trames)"]
    TRACK --> BEH["BehaviorAnalyzer<br/>(Zones + Cinématique + Altercation)"]
    ID -->|"Identités + Inconnus"| BEH
    BEH -->|"Événements filtrés (cooldown 10s)"| ANN["Annotator<br/>(Boîtes, Squelette, Zones)"]
    ANN -->|"FrameResult (image + FPS)"| UI["LiveView / BatchView"]
    BEH -->|"Alertes"| ALERT["AlertManager"]
    ALERT -->|"1. JPEG"| DISK["Disque (snapshots/)"]
    ALERT -->|"2. Insert"| SQL["SQLite (security_events)"]
    ALERT -->|"3. Async (si >= sévérité)"| NOTIF["Notifier (SMTP / Telegram)<br/>+ SoundAlert + Tray"]
```

---

### 3.3 Résolution d'identité et analyse comportementale

#### Résolution d'identité (`core/identity.py`)
- La détection faciale s'exécute toutes les `face_stride` images (par défaut `5`) uniquement si des personnes sont suivies.
- Chaque visage détecté est associé à la piste (`Track`) englobant son centre dans le **tiers supérieur** du corps (en privilégiant la plus petite boîte englobante en cas de chevauchement).
- L'embedding normalisé (512 dimensions) est comparé via **FAISS (`IndexFlatIP`)** avec un seuil de similarité cosinus (`face_threshold = 0.45`).
- Un **vote majoritaire glissant** sur `identity_window = 7` détections stabilise le nom affiché. Après `unknown_after = 5` détections non reconnues consécutives sur une piste, un événement `UNKNOWN_PERSON` est émis.

#### Règles comportementales (`core/behavior/`)
Toutes les distances et vitesses sont normalisées par la **hauteur du corps `h`** (hauteur de la boîte englobante), rendant le système fonctionnel sans calibration métrique de la caméra. Les points clés du squelette avec une confiance `< 0.5` (`kp_conf`) sont ignorés.

| Événement | Sévérité | Règle & Seuils par défaut (`.env`) |
| :--- | :--- | :--- |
| **`INTRUSION`** | `CRITICAL` | Pieds (milieu du bas de la boîte) à l'intérieur d'un polygone `restricted` (déclenché une fois par séjour dans la zone). |
| **`LOITERING`** | `WARNING` | Présence dans une zone `loitering` dépassant `max_loiter_seconds` (tolérance de sortie brève `loiter_grace_s = 1.0 s`). |
| **`RUNNING`** | `WARNING` | Vitesse horizontale/globale `> 1.5 h/s` (`running_speed`) maintenue pendant `≥ 0.5 s` (`running_min_s`). |
| **`CROUCHING`** | `INFO` | Ratio hauteur/largeur du squelette `< 1.2` (`crouch_ratio`) et angle du genou `< 110°` (`crouch_knee_angle`) pendant `≥ 1.0 s`. |
| **`THREATENING_GESTURE`** | `WARNING` | Poignet au-dessus de la tête ou bras tendu (`> 150°`) pointant vers une autre personne à `< 1.5 h` (`threat_distance`), maintenu `≥ 0.3 s`. |
| **`VIOLENCE`** | `CRITICAL` | Deux personnes à `< 0.6 h` (`violence_distance`), vitesse des poignets `> 3.0 h/s` (`violence_wrist_speed`) ou va-et-vient rapide sur `≥ 60 %` d'une fenêtre de `1.0 s`. |
| **`UNKNOWN_PERSON`** | `INFO` | Visage non reconnu dans l'index FAISS après `5` tentatives consécutives sur la même piste. |

> **Anti-bruit** : `EventDetector` applique un délai de récupération (`event_cooldown_s = 10.0 s`) par couple `(event_type, track_id)` afin d'éviter la saturation d'alertes.

---

### 3.4 Architecture des données et persistance

Par défaut, les données sont stockées dans `SIVAC_DATA_DIR` (`~/SIVAC_data`, hors OneDrive pour éviter les verrous SQLite/FAISS) :

```text
SIVAC_data/
├── database.sqlite      # Base SQLite (SQLAlchemy)
├── faces.index          # Index FAISS (reconstruit automatiquement depuis SQLite si absent/désynchronisé)
├── faces/               # Photos d'enrôlement classées par person_id
├── snapshots/           # Captures JPEG des événements (qualité 92)
├── exports/             # Vidéos annotées (.mp4) et rapports (CSV / PDF)
├── models/              # Poids InsightFace (buffalo_l) et YOLO
└── logs/sivac.log       # Journaux rotatifs (2 Mo x 3 backups)
```

#### Schéma relationnel (`database/models.py`)

```mermaid
erDiagram
    PERSONS ||--o{ FACE_EMBEDDINGS : "possède"
    PERSONS ||--o{ SECURITY_EVENTS : "identifié dans"

    PERSONS {
        int id PK
        string name UK
        datetime created_at
        text notes
    }
    FACE_EMBEDDINGS {
        int id PK
        int person_id FK
        string photo_path
        int embedding_index
        string angle_type
        blob vector
    }
    SECURITY_ZONES {
        int id PK
        string name
        string camera_id
        json polygon_points
        string zone_type
        float max_loiter_seconds
    }
    SECURITY_EVENTS {
        int id PK
        datetime timestamp
        string camera_source
        string event_type
        string severity
        int person_id FK
        int track_id
        string snapshot_path
        text description
        bool acknowledged
    }
```

---

## 4. Référence complète des fichiers du projet

### 4.1 Racine, configuration et ressources
| Fichier | Rôle |
| :--- | :--- |
| `main.py` | Point d'entrée : précharge `onnxruntime` et `torch` (évite les conflits DLL Windows avant PyQt5/FAISS), configure les logs, charge `assets/style.qss`, instancie `AppContext` et `MainWindow`. |
| `requirements.txt` | Dépendances Python du projet. |
| `.env.example` | Modèle de variables d'environnement (`SIVAC_*`). |
| `pytest.ini` | Configuration de la suite de tests `pytest`. |
| `README.md` | Documentation d'installation, d'architecture et d'utilisation. |
| `config/settings.py` | Classe `Settings(BaseSettings)` Pydantic : chemins, seuils faciaux, seuils comportementaux, paramètres SMTP et Telegram. |
| `assets/style.qss` | Thème visuel sombre/moderne de l'application PyQt5. |
| `assets/alarm.wav` | Fichier audio joué lors des alertes `WARNING` / `CRITICAL`. |
| `yolov8n-pose.pt` | Modèle Ultralytics YOLOv8n-Pose (détection personnes + 17 keypoints). |

### 4.2 Cœur métier (`core/`)
| Fichier | Rôle |
| :--- | :--- |
| `core/types.py` | Modèles de domaine purs (`Track`, `FaceDetection`, `Identity`, `Zone`, `Event`, `EventType`, `Severity`, `FrameResult`). |
| `core/pipeline.py` | Orchestrateur `Pipeline.process()` : tracking → détection faciale périodique → identité → analyse comportementale → surbrillance d'alerte (3 s) → annotation + calcul FPS. |
| `core/identity.py` | `Recognizer` (requête FAISS + seuil) et `IdentityResolver` (association visage/tiers supérieur de piste, vote glissant, détection `UNKNOWN_PERSON`). |
| `core/annotator.py` | Dessin OpenCV sur les trames : polygones de zones, boîtes englobantes (vert = connu, orange = inconnu, rouge clignotant = alerte), squelette 17 points. |
| `core/capture/__init__.py` | Fabrique `open_source()` sélectionnant `StreamReader` ou `VideoFileReader`. |
| `core/capture/stream_reader.py` | Lecteur multithread de flux live (webcam, RTSP, HTTP) avec file de taille 1 et reconnexion à backoff exponentiel. |
| `core/capture/video_file_reader.py` | Lecteur séquentiel de fichiers vidéo sans saut d'image. |
| `core/detection/face_engine.py` | Wrapper InsightFace (`FaceAnalysis`, `buffalo_l`) : détection + extraction d'embeddings 512D, validation d'enrôlement (`NoFaceError`, `MultipleFacesError`). |
| `core/detection/person_tracker.py` | Wrapper Ultralytics `YOLO` avec suivi `ByteTrack` (`classes=[0]`) et extraction des pistes. |
| `core/detection/pose_estimator.py` | Extraction/normalisation des 17 keypoints COCO depuis les résultats YOLO. |
| `core/behavior/behavior_analyzer.py` | Coordinateur `BehaviorAnalyzer` : mise à jour de l'historique des pistes, purge TTL, exécution des règles et enrichissement par identité. |
| `core/behavior/track_state.py` | `TrackRegistry` et historique temporel des positions/squelettes par `track_id`. |
| `core/behavior/geometry.py` | Utilitaires géométriques (distances normalisées, angles articulaires, test point-dans-polygone Shapely). |
| `core/behavior/event_detector.py` | Déduplication et *cooldown* (`event_cooldown_s`) des événements émis. |
| `core/behavior/rules/zone_monitor.py` | Règles `INTRUSION` (zone interdite) et `LOITERING` (flânerie temporisée avec tolérance de sortie). |
| `core/behavior/rules/motion_kinematics.py` | Règles `RUNNING` (vitesse en `h/s`) et `CROUCHING` (ratio h/l + angle genou). |
| `core/behavior/rules/altercation.py` | Règles `THREATENING_GESTURE` (poignet haut / bras tendu) et `VIOLENCE` (proximité + agitation rapide des poignets). |

### 4.3 Persistance et Services (`database/` & `services/`)
| Fichier | Rôle |
| :--- | :--- |
| `database/models.py` | Tables SQLAlchemy : `Person`, `FaceEmbedding`, `SecurityZone`, `SecurityEvent`. |
| `database/database_manager.py` | Gestionnaire CRUD SQLite (personnes, embeddings, zones par caméra, filtrage et acquittement d'événements). |
| `database/vector_store.py` | Index FAISS `IndexIDMap(IndexFlatIP)` thread-safe avec sauvegarde/chargement et reconstruction automatique. |
| `services/alert_manager.py` | Pipeline d'alerte : sauvegarde JPEG → insertion SQLite → notification asynchrone. |
| `services/notifier.py` | Envoi asynchrone (thread pool) d'alertes par e-mail SMTP (avec snapshot en pièce jointe) et Telegram Bot API. |
| `services/sound_alert.py` | Lecture audio de `assets/alarm.wav` lors d'alertes critiques/avertissements. |
| `services/video_exporter.py` | Export de vidéos annotées (`AnnotatedVideoWriter`) et fusion de la piste audio d'origine via FFmpeg si disponible. |
| `services/report_exporter.py` | Export de l'historique des événements au format **CSV** et **PDF** (`reportlab`). |

### 4.4 Interface graphique (`ui/`) et Tests (`tests/`)
| Fichier | Rôle |
| :--- | :--- |
| `ui/app_context.py` | Racine de composition : initialise `DatabaseManager`, `VectorStore`, `Notifier`, `AlertManager`, chargement paresseux de `FaceEngine` et fabrique `make_pipeline()`. |
| `ui/main_window.py` | Fenêtre principale avec barre latérale de navigation (`QStackedWidget`), barre d'état, icône `QSystemTrayIcon` et gestion du son. |
| `ui/views/live_view.py` | Vue **Surveillance** : sélection source (webcam/RTSP/fichier), flux annoté temps réel, enregistrement vidéo, fil des alertes en direct. |
| `ui/views/zone_editor_view.py` | Vue **Éditeur de zones** : capture d'image de référence, dessin interactif de polygones (clic gauche / double-clic / clic droit), configuration type & délai. |
| `ui/views/enrollment_view.py` | Vue **Enrôlement** : capture multi-angles (*Face, Profil gauche, Profil droit, Angle libre*) via webcam ou fichier, gestion des personnes enregistrées. |
| `ui/views/history_view.py` | Vue **Historique** : filtres (type, gravité, période), aperçu des instantanés, acquittement, export CSV / PDF. |
| `ui/views/batch_view.py` | Vue **Analyse par lots** : file d'attente de vidéos préenregistrées, barre de progression, aperçu live et export annoté avec audio. |
| `ui/widgets/video_widget.py` | Widget d'affichage vidéo performant (`QImage` / `QPixmap` redimensionné proprement). |
| `ui/widgets/alert_card.py` | Carte visuelle d'alerte dans le panneau latéral avec code couleur par gravité et accès au snapshot. |
| `ui/workers/video_worker.py` | `QThread` exécutant le `Pipeline` sur une source vidéo et gérant `AlertManager` et `AnnotatedVideoWriter`. |
| `ui/workers/task_worker.py` | `QThread` générique pour les tâches longues sans bloquer l'UI (ex. extraction d'embeddings à l'enrôlement). |
| `tests/` | Suite `pytest` couvrant chaque module : `test_capture.py`, `test_tracker_parsing.py`, `test_identity.py`, `test_kinematics.py`, `test_altercation.py`, `test_zone_monitor.py`, `test_behavior_analyzer.py`, `test_pipeline.py`, `test_database.py`, `test_vector_store.py`, `test_services.py`, `test_settings.py`, `test_ui_smoke.py`, `fixtures_pose.py`. |

---

## 5. Démonstration du tableau de bord (Captures réelles à intégrer)

> **Instructions pour l'intégration** : Placez vos captures d'écran dans le dossier `docs/captures/` avec les noms ci-dessous (ou mettez à jour les chemins).

### 5.1 Surveillance en direct (`LiveView`)
- **Points clés à présenter** : Sélection de source (`0`, RTSP ou fichier), bounding boxes colorées selon le statut (vert = identifié, orange = inconnu, rouge clignotant = alerte active), squelette 17 points, affichage FPS temps réel et cartes d'alerte latérales.

![Surveillance en direct](docs/captures/01_live_surveillance.png)

---

### 5.2 Éditeur interactif de zones (`ZoneEditorView`)
- **Points clés à présenter** : Dessin de polygones directement sur une image capturée de la caméra, coordonnées normalisées `(0-1)` indépendantes de la résolution, choix entre *Zone interdite* (`restricted`) et *Zone de flânerie* (`loitering` avec délai configurable).

![Éditeur de zones](docs/captures/02_zone_editor.png)

---

### 5.3 Enrôlement multi-angles (`EnrollmentView`)
- **Points clés à présenter** : Capture de 4 angles (*Face, Profil gauche, Profil droit, Angle libre*), validation automatique qu'un seul visage est présent (`NoFaceError` / `MultipleFacesError`), ajout immédiat dans SQLite et l'index FAISS sans redémarrage.

![Enrôlement facial](docs/captures/03_enrollment.png)

---

### 5.4 Historique des alertes et exports (`HistoryView`)
- **Points clés à présenter** : Filtrage multi-critères (type d'événement, gravité, plage de dates), prévisualisation haute résolution du snapshot JPEG, acquittement des alertes et génération de rapports **CSV / PDF**.

![Historique des alertes](docs/captures/04_history.png)

---

### 5.5 Analyse forensique par lots (`BatchView`)
- **Points clés à présenter** : Traitement séquentiel automatique de plusieurs vidéos enregistrées sans perte d'image, journalisation en direct, barre de progression et génération de vidéos annotées avec conservation de l'audio d'origine (FFmpeg).

![Analyse par lots](docs/captures/05_batch_analysis.png)

---

### 5.6 Exemple d'alerte déclenchée & Notification
- **Points clés à présenter** : Capture annotée générée par `AlertManager` (et/ou notification bureau / Telegram / e-mail reçue).

![Capture d'alerte réelle](docs/captures/06_alert_snapshot.png)

---

## 6. Limites connues et perspectives d'évolution

### Limites actuelles
- **Source unique en direct** : l'interface surveille un seul flux en direct à la fois (le multi-caméras simultané est hors périmètre actuel).
- **Sensibilité à l'angle de vue** : sans calibration 3D de la caméra, les vitesses apparentes (ex. vue plongeante) influencent les seuils cinématiques exprimés en hauteurs de corps `h`.
- **Heuristiques d'altercation** : les règles cinématiques peuvent confondre une accolade rapide avec une bagarre, ou manquer une altercation vue de dos.
- **Rendu texte OpenCV** : `cv2.putText` ne gère pas les caractères accentués sur l'overlay vidéo.

### Pistes d'amélioration (Roadmap)
- Support multi-flux parallèles avec grille de caméras dans `LiveView`.
- Modèle de classification d'actions spatio-temporel (ex. graphe squelettique / vidéo) en complément des règles géométriques.
- Calibration homographique par caméra pour des seuils métriques réels.
- Rendu texte Unicode via Pillow pour les overlays vidéo.
