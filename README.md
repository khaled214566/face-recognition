# SIVAC — Système Intelligent de Vidéosurveillance et d'Analyse Comportementale

Application de bureau (PyQt5) qui analyse des flux vidéo en direct (webcam, caméra IP RTSP) ou des
vidéos enregistrées : reconnaissance faciale, suivi des personnes, détection de comportements
anormaux et alertes (écran, son, notification bureau, email, Telegram).

## 1. Installation (Windows)

Prérequis : **Python 3.11 (64 bits)**, et de préférence un GPU NVIDIA (facultatif).

```powershell
cd smart_home_vision
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Si `insightface` échoue à l'installation** (« Microsoft Visual C++ 14.0 is required ») :
installez *Build Tools for Visual Studio* (charge de travail « Développement Desktop en C++ »), puis relancez
`pip install insightface`.

**GPU NVIDIA (facultatif)** : `pip uninstall onnxruntime` puis `pip install onnxruntime-gpu`, et installez
PyTorch CUDA depuis pytorch.org. `SIVAC_DEVICE=auto` utilise le GPU s'il est détecté.

**FFmpeg (facultatif)** : nécessaire pour garder le son dans les vidéos annotées exportées.
`winget install ffmpeg` puis redémarrez le terminal.

Les modèles se téléchargent automatiquement au premier lancement (connexion Internet requise une fois) :
`buffalo_l` (InsightFace, ~300 Mo) et `yolov8n-pose.pt` (Ultralytics, ~7 Mo).

## 2. Configuration

Copiez `.env.example` en `.env` et adaptez. Les données sont stockées dans `SIVAC_DATA_DIR`
(par défaut `C:\Users\<vous>\SIVAC_data`, **hors OneDrive** pour éviter les conflits de synchronisation
de la base SQLite et de l'index FAISS) :

```
SIVAC_data/
├── database.sqlite      personnes, visages, zones, événements
├── faces.index          index FAISS (reconstruit automatiquement s'il manque)
├── faces/               photos d'enrôlement
├── snapshots/           captures des alertes
├── exports/             vidéos annotées et rapports
├── models/              poids InsightFace
└── logs/sivac.log
```

## 3. Lancement et premier usage

```powershell
python main.py
```

1. **Enrôlement** : allumez la webcam, saisissez le nom, capturez *Face / Profil gauche / Profil droit / Angle libre*,
   puis « Enregistrer la personne ». Une photo avec 0 ou plusieurs visages est refusée.
2. **Éditeur de zones** : la *caméra* est l'identifiant de la source (`0`, URL RTSP ou chemin du fichier).
   « Capturer une image », puis clic gauche pour chaque sommet, double-clic pour fermer. Type :
   *zone interdite* (alerte immédiate) ou *zone de flânerie* (alerte après le délai choisi).
   > Arrêtez la surveillance de la même webcam avant de capturer : une webcam ne s'ouvre qu'une fois.
3. **Surveillance** : choisissez la source (`0` = webcam, `rtsp://…`, ou « Fichier… ») puis « Démarrer ».
   Vert = personne connue (nom + score), orange = inconnue, rouge clignotant = en alerte.
4. **Historique** : filtres, aperçu des instantanés, acquittement, export CSV / PDF.
5. **Analyse par lots** : plusieurs vidéos traitées à la suite, export annoté (avec le son si FFmpeg est installé).

## 4. Architecture (Clean Architecture)

```
config/      Settings Pydantic (.env, préfixe SIVAC_)
core/        logique métier pure — n'importe jamais PyQt, ui/ ni services/
  capture/       StreamReader (thread, file de taille 1, reconnexion RTSP), VideoFileReader
  detection/     FaceEngine (InsightFace), PersonTracker (YOLOv8-Pose + ByteTrack), pose_estimator
  behavior/      TrackRegistry, ZoneMonitor, MotionKinematics, AltercationDetector, EventDetector, BehaviorAnalyzer
  identity.py    association visage ↔ piste, vote sur 7 reconnaissances
  pipeline.py    tracking+pose → visages (1 image sur 5) → règles → événements → annotation
database/    modèles SQLAlchemy, DatabaseManager (CRUD), VectorStore (FAISS IndexIDMap + IndexFlatIP)
services/    AlertManager, Notifier (SMTP, Telegram), SoundAlert, AnnotatedVideoWriter, rapports
ui/          PyQt5 : AppContext (composition), VideoWorker (QThread), vues, widgets
tests/       pytest — règles, base, index, capture, services, interface
```

Règle de dépendance : `ui → services, database, core` ; `core` ne dépend de rien d'autre que `config`.

**Fluidité** : toute l'IA tourne dans un `QThread` (`VideoWorker`) qui communique par signaux. En direct, le
lecteur ne garde que la dernière image : si l'inférence est lente, les images intermédiaires sont sautées
(saut adaptatif) sans jamais accumuler de retard. En fichier, aucune image n'est sautée.

**Résilience** : chaque alerte est écrite sur disque (snapshot) puis en base **avant** tout envoi réseau ;
un échec SMTP/Telegram est journalisé sans interrompre l'analyse.

## 5. Règles comportementales

Les distances et vitesses sont exprimées en **hauteurs de corps** (h = hauteur de la boîte de la personne),
car la caméra n'est pas calibrée en mètres. Seuils modifiables dans `.env`.

| Événement | Gravité | Condition |
|---|---|---|
| INTRUSION | CRITICAL | pieds dans une zone interdite (une fois par séjour) |
| LOITERING | WARNING | présence > délai de la zone (sorties < 1 s tolérées) |
| RUNNING | WARNING | vitesse > 1,5 h/s pendant ≥ 0,5 s |
| CROUCHING | INFO | squelette h/l < 1,2 et angle du genou < 110° pendant ≥ 1 s |
| THREATENING_GESTURE | WARNING | poignet au-dessus de la tête, ou bras tendu (> 150°) vers une personne à < 1,5 h, pendant ≥ 0,3 s |
| VIOLENCE | CRITICAL | deux personnes à < 0,6 h, poignets > 3 h/s ou va-et-vient rapide, sur ≥ 60 % d'une fenêtre d'1 s |
| UNKNOWN_PERSON | INFO | visage non reconnu sur 5 tentatives |

Un même événement n'est pas répété pour la même personne pendant 10 s. Les points du squelette de confiance
< 0,5 sont ignorés (une personne à moitié visible ne déclenche pas de règle posturale).

## 6. Tests

```powershell
python -m pytest
```

Les tests n'ont besoin d'aucun modèle ni caméra : les règles sont testées sur des trajectoires et squelettes
synthétiques (`tests/fixtures_pose.py`).

## 7. Limites connues

- La détection de violence repose sur des règles cinématiques : elle peut confondre une accolade animée
  avec une bagarre, et rater une altercation vue de dos. Les seuils sont à ajuster sur vos vidéos.
- Sans calibration, les seuils de vitesse dépendent de l'angle de la caméra (vue plongeante = vitesses apparentes plus faibles).
- Une seule source en direct à la fois (plusieurs caméras simultanées : hors périmètre).
- Les noms affichés sur la vidéo perdent leurs accents (limite d'OpenCV `putText`).
