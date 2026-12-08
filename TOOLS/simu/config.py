"""NB convention des tuples : (X avant, Y droite, Z haut)"""

# Parametres physiques et geometrie du robot
MASSE_KG = 4.0
MASSE_AJOUTEE_KG = (0.8, 1.5, 6.0)  # X avant, Y droite, Z haut, TODO à confirmer par Guillaume (Fusion)
INERTIE_KG_M2 = (0.12, 0.18, 0.28)  # Ix, Iy, Iz, approximation TODO les simuler sous Fusion
BRAS_LEVIER_MOTEUR_M = 0.2         # Demi écartement entre propulseurs, TODO à confirmer par Guillaume (Fusion)

# Actionneurs (propulseurs, elevons, ballast)
POUSSEE_MAX_AVANT_N = 27.5          # CF datasheet moteur entre 18-20 V, TODO mesurer en bassin 
POUSSEE_MAX_ARRIERE_N = 19.0        # Asymetrie helice marche arriere (70% de la poussée max avant), TODO mesurer en bassin
TAU_MOTEUR_S = 0.15                 # Constante de temps moteur + helice, TODO mesurer en bassin

BALLAST_CAPACITE_ML = 100.0
BALLAST_NEUTRE_ML = 50.0            # Equilibre hydrostatique, TODO a vérifier en bassin 
BALLAST_DEBIT_MAX_MLS = 12.0        # TODO a vérifier 

ELEVON_DEBATTEMENT_MAX_RAD = 0.45   # 26 deg avant decrochage, cf literature

# Hydrodynamique
TRAINEE_LINEAIRE = (4.2, 14.0, 22.0)    #approximation, TODO a sim sous OPENFOAM
TRAINEE_ROTATION = (0.6, 0.7, 0.8)      #approximation, TODO a sim sous OPENFOAM
COEF_PORTANCE_AILES = 8.5               #approximation, TODO a récup sur Fusion
EFFICACITE_ELEVON = 2.4             # Couple proportionnel a v^2
COUPLE_RAPPEL_PASSIF = 1.6          # (N.m/rad), TODO a mesurer sur Fusion

# Bruits des capteurs simules (ecarts-types)
BRUIT_ROLL_PITCH_RAD = 0.008        # ICM-45686 + Kalman
BRUIT_YAW_RAD = 0.015               # QMC6309
BRUIT_PROFONDEUR_M = 0.01           # MS5837
BRUIT_VITESSE_MS = 0.05             # vitesse avant estimee (SLAM + IMU, pas de capteur dedie) : plus bruitee qu'une IMU seule
BIAIS_VITESSE_MAX_MS = 0.10         # derive lente maximale de cette estimation
BRUIT_GYRO_RADS = 0.01              # ICM-45686
CAPTEURS_BRUITES = True             # bruit actif au demarrage (touche [B] pour basculer)

# Regulateurs PID (Kp, Ki, Kd, sortie_min, sortie_max)
PID_FILTRE_D_S = 0.05               # constante de temps du filtre sur le terme D (0 = pas de filtre)
PID_VITESSE = (0.35, 0.08, 0.01, -0.80, 0.80)
PID_CAP     = (0.45, 0.02, 0.18, -0.35, 0.35)
PID_PROF    = (0.80, 0.10, 0.45, -1.00, 1.00)
PID_ROLL    = (1.20, 0.02, 0.25, -0.35, 0.35)

# Regulation : mixage et securite
SEUIL_FUITE_HR = 70.0               # au-dessus : propulseurs coupes, elevons cabres, ballast vide
ELEVONS_FUITE_CMD = 0.35
BALLAST_GAIN_ML = 50.0              # ballast = neutre + u_profondeur * gain
GAIN_TANGAGE_ELEVON = 0.35          # u_profondeur -> elevons (tangage)
GAIN_ROLL_VIRAGE = 0.75             # u_cap -> consigne de roulis (virage incline)
VITESSE_REF_ROULIS_MS = 0.4         # roulis de virage pleinement actif a cette vitesse
ROLL_CIBLE_MAX_RAD = 0.45
ELEVON_CMD_MAX_RAD = 0.45

# Guidage (consignes initiales et poursuite visuelle)
VITESSE_CIBLE_INIT_MS = 0.55
PROFONDEUR_CIBLE_INIT_M = 1.8
VITESSE_POURSUITE_MS = 0.55
VITESSE_PROCHE_MS = 0.20            # cible proche ou qui grossit vite
VITESSE_RAPIDE_MS = 0.75            # cible qui s'eloigne
VITESSE_BALAYAGE_MS = 0.35
VITESSE_ROT_BALAYAGE_RADS = 0.35    # rotation du cap quand la cible est perdue
SEUIL_TAUX_AIRE = 0.35              # variation relative d'aire (1/s) : approche / eloignement
GAIN_CAP_VISION = 0.65              # rad par unite d'erreur normalisee
GAIN_PROF_VISION = 0.8              # m par unite d'erreur normalisee
GAIN_PREDICTION_VISION = 0.20       # anticipation du deplacement de la cible (s)
PROFONDEUR_CIBLE_MIN_M = 0.3
MARGE_FOND_M = 0.4

# Camera et vision
CAM_LARGEUR = 1920
CAM_HAUTEUR = 1080
CAM_FOV_DEG = 102
CAM_INCLINAISON_DEG = 18.0          # camera dans le nez, inclinee vers le fond

# Repli sans YOLO : on cherche la teinte orange
HSV_CIBLE_MIN = (5, 130, 100)
HSV_CIBLE_MAX = (22, 255, 255)

# Parametres guidage visuel (YOLOv8)
VISION_CONF_SEUIL       = 0.25
VISION_TAILLE_ENTREE    = 224
VISION_INTERVALLE_YOLO  = 4          # YOLO une image sur 4, le suivi optique couvre les autres
VISION_RATIO_AIRE_PROCHE = 0.06  # cible plus grosse que 6 % de l'image : trop proche, on ralentit
CHEMIN_POIDS_YOLO = "weights/yolov8x_21sp_5364img.pt"   # relatif a TOOLS/simu

# Vision : tri et suivi des detections (tailles en pixels, ratios relatifs a l'aire de l'image)
VISION_RATIO_AIRE_MIN = 0.001       # detection plus petite : ignoree
VISION_RATIO_AIRE_MIN_ROI = 0.0005  # idem pour la recherche dans les zones mobiles
VISION_RATIO_AIRE_MAX = 0.55        # cible plus grande (a l'acquisition) : ignoree
VISION_COHERENCE_AIRE = (0.3, 2.5)  # aire acceptee / aire de la cible suivie (min, max)
VISION_ELARGISSEMENT_BOITE = 1.15   # marge sur les boites exclues du SLAM
VISION_LISSAGE_CINEMATIQUE = 0.4    # poids de la mesure neuve dans vx_norm, vy_norm, taux_aire
VISION_BONUS_CONTINUITE = 1.5       # bonus de score pour la boite proche de la cible precedente...
VISION_PORTEE_CONTINUITE_PX = 120   # ...decroissant avec la distance (exponentielle)
VISION_PASSES_GRACE_SUIVI = 8       # passes YOLO sans cible tolerees si le suivi optique tient
VISION_PASSES_GRACE_SANS_SUIVI = 2
VISION_FACTEUR_CONF_RECHERCHE = 0.65  # seuil de confiance abaisse pour les recherches ciblees
VISION_CONF_MIN_ROI = 0.18
VISION_CONF_MIN_RELANCE = 0.15
VISION_MARGE_RELANCE = 1.5          # zone de relance YOLO : x la plus grande dimension de la boite
VISION_ROI_MAX = 2                  # zones mobiles examinees par image
VISION_ROI_TAILLE_PX = 224
VISION_ROI_RESIDU_PX = 3.5          # residu au mouvement propre de la camera : point mobile
VISION_ROI_RAYON_GROUPE_PX = 75     # rayon de regroupement des points mobiles
VISION_ECHELLE_SUIVI_LIMITES = (0.85, 1.15)  # variation d'echelle de la boite entre deux images
VISION_BOITE_MAX_IMAGE = 0.90       # la boite suivie ne depasse pas cette part de l'image
VISION_AIRE_MIN_HSV_PX = 80.0       # repli HSV : contour plus petit ignore

# SLAM (VIO) : correction visuelle et keyframes
SLAM_PARALLAXE_MIN_PX = 6.0         # sous ce deplacement median des points : pas de correction visuelle
SLAM_PARALLAXE_KEYFRAME_PX = 32.0   # au-dessus : nouvelle keyframe
SLAM_ROTATION_MAX_DEG = 18.0        # rotation depuis la keyframe : plus de correction, nouvelle keyframe
SLAM_DUREE_KEYFRAME_S = 1.2
SLAM_VITESSE_MIN_MS = 0.03          # sous cette vitesse : pas de correction visuelle
SLAM_POIDS_VIO = 0.75              # fusion : part du VIO, le reste vient de l'odometrie
SLAM_MARGE_BOITE_PX = 22            # marge autour des poissons ignores
SLAM_ECHELLE_MAX_FACTEUR = 1.4      # echelle metrique bornee a ce facteur de la distance inertielle

# SLAM et cartes 2D
CARTE_TAILLE_PX = 450
CARTE_EMPRISE_M = 60.0

# Simulation et bassin
DT_PHYSIQUE_S = 0.005               # Pas de calcul (200 Hz)
FREQ_CTRL_HZ = 100                  # PID + mixage
FREQ_VISION_HZ = 25                 # vision + SLAM
HUMIDITE_NORMALE_HR = 45.0
HUMIDITE_FUITE_HR = 85.0            # valeur simulee par la touche [F]
PROFONDEUR_BASSIN_M = 6.0
# Cap (deg) a donner a chaque modele de poisson (nom du .glb sans extension) pour que son nez
# pointe vers +Y, l'axe de nage. Releve visuel, apres conversion Y haut -> Z haut.
# Modele absent de la table : le plus long des axes X/Y est aligne sur Y (nez non garanti).
CAP_MODELES_POISSONS_DEG = {
    "cc0___painted_sweetlips_d._pictum_pictum": -90.0,
    "cc0___rosy_dwarf_monocle_bream": -90.0,
    "cc0___skipjack_tuna_katsuwonus_pelamis": -90.0,
    "white_seabreamsargo_fish_diplodus_sargus": 90.0,
}
# Point de depart (X, Y, Z monde ; Z < 0 sous l'eau). Le relief monte au plus a -3.3 m.
POSITION_DEPART_M = (0.0, 0.0, -1.5)
TURBIDITE = 0.5                     # densite du brouillard et du voile sur l'image (0 = eau claire)