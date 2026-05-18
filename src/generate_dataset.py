"""
generate_dataset.py
-------------------
Génère un dataset synthétique de cyber-risques enrichi pour l'assurance.

Changements par rapport à la v1 :
  - 10 000 lignes
  - 4 nouvelles dimensions : industry_sector, time_of_year,
    threat_actor_profile, remediation_cost_estimate
  - risk_level assigné via un score pondéré multi-features + bruit gaussien
    (plus de formule déterministe probability x impact)
  - probability et impact supprimés (source de data leakage)
  - Pool de descriptions plus large et varié

Sortie : data/raw/cyber_risk_dataset_v2.csv
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
NUM_ROWS    = 10_000
OUTPUT_PATH = Path("data/raw/cyber_risk_dataset_v2.csv")
RANDOM_SEED = 42

# ── Dimensions métier ──────────────────────────────────────────────────────────
THREAT_TYPES = [
    "Rançongiciel",
    "Hameçonnage",
    "Fuite de données",
    "Compromission de compte",
    "Attaque DDoS",
    "Menace interne",
    "Malware",
    "Compromission cloud",
]

ASSET_TYPES = [
    "Base de données clients",
    "Application de gestion des sinistres",
    "Portail assuré",
    "Infrastructure cloud",
    "Serveur financier",
    "Poste collaborateur",
    "API partenaire",
    "Système de souscription",
]

ASSET_CRITICALITY_LEVELS   = ["Faible", "Moyenne", "Élevée"]
SECURITY_CONTROLS_LEVELS   = ["Faibles", "Partiels", "Renforcés"]

INDUSTRY_SECTORS = ["Finance", "Santé", "Énergie", "Retail", "Télécoms", "Industrie"]

TIME_OF_YEAR = ["Q1", "Q2", "Q3", "Q4"]

THREAT_ACTOR_PROFILES = [
    "Script kiddie",
    "Hacktiviste",
    "Cybercriminel organisé",
    "Insider",
    "État-nation",
]

REMEDIATION_COST_LEVELS = ["Faible", "Modéré", "Élevé", "Critique"]

# ── Poids pour le scoring du risque ───────────────────────────────────────────
# Le score final = somme des contributions + bruit gaussien
# LOW < 5.5  |  5.5 <= MEDIUM < 9.0  |  HIGH >= 9.0

CRITICALITY_WEIGHTS = {"Faible": 0.0, "Moyenne": 1.5, "Élevée": 3.0}

CONTROLS_WEIGHTS = {"Renforcés": -1.0, "Partiels": 0.5, "Faibles": 2.0}

THREAT_TYPE_WEIGHTS = {
    "Rançongiciel":            2.0,
    "Fuite de données":        1.5,
    "Compromission cloud":     1.5,
    "Menace interne":          1.5,
    "Compromission de compte": 1.0,
    "Malware":                 1.0,
    "Hameçonnage":             0.5,
    "Attaque DDoS":            0.5,
}

ACTOR_WEIGHTS = {
    "Script kiddie":          0.0,
    "Hacktiviste":            0.5,
    "Cybercriminel organisé": 1.5,
    "Insider":                1.5,
    "État-nation":            3.0,
}

SECTOR_WEIGHTS = {
    "Finance":   2.0,
    "Santé":     2.0,
    "Énergie":   1.5,
    "Télécoms":  1.0,
    "Industrie": 1.0,
    "Retail":    0.5,
}

TIME_WEIGHTS = {"Q4": 0.5, "Q1": 0.3, "Q2": 0.0, "Q3": 0.0}

COMPLIANCE_SCALE = 0.6   # mappe le gap 1-5 vers 0.0 – 2.4
NOISE_STD        = 1.2

LOW_THRESHOLD  = 5.5
HIGH_THRESHOLD = 9.0

# ── Remédiation ────────────────────────────────────────────────────────────────
# Poids de base par criticité d'actif, ajustés selon le niveau de risque

_BASE_REMEDIATION = {
    "Élevée":  [1, 2, 3, 4],   # Faible → Critique
    "Moyenne": [2, 4, 3, 1],
    "Faible":  [5, 3, 1, 1],
}

# ── Templates de description ───────────────────────────────────────────────────

THREAT_SOURCES = {
    "Rançongiciel": [
        "un groupe cybercriminel spécialisé dans l'extorsion financière par double chiffrement",
        "un attaquant opportuniste exploitant des vulnérabilités non corrigées sur VPN",
        "un groupe organisé ciblant spécifiquement les services financiers européens",
        "un opérateur de RaaS (Ransomware-as-a-Service) actif en Europe occidentale",
        "un groupe affilié pratiquant la double extorsion avec publication de données",
    ],
    "Hameçonnage": [
        "un fraudeur externe usurpant l'identité d'un courtier partenaire reconnu",
        "une campagne de spear-phishing ciblant les équipes finance et direction",
        "un attaquant usurpant la marque de l'organisation auprès de ses assurés",
        "un groupe utilisant des domaines typosquattés pour tromper les collaborateurs",
        "un opérateur de phishing-as-a-service louant des infrastructures spécialisées",
    ],
    "Fuite de données": [
        "un tiers prestataire disposant d'accès excessifs aux systèmes de données",
        "un collaborateur exportant des données sensibles en amont d'un départ",
        "un attaquant exploitant une API publique mal configurée et sans authentification",
        "un groupe ciblant les environnements de test contenant des données de production",
        "un acteur externe ayant compromis un accès VPN légitime via credential stuffing",
    ],
    "Compromission de compte": [
        "un attaquant réutilisant des identifiants issus d'une fuite publique récente",
        "un fraudeur ciblant les comptes administrateurs via du credential stuffing automatisé",
        "un groupe utilisant des kits de phishing avancés pour dérober des sessions actives",
        "un acteur exploitant l'absence de MFA sur des comptes à privilèges critiques",
        "un opérateur malveillant ayant acquis des identifiants sur un forum underground",
    ],
    "Attaque DDoS": [
        "un groupe d'extorsion menaçant d'interrompre les services en ligne contre rançon",
        "un botnet loué via un marché underground ciblant les interfaces web exposées",
        "un concurrent malveillant cherchant à déstabiliser les opérations pendant une période clé",
        "un groupe hacktiviste ciblant le secteur assurantiel pour des motifs idéologiques",
        "un opérateur de stresser visant les APIs partenaires pour perturber les échanges",
    ],
    "Menace interne": [
        "un collaborateur mécontent disposant d'accès légitimes étendus aux systèmes sensibles",
        "un utilisateur interne négligent ayant contourné les politiques de sécurité en place",
        "un prestataire insuffisamment supervisé disposant d'accès directs aux systèmes critiques",
        "un ancien salarié dont les accès n'ont pas été révoqués dans les délais requis",
        "un employé corrompu par un acteur externe cherchant à exfiltrer des données sensibles",
    ],
    "Malware": [
        "un attaquant diffusant un document Office piégé via une campagne de courriel ciblée",
        "un groupe opportuniste exploitant un poste de travail non corrigé depuis plusieurs mois",
        "un acteur externe compromettant un logiciel légitime dans la chaîne d'approvisionnement",
        "un opérateur déployant un cheval de Troie d'accès à distance pour persistance longue durée",
        "un groupe distribuant un infostealer via des publicités malveillantes sur des sites légitimes",
    ],
    "Compromission cloud": [
        "un attaquant exploitant une clé d'accès cloud exposée dans un dépôt de code public",
        "un acteur ciblant une mauvaise configuration de stockage objet sans restriction d'accès",
        "un groupe cybercriminel visant les environnements mutualisés pour accès transverse",
        "un opérateur exploitant des droits IAM excessifs configurés sur un compte de service",
        "un attaquant exfiltrant des secrets applicatifs depuis un pipeline CI/CD compromis",
    ],
}

BUSINESS_IMPACTS = [
    "indisponibilité prolongée des services aux assurés et des portails de déclaration de sinistres",
    "retard significatif dans le traitement, l'évaluation et l'indemnisation des sinistres",
    "exposition de données personnelles, médicales et financières d'assurés à des tiers non autorisés",
    "perte de confiance des assurés, courtiers et partenaires institutionnels sur le marché",
    "interruption des processus critiques de souscription, de tarification et d'émission de contrats",
    "risque de sanction réglementaire ACPR, AMF ou CNIL avec obligation de notification",
    "dégradation sévère de la continuité d'activité et activation du Plan de Continuité (PCA)",
    "fraude financière ou manipulation des flux de paiement des sinistres et des primes",
    "atteinte durable à la réputation de l'organisation sur le marché assurantiel français",
    "obligation de notification aux autorités compétentes et aux personnes concernées",
    "perturbation des échanges EDI avec les réassureurs, courtiers et partenaires techniques",
    "compromission de données actuarielles, tarifaires ou contractuelles à caractère confidentiel",
    "perte d'intégrité des référentiels clients affectant la qualité de service sur plusieurs mois",
    "risque de litiges contractuels avec des partenaires affectés par la perturbation",
]

VULNERABILITIES = [
    "absence de revue périodique des droits d'accès privilégiés sur les systèmes sensibles",
    "écart de conformité avec la politique de gestion des identités et des accès (IAM)",
    "journalisation insuffisante des événements de sécurité sur les systèmes de production",
    "plan de continuité non testé sur ce périmètre depuis plus de douze mois",
    "segmentation réseau insuffisante entre les environnements de production et de recette",
    "contrôles de chiffrement incomplets sur les flux de données sensibles en transit et au repos",
    "processus de gestion des correctifs non respecté sur les composants exposés à internet",
    "surveillance SOC partielle sur les flux d'accès aux bases de données clients",
    "absence de validation formelle des habilitations sur les comptes à privilèges élevés",
    "configuration cloud non alignée avec les référentiels CIS Benchmark ou CSA CCM",
    "absence de MFA sur les accès distants et les interfaces d'administration sensibles",
    "tests d'intrusion non réalisés ou non exploités sur le périmètre ciblé",
    "gestion des tiers insuffisante : absence d'audit de sécurité ou de clause contractuelle",
    "sensibilisation insuffisante des collaborateurs aux risques d'ingénierie sociale",
    "politique de sauvegarde non validée ou procédure de restauration jamais testée en conditions réelles",
    "absence de détection comportementale (UEBA) sur les accès aux données sensibles",
]

CONTROL_CONTEXT = {
    "Faibles": [
        "Les contrôles en place sont insuffisants et présentent des lacunes significatives sur ce périmètre.",
        "L'organisation ne dispose pas de mécanismes de détection adaptés à ce vecteur d'attaque.",
        "Les mesures de protection existantes ne couvrent pas ce scénario de manière adéquate.",
        "L'absence de contrôles compensatoires aggrave l'exposition résiduelle sur cet actif.",
    ],
    "Partiels": [
        "Des contrôles partiels existent mais ne couvrent pas l'ensemble du périmètre concerné.",
        "Certaines mesures de mitigation sont déployées mais laissent subsister des angles morts.",
        "Le dispositif de contrôle est en cours de renforcement mais présente encore des lacunes.",
        "La couverture des contrôles est hétérogène selon les entités et les systèmes concernés.",
    ],
    "Renforcés": [
        "Des contrôles renforcés sont en place mais le risque résiduel demeure non nul.",
        "Malgré un dispositif mature, ce type de menace reste difficile à neutraliser totalement.",
        "Les contrôles avancés réduisent significativement l'exposition mais n'éliminent pas le risque résiduel.",
        "Le niveau de maturité est élevé ; l'enjeu porte sur la détection rapide et la réponse.",
    ],
}


# ── Fonctions de génération ────────────────────────────────────────────────────

def compute_risk_score(
    asset_criticality: str,
    security_controls: str,
    compliance_gap: int,
    threat_type: str,
    threat_actor_profile: str,
    industry_sector: str,
    time_of_year: str,
) -> float:
    """Score de risque pondéré multi-features avec bruit gaussien."""
    return (
        CRITICALITY_WEIGHTS[asset_criticality]
        + CONTROLS_WEIGHTS[security_controls]
        + (compliance_gap - 1) * COMPLIANCE_SCALE
        + THREAT_TYPE_WEIGHTS[threat_type]
        + ACTOR_WEIGHTS[threat_actor_profile]
        + SECTOR_WEIGHTS[industry_sector]
        + TIME_WEIGHTS[time_of_year]
        + random.gauss(0, NOISE_STD)
    )


def assign_risk_level(score: float) -> str:
    if score < LOW_THRESHOLD:
        return "LOW"
    if score < HIGH_THRESHOLD:
        return "MEDIUM"
    return "HIGH"


def assign_remediation_cost(asset_criticality: str, risk_level: str) -> str:
    weights = list(_BASE_REMEDIATION[asset_criticality])
    if risk_level == "HIGH":
        weights = [w * (1.5 if i >= 2 else 0.5) for i, w in enumerate(weights)]
    elif risk_level == "LOW":
        weights = [w * (0.5 if i >= 2 else 1.5) for i, w in enumerate(weights)]
    return random.choices(REMEDIATION_COST_LEVELS, weights=weights, k=1)[0]


def build_description(
    threat_type: str,
    asset_type: str,
    security_controls: str,
) -> str:
    source       = random.choice(THREAT_SOURCES[threat_type])
    impact       = random.choice(BUSINESS_IMPACTS)
    vuln         = random.choice(VULNERABILITIES)
    control_ctx  = random.choice(CONTROL_CONTEXT[security_controls])
    return (
        f"Source de menace : {source}. "
        f"Actif exposé : {asset_type}. "
        f"Impact métier : {impact}. "
        f"Vulnérabilité identifiée : {vuln}. "
        f"{control_ctx}"
    )


def generate_dataset(num_rows: int = NUM_ROWS) -> pd.DataFrame:
    rows = []
    for risk_id in range(1, num_rows + 1):
        threat_type         = random.choice(THREAT_TYPES)
        asset_type          = random.choice(ASSET_TYPES)
        asset_criticality   = random.choices(ASSET_CRITICALITY_LEVELS, weights=[2, 4, 4], k=1)[0]
        security_controls   = random.choices(SECURITY_CONTROLS_LEVELS, weights=[3, 4, 3], k=1)[0]
        industry_sector     = random.choices(INDUSTRY_SECTORS, weights=[3, 2, 2, 2, 1, 2], k=1)[0]
        time_of_year        = random.choices(TIME_OF_YEAR, weights=[2, 2, 2, 3], k=1)[0]
        threat_actor_profile = random.choices(
            THREAT_ACTOR_PROFILES, weights=[2, 2, 4, 2, 1], k=1
        )[0]
        compliance_gap = random.randint(1, 5)

        score      = compute_risk_score(
            asset_criticality, security_controls, compliance_gap,
            threat_type, threat_actor_profile, industry_sector, time_of_year,
        )
        risk_level = assign_risk_level(score)
        remediation_cost = assign_remediation_cost(asset_criticality, risk_level)

        rows.append({
            "risk_id":                  risk_id,
            "threat_type":              threat_type,
            "asset_type":               asset_type,
            "asset_criticality":        asset_criticality,
            "compliance_gap":           compliance_gap,
            "security_controls":        security_controls,
            "industry_sector":          industry_sector,
            "time_of_year":             time_of_year,
            "threat_actor_profile":     threat_actor_profile,
            "remediation_cost_estimate": remediation_cost,
            "description":              build_description(threat_type, asset_type, security_controls),
            "risk_level":               risk_level,
        })

    return pd.DataFrame(rows)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Génération du dataset v2 en cours...")
    df = generate_dataset()
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"\n✅  Dataset sauvegardé : {OUTPUT_PATH}")
    print(f"    Dimensions         : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    print("\nRépartition risk_level :")
    counts = df["risk_level"].value_counts()
    for level in ["LOW", "MEDIUM", "HIGH"]:
        n = counts.get(level, 0)
        print(f"  {level:6s} : {n:5d}  ({n / len(df) * 100:.1f}%)")

    print("\nRépartition industry_sector :")
    print(df["industry_sector"].value_counts().to_string())

    print("\nRépartition threat_actor_profile :")
    print(df["threat_actor_profile"].value_counts().to_string())

    print("\nAperçu des 3 premières lignes :")
    print(df.head(3).to_string())