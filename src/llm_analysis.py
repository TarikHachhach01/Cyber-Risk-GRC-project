"""
llm_analysis.py
---------------
Analyse ISO 27001 des scénarios HIGH-risk les plus exposés via l'API Anthropic.

Cadre méthodologique :
  - Classification ML  : EBIOS RM / ISO 27005 (features, scoring, risk_level)
  - Analyse LLM        : ISO 27001 (contrôles Annexe A, PDCA, SoA, non-conformités)

Prérequis :
  pip install anthropic
  Windows  : $env:ANTHROPIC_API_KEY='sk-ant-...'
  Mac/Linux: export ANTHROPIC_API_KEY='sk-ant-...'

Lancer depuis la racine du projet :
  python src/llm_analysis.py
"""

import os
import sys
from pathlib import Path

import anthropic
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
ENRICHED_PATH = Path("data/raw/cyber_risk_dataset_v2_enriched.csv")
BASE_PATH     = Path("data/raw/cyber_risk_dataset_v2.csv")
MODEL         = "claude-sonnet-4-6"
MAX_TOKENS    = 1_200
N_SCENARIOS   = 3


# ── ISO 27001 Annexe A — mapping des familles de contrôles ────────────────────
# Utilisé pour orienter les recommandations vers les bons domaines ISO 27001

ISO27001_CONTROL_MAPPING = {
    "Rançongiciel":            ["A.8.7 Malware", "A.8.13 Backup", "A.5.24 Incident mgmt"],
    "Hameçonnage":             ["A.6.3 Awareness", "A.8.23 Web filtering", "A.5.14 Info transfer"],
    "Fuite de données":        ["A.8.11 Data masking", "A.8.12 DLP", "A.5.34 Privacy"],
    "Compromission de compte": ["A.8.2 Privileged access", "A.8.5 MFA", "A.5.16 Identity mgmt"],
    "Attaque DDoS":            ["A.8.20 Network security", "A.8.21 Network services", "A.5.30 BCP"],
    "Menace interne":          ["A.6.2 Employment terms", "A.8.2 Privileged access", "A.5.10 Acceptable use"],
    "Malware":                 ["A.8.7 Malware", "A.8.8 Vuln mgmt", "A.8.19 Install software"],
    "Compromission cloud":     ["A.5.23 Cloud security", "A.8.9 Config mgmt", "A.8.6 Capacity mgmt"],
}

# ── Data loading ───────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    path = ENRICHED_PATH if ENRICHED_PATH.exists() else BASE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}\n"
            f"Lance d'abord : python src/generate_dataset.py"
        )
    df = pd.read_csv(path)
    print(f"Dataset chargé : {path}  ({df.shape[0]} lignes)")
    return df


def select_high_risk_scenarios(df: pd.DataFrame, n: int = N_SCENARIOS) -> pd.DataFrame:
    """
    Sélectionne les N scénarios HIGH les plus exposés.
    Score basé sur les dimensions EBIOS RM :
      criticité actif + niveau de contrôle + écart conformité + profil acteur.
    """
    high = df[df["risk_level"] == "HIGH"].copy()
    if high.empty:
        raise ValueError("Aucun scénario HIGH trouvé dans le dataset.")

    criticality_map = {"Faible": 1, "Moyenne": 2, "Élevée": 3}
    controls_map    = {"Renforcés": 1, "Partiels": 2, "Faibles": 3}
    actor_map       = {
        "Script kiddie": 1, "Hacktiviste": 2,
        "Cybercriminel organisé": 3, "Insider": 3, "État-nation": 4,
    }

    high["_score"] = (
        high["compliance_gap"]
        + high["asset_criticality"].map(criticality_map)
        + high["security_controls"].map(controls_map)
        + high["threat_actor_profile"].map(actor_map).fillna(2)
    )

    return (
        high.sort_values("_score", ascending=False)
        .head(n)
        .drop(columns=["_score"])
        .reset_index(drop=True)
    )


# ── ISO 27001 System Prompt ────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Tu es un expert en management de la sécurité de l'information, certifié ISO 27001 Lead Auditor, "
    "spécialisé dans le secteur de l'assurance. "
    "Tu analyses les incidents et scénarios de risque cyber exclusivement dans le cadre normatif "
    "ISO/IEC 27001:2022 et de son Annexe A (93 contrôles organisés en 4 domaines : "
    "organisationnels, ressources humaines, physiques et technologiques). "
    "Tes analyses respectent le cycle PDCA (Plan-Do-Check-Act) et s'appuient sur "
    "la Déclaration d'Applicabilité (SoA). "
    "Tu identifies les non-conformités ISO 27001, les contrôles applicables de l'Annexe A, "
    "et proposes des plans de traitement du risque conformes à la clause 6.1.3. "
    "Tu réponds uniquement en français, style professionnel et normatif."
)


def build_prompt(row: pd.Series) -> str:
    # Get relevant ISO 27001 Annexe A controls for this threat type
    controls_a = ISO27001_CONTROL_MAPPING.get(
        row["threat_type"],
        ["A.8 Technological controls", "A.5 Organizational controls"]
    )
    controls_str = " / ".join(controls_a)

    return f"""
Analyse le scénario de risque cyber suivant dans le cadre normatif ISO/IEC 27001:2022.

═══════════════════════════════════════════════════════════
CONTEXTE DU SCÉNARIO (issu de la classification EBIOS RM)
═══════════════════════════════════════════════════════════
- Identifiant          : {row['risk_id']}
- Type de menace       : {row['threat_type']}
- Actif métier         : {row['asset_type']}
- Criticité de l'actif : {row['asset_criticality']}
- Secteur d'activité   : {row['industry_sector']}
- Profil de l'attaquant: {row['threat_actor_profile']}
- Contrôles sécurité   : {row['security_controls']}
- Écart de conformité  : {row['compliance_gap']}/5
- Niveau de risque     : {row['risk_level']}  (classification EBIOS RM / ISO 27005)
- Période              : {row['time_of_year']}
- Coût de remédiation  : {row['remediation_cost_estimate']}
- Description          : {row['description']}
- Contrôles Annexe A concernés : {controls_str}

═══════════════════════════════════════════════════════════
ANALYSE REQUISE — CADRE ISO 27001:2022
═══════════════════════════════════════════════════════════

Fournis une analyse structurée avec les sections suivantes :

**1. Exposition et enjeux métier (Clause 4 — Contexte)**
   Décris l'impact sur l'organisation en lien avec son secteur d'activité et ses obligations
   réglementaires (ACPR, CNIL, DORA si applicable). 2-3 phrases.

**2. Non-conformités ISO 27001 identifiées**
   Liste les clauses ISO 27001 et contrôles Annexe A non respectés ou insuffisants.
   Format : [Clause / Contrôle] — Description de la non-conformité.

**3. Plan de traitement du risque (Clause 6.1.3)**
   Propose le traitement adapté :
   - Option retenue : RÉDUCTION / TRANSFERT / ACCEPTATION / REFUS
   - 3 à 5 actions correctives référencées avec leur contrôle Annexe A
   - Horizon : court terme (< 3 mois) ou moyen terme (3-12 mois)

**4. Indicateurs de suivi (Clause 9 — Évaluation des performances)**
   2-3 KPIs mesurables pour suivre l'efficacité du traitement.

**5. Mise à jour de la Déclaration d'Applicabilité (SoA)**
   Indique quels contrôles de l'Annexe A doivent être ajoutés ou renforcés dans le SoA.

Contraintes :
- Réponse uniquement en français
- Références normatives obligatoires (numéros de clauses et contrôles Annexe A)
- Style professionnel, normatif, orienté audit et conformité
- Ne pas inventer d'informations absentes du scénario
""".strip()


# ── API call ───────────────────────────────────────────────────────────────────

def analyze_scenario(client: anthropic.Anthropic, row: pd.Series) -> str:
    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(row)}],
    )
    return message.content[0].text.strip()


# ── Display ────────────────────────────────────────────────────────────────────

def display_header(index: int, row: pd.Series) -> None:
    controls_a = ISO27001_CONTROL_MAPPING.get(row["threat_type"], ["A.5", "A.8"])
    print("\n" + "=" * 100)
    print(f"  SCÉNARIO HIGH #{index} — Analyse ISO 27001:2022")
    print("=" * 100)
    print(f"  Risk ID              : {row['risk_id']}")
    print(f"  Type de menace       : {row['threat_type']}")
    print(f"  Actif métier         : {row['asset_type']}")
    print(f"  Criticité            : {row['asset_criticality']}")
    print(f"  Secteur              : {row['industry_sector']}")
    print(f"  Profil attaquant     : {row['threat_actor_profile']}")
    print(f"  Contrôles sécurité   : {row['security_controls']}")
    print(f"  Écart de conformité  : {row['compliance_gap']}/5")
    print(f"  Niveau de risque     : {row['risk_level']}  [EBIOS RM / ISO 27005]")
    print(f"  Contrôles Annexe A   : {' / '.join(controls_a)}")
    print(f"  Période              : {row['time_of_year']}")
    print(f"  Coût de remédiation  : {row['remediation_cost_estimate']}")
    print(f"  Description          : {row['description'][:200]}...")
    print("-" * 100)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "❌  ANTHROPIC_API_KEY introuvable.\n"
            "    Windows  : $env:ANTHROPIC_API_KEY='sk-ant-...'\n"
            "    Mac/Linux: export ANTHROPIC_API_KEY='sk-ant-...'\n"
            "    Puis relance : python src/llm_analysis.py",
            file=sys.stderr,
        )
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    df     = load_dataset()

    selected = select_high_risk_scenarios(df, N_SCENARIOS)
    print(f"Modèle           : {MODEL}")
    print(f"Cadre normatif   : ISO/IEC 27001:2022 (Annexe A)")
    print(f"Classification   : EBIOS RM / ISO 27005")
    print(f"Scénarios HIGH   : {len(selected)} sélectionnés sur {(df['risk_level']=='HIGH').sum()} disponibles")

    for i, (_, row) in enumerate(selected.iterrows(), start=1):
        display_header(i, row)
        analysis = analyze_scenario(client, row)
        print(analysis)

    print("\n✅  Analyse ISO 27001 terminée.")


if __name__ == "__main__":
    main()