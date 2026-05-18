"""
dashboard.py
------------
Application Streamlit — Système de classification et d'analyse des risques cyber.

Cadres normatifs :
  - Classification ML  : EBIOS RM / ISO 27005
  - Analyse LLM        : ISO/IEC 27001:2022

Pages :
  1. Classification     — prédiction ML + explication contextuelle
  2. Analyse ISO 27001  — rapport normatif + risque résiduel
  3. Dataset            — visualisations du portefeuille de risques
  4. Performances       — résultats et métriques des modèles ML

Lancer depuis la racine du projet :
  streamlit run app/dashboard.py
"""

import os
from pathlib import Path

import anthropic
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler,
)
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent.parent
DATA_ENRICHED = ROOT / "data/raw/cyber_risk_dataset_v2_enriched.csv"
DATA_BASE     = ROOT / "data/raw/cyber_risk_dataset_v2.csv"
FIGURES_DIR   = ROOT / "reports/figures"

# ── Feature schema ─────────────────────────────────────────────────────────────
RISK_ORDER  = ["LOW", "MEDIUM", "HIGH"]
RISK_COLORS = {"LOW": "#2e7d32", "MEDIUM": "#e65100", "HIGH": "#b71c1c"}
RISK_LABELS = {"LOW": "Faible", "MEDIUM": "Modéré", "HIGH": "Élevé"}

ORDINAL_FEATURES = {
    "asset_criticality":         ["Faible", "Moyenne", "Élevée"],
    "security_controls":         ["Faibles", "Partiels", "Renforcés"],
    "remediation_cost_estimate": ["Faible", "Modéré", "Élevé", "Critique"],
}
NOMINAL_FEATURES = [
    "threat_type", "asset_type", "industry_sector",
    "time_of_year", "threat_actor_profile",
]
NUMERIC_FEATURES = ["compliance_gap"]
ALL_FEATURES     = list(ORDINAL_FEATURES.keys()) + NOMINAL_FEATURES + NUMERIC_FEATURES

# ── Domain values (must match training data exactly) ───────────────────────────
THREAT_TYPES = [
    "Rançongiciel", "Hameçonnage", "Fuite de données",
    "Compromission de compte", "Attaque DDoS",
    "Menace interne", "Malware", "Compromission cloud",
]
ASSET_TYPES = [
    "Base de données clients", "Application de gestion des sinistres",
    "Portail assuré", "Infrastructure cloud", "Serveur financier",
    "Poste collaborateur", "API partenaire", "Système de souscription",
]
INDUSTRY_SECTORS      = ["Finance", "Santé", "Énergie", "Retail", "Télécoms", "Industrie"]
TIME_OF_YEAR          = ["Q1", "Q2", "Q3", "Q4"]
THREAT_ACTOR_PROFILES = [
    "Script kiddie", "Hacktiviste",
    "Cybercriminel organisé", "Insider", "État-nation",
]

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

THREAT_SEVERITY = {
    "Rançongiciel": "critique", "Fuite de données": "élevée",
    "Compromission cloud": "élevée", "Menace interne": "élevée",
    "Compromission de compte": "modérée", "Malware": "modérée",
    "Hameçonnage": "modérée", "Attaque DDoS": "modérée",
}
ACTOR_SOPHISTICATION = {
    "État-nation": "très élevée", "Cybercriminel organisé": "élevée",
    "Insider": "élevée", "Hacktiviste": "modérée", "Script kiddie": "faible",
}
SECTOR_SENSITIVITY = {
    "Finance": "très réglementé (ACPR, DORA, RGPD)",
    "Santé": "très réglementé (HDS, RGPD, données de santé)",
    "Énergie": "critique (OIV, NIS2, continuité de service)",
    "Télécoms": "réglementé (ANSSI, NIS2)",
    "Industrie": "réglementé (NIS2, continuité de production)",
    "Retail": "standard (RGPD, données de paiement)",
}


# ── Data & model loading ───────────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    path = DATA_ENRICHED if DATA_ENRICHED.exists() else DATA_BASE
    return pd.read_csv(path)


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df[ALL_FEATURES]
    y = df["risk_level"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    le          = LabelEncoder()
    le.fit(RISK_ORDER)
    y_train_enc = le.transform(y_train)

    def preprocessor():
        return ColumnTransformer(
            transformers=[
                ("ordinal", OrdinalEncoder(
                    categories=list(ORDINAL_FEATURES.values()),
                    handle_unknown="use_encoded_value", unknown_value=-1,
                ), list(ORDINAL_FEATURES.keys())),
                ("nominal", OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False,
                ), NOMINAL_FEATURES),
                ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ],
            remainder="drop", verbose_feature_names_out=True,
        )

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor()),
            ("model", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", preprocessor()),
            ("model", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1,
                max_depth=4, random_state=42)),
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", preprocessor()),
            ("model", XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=4,
                eval_metric="mlogloss", random_state=42, n_jobs=-1)),
        ]),
    }
    for name, pipeline in models.items():
        _y = y_train_enc if name == "XGBoost" else y_train
        pipeline.fit(X_train, _y)

    return models, le


# ── Smart contextual explanation ───────────────────────────────────────────────

def generate_contextual_explanation(scenario: dict, prediction: str, proba_dict: dict) -> str:
    """
    Generates a dynamic, scenario-specific explanation rather than a fixed string.
    """
    threat      = scenario["threat_type"]
    asset       = scenario["asset_type"]
    actor       = scenario["threat_actor_profile"]
    controls    = scenario["security_controls"]
    sector      = scenario["industry_sector"]
    gap         = scenario["compliance_gap"]
    criticality = scenario["asset_criticality"]
    period      = scenario["time_of_year"]

    sev         = THREAT_SEVERITY.get(threat, "modérée")
    soph        = ACTOR_SOPHISTICATION.get(actor, "modérée")
    sector_ctx  = SECTOR_SENSITIVITY.get(sector, "réglementé")
    confidence  = proba_dict.get(prediction, 0)

    # Build dynamic factors list
    aggravating = []
    mitigating  = []

    if controls == "Faibles":
        aggravating.append("des contrôles de sécurité insuffisants")
    elif controls == "Renforcés":
        mitigating.append("des contrôles de sécurité renforcés")

    if gap >= 4:
        aggravating.append(f"un écart de conformité critique ({gap}/5)")
    elif gap <= 2:
        mitigating.append(f"un écart de conformité limité ({gap}/5)")

    if criticality == "Élevée":
        aggravating.append("une criticité d'actif maximale")
    elif criticality == "Faible":
        mitigating.append("une criticité d'actif limitée")

    if actor in ["État-nation", "Cybercriminel organisé"]:
        aggravating.append(f"un profil d'attaquant de sophistication {soph}")
    elif actor == "Script kiddie":
        mitigating.append("un attaquant de faible sophistication technique")

    if period == "Q4":
        aggravating.append("une période Q4 statistiquement plus exposée")

    agg_str = (", ".join(aggravating) + ".") if aggravating else ""
    mit_str = (", ".join(mitigating) + ".") if mitigating else ""

    if prediction == "HIGH":
        intro = (
            f"Le scénario {threat} ciblant {asset} dans le secteur {sector} "
            f"({sector_ctx}) présente une exposition élevée. "
        )
        body = f"Les facteurs aggravants identifiés incluent {agg_str} " if agg_str else ""
        action = (
            "Un plan de traitement du risque ISO 27001 (Clause 6.1.3) doit être déclenché "
            "immédiatement, avec priorisation des contrôles défaillants de l'Annexe A."
        )

    elif prediction == "MEDIUM":
        intro = (
            f"Le scénario {threat} ciblant {asset} dans le secteur {sector} "
            f"({sector_ctx}) présente un niveau d'exposition modéré "
            f"(confiance : {confidence:.0%}). "
        )
        body = ""
        if agg_str:
            body += f"Points de vigilance : {agg_str} "
        if mit_str:
            body += f"Facteurs atténuants : {mit_str} "
        action = (
            "Une revue des contrôles de l'Annexe A et un suivi renforcé sont recommandés "
            "à court terme, sans nécessiter de traitement d'urgence."
        )

    else:  # LOW
        intro = (
            f"Le scénario {threat} ciblant {asset} dans le secteur {sector} "
            f"présente une exposition résiduelle faible (confiance : {confidence:.0%}). "
        )
        body = f"Les éléments atténuants incluent {mit_str} " if mit_str else ""
        action = (
            "Le risque peut être accepté sous réserve d'une revue périodique "
            "et du maintien des contrôles en place. "
            f"La sophistication limitée de l'acteur ({actor}) "
            "réduit la probabilité d'une attaque aboutie."
        )

    return intro + body + action


# ── ISO 27001 prompts ──────────────────────────────────────────────────────────

ISO27001_SYSTEM = (
    "Tu es un expert en management de la sécurité de l'information, certifié ISO 27001 Lead Auditor, "
    "spécialisé dans le secteur de l'assurance. "
    "Tu analyses les scénarios de risque dans le cadre normatif ISO/IEC 27001:2022 et son Annexe A. "
    "Tes analyses respectent le cycle PDCA et la Déclaration d'Applicabilité (SoA). "
    "Tu identifies les non-conformités, les contrôles Annexe A applicables, "
    "et proposes des plans de traitement conformes à la clause 6.1.3. "
    "Tu réponds uniquement en français, style professionnel et normatif."
)

RESIDUAL_SYSTEM = (
    "Tu es un expert en appréciation du risque résiduel selon ISO/IEC 27001:2022 et ISO 27005. "
    "À partir d'un scénario de risque initial et de son plan de traitement, "
    "tu évalues le risque résiduel en estimant la gravité et la vraisemblance après traitement. "
    "Tu réponds UNIQUEMENT en JSON valide, sans texte avant ou après. "
    "Structure exacte attendue : "
    '{"gravite_residuelle": <1-5>, "vraisemblance_residuelle": <1-5>, '
    '"score_residuel": <1-25>, "niveau_residuel": "<LOW|MEDIUM|HIGH>", '
    '"justification": "<2-3 phrases max>"}'
)


def build_iso27001_prompt(scenario: dict) -> str:
    controls_a   = ISO27001_CONTROL_MAPPING.get(scenario.get("threat_type", ""), ["A.5", "A.8"])
    controls_str = " / ".join(controls_a)
    return f"""
Analyse le scénario suivant dans le cadre ISO/IEC 27001:2022.

CONTEXTE (classification EBIOS RM / ISO 27005) :
- Type de menace        : {scenario.get('threat_type')}
- Actif métier          : {scenario.get('asset_type')}
- Criticité de l'actif  : {scenario.get('asset_criticality')}
- Secteur d'activité    : {scenario.get('industry_sector')}
- Profil de l'attaquant : {scenario.get('threat_actor_profile')}
- Contrôles sécurité    : {scenario.get('security_controls')}
- Écart de conformité   : {scenario.get('compliance_gap')}/5
- Niveau de risque      : {scenario.get('risk_level')}
- Période               : {scenario.get('time_of_year')}
- Coût de remédiation   : {scenario.get('remediation_cost_estimate')}
- Contrôles Annexe A    : {controls_str}

ANALYSE REQUISE — ISO 27001:2022 :

**1. Exposition et contexte (Clause 4)**
Impact métier et obligations réglementaires (ACPR, CNIL, DORA). 2-3 phrases.

**2. Non-conformités ISO 27001 identifiées**
[Clause / Contrôle Annexe A] — Description et sévérité de la non-conformité.

**3. Plan de traitement du risque (Clause 6.1.3)**
- Option retenue : RÉDUCTION / TRANSFERT / ACCEPTATION / REFUS
- 3 à 5 actions correctives avec référence Annexe A et horizon temporel

**4. Indicateurs de suivi (Clause 9)**
2-3 KPIs mesurables pour évaluer l'efficacité du traitement.

**5. Mise à jour SoA**
Contrôles Annexe A à ajouter ou renforcer dans la Déclaration d'Applicabilité.

Style normatif, références ISO obligatoires, en français uniquement.
""".strip()


def build_residual_prompt(scenario: dict, treatment_plan: str) -> str:
    return f"""
Scénario de risque initial :
- Type de menace       : {scenario.get('threat_type')}
- Actif métier         : {scenario.get('asset_type')}
- Criticité actif      : {scenario.get('asset_criticality')}
- Contrôles sécurité   : {scenario.get('security_controls')}
- Écart de conformité  : {scenario.get('compliance_gap')}/5
- Niveau de risque     : {scenario.get('risk_level')}
- Profil attaquant     : {scenario.get('threat_actor_profile')}

Plan de traitement appliqué (extrait de l'analyse ISO 27001) :
{treatment_plan[:1200]}

Évalue le risque résiduel après application complète du plan de traitement.
Gravité et vraisemblance sur une échelle de 1 (minimal) à 5 (maximal).
Niveau résiduel : score <= 6 → LOW, score <= 14 → MEDIUM, score > 14 → HIGH.
Réponds uniquement en JSON valide.
""".strip()


# ── CSS styling ────────────────────────────────────────────────────────────────

def apply_styles():
    st.markdown("""
    <style>
        /* Global font */
        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #0f1923;
        }
        [data-testid="stSidebar"] * {
            color: #e0e6ed !important;
        }
        [data-testid="stSidebar"] .stRadio label {
            font-size: 0.9rem;
            padding: 6px 0;
            cursor: pointer;
        }

        /* Page header */
        h1 { font-size: 1.6rem; font-weight: 600; color: #1a1a2e; }
        h2 { font-size: 1.25rem; font-weight: 600; color: #1a1a2e; }
        h3 { font-size: 1.05rem; font-weight: 500; color: #2c3e50; }

        /* Risk badge */
        .risk-badge {
            display: inline-block;
            padding: 6px 18px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.9rem;
            letter-spacing: 0.05em;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 12px;
        }

        /* Buttons */
        .stButton > button {
            background-color: #1a1a2e;
            color: white;
            border: none;
            border-radius: 4px;
            padding: 0.6rem 1.5rem;
            font-weight: 500;
            font-size: 0.9rem;
            transition: background 0.2s;
        }
        .stButton > button:hover {
            background-color: #16213e;
        }

        /* Info / warning boxes */
        [data-testid="stInfo"] {
            background-color: #f0f4ff;
            border-left: 3px solid #3b4fd8;
        }

        /* Divider */
        hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.5rem 0; }

        /* Table */
        .dataframe { font-size: 0.85rem; }

        /* Caption */
        .caption { font-size: 0.78rem; color: #64748b; }
    </style>
    """, unsafe_allow_html=True)


def risk_badge(level: str) -> str:
    color = RISK_COLORS[level]
    label = RISK_LABELS[level]
    return (
        f"<span class='risk-badge' style='background:{color}18;"
        f"color:{color};border:1px solid {color}55;'>"
        f"Risque {label} ({level})</span>"
    )


# ── Page 1 : Classification ────────────────────────────────────────────────────

def page_classification(models: dict, le: LabelEncoder) -> None:
    st.title("Classification du risque cyber")
    st.caption("Cadre normatif : EBIOS RM / ISO 27005 — Modèles : Logistic Regression · Random Forest · Gradient Boosting · XGBoost")
    st.markdown("---")

    with st.form("classification_form"):
        st.markdown("#### Caractéristiques du scénario")

        col1, col2 = st.columns(2)
        with col1:
            threat_type       = st.selectbox("Type de menace",         THREAT_TYPES)
            asset_type        = st.selectbox("Actif métier",           ASSET_TYPES)
            asset_criticality = st.selectbox("Criticité de l'actif",   ["Faible", "Moyenne", "Élevée"])
            security_controls = st.selectbox("Contrôles de sécurité",  ["Faibles", "Partiels", "Renforcés"])
            compliance_gap    = st.slider("Écart de conformité (1 = faible, 5 = critique)", 1, 5, 3)

        with col2:
            industry_sector           = st.selectbox("Secteur d'activité",        INDUSTRY_SECTORS)
            threat_actor_profile      = st.selectbox("Profil de l'attaquant",     THREAT_ACTOR_PROFILES)
            time_of_year              = st.selectbox("Période",                   TIME_OF_YEAR)
            remediation_cost_estimate = st.selectbox("Coût de remédiation estimé",
                                                      ["Faible", "Modéré", "Élevé", "Critique"])
            model_choice = st.selectbox("Modèle de classification",               list(models.keys()))

        submitted = st.form_submit_button("Classifier le scénario", use_container_width=True)

    if submitted:
        scenario = {
            "threat_type": threat_type, "asset_type": asset_type,
            "asset_criticality": asset_criticality, "security_controls": security_controls,
            "compliance_gap": compliance_gap, "industry_sector": industry_sector,
            "threat_actor_profile": threat_actor_profile, "time_of_year": time_of_year,
            "remediation_cost_estimate": remediation_cost_estimate,
        }

        X_input   = pd.DataFrame([scenario])
        pipeline  = models[model_choice]
        proba_raw = pipeline.predict_proba(X_input)[0]

        if model_choice == "XGBoost":
            pred_enc   = pipeline.predict(X_input)[0]
            prediction = le.inverse_transform([int(pred_enc)])[0]
            proba_dict = dict(zip(le.classes_, proba_raw))
        else:
            prediction = pipeline.predict(X_input)[0]
            proba_dict = dict(zip(pipeline.classes_, proba_raw))

        for c in RISK_ORDER:
            proba_dict.setdefault(c, 0.0)

        st.session_state["scenario"]   = scenario
        st.session_state["prediction"] = prediction
        st.session_state["proba_dict"] = proba_dict

    if "prediction" in st.session_state:
        prediction = st.session_state["prediction"]
        proba_dict = st.session_state["proba_dict"]
        scenario   = st.session_state["scenario"]

        st.markdown("---")
        st.markdown("#### Résultat de la classification")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown(risk_badge(prediction), unsafe_allow_html=True)
            st.markdown(f"**Modèle** : {st.session_state.get('model_choice', model_choice)}")
            st.markdown(f"**Confiance** : {proba_dict.get(prediction, 0):.1%}")

        with col2:
            prob_df = pd.DataFrame({
                "Classe":      RISK_ORDER,
                "Probabilité": [proba_dict.get(c, 0) for c in RISK_ORDER],
            })
            fig, ax = plt.subplots(figsize=(7, 2.5))
            bars = ax.barh(
                prob_df["Classe"],
                prob_df["Probabilité"],
                color=[RISK_COLORS[c] for c in RISK_ORDER],
                height=0.5,
            )
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probabilité", fontsize=9)
            ax.tick_params(labelsize=9)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
            ax.axvline(0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close()

        st.markdown("#### Interprétation contextuelle")
        explanation = generate_contextual_explanation(scenario, prediction, proba_dict)
        st.markdown(
            f"<div style='background:#f8fafc;border-left:3px solid {RISK_COLORS[prediction]};"
            f"padding:14px 18px;border-radius:4px;font-size:0.92rem;line-height:1.6;'>"
            f"{explanation}</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<p class='caption' style='margin-top:12px;'>"
            "Ce scénario est disponible pour l'analyse ISO 27001 via la page correspondante."
            "</p>",
            unsafe_allow_html=True,
        )


# ── Page 2 : Analyse ISO 27001 ─────────────────────────────────────────────────

def page_iso27001(api_key: str) -> None:
    st.title("Analyse ISO 27001:2022")
    st.caption("Cadre normatif : ISO/IEC 27001:2022 — Annexe A · PDCA · SoA · Clause 6.1.3")
    st.markdown("---")

    scenario   = st.session_state.get("scenario")
    prediction = st.session_state.get("prediction")

    if not scenario:
        st.info("Configurez un scénario sur la page Classification avant de générer l'analyse.")
        return

    st.markdown("#### Scénario en cours d'analyse")
    col1, col2, col3 = st.columns(3)
    items = list(scenario.items())
    with col1:
        for k, v in items[:3]:
            st.markdown(f"**{k.replace('_', ' ').title()}** : {v}")
    with col2:
        for k, v in items[3:6]:
            st.markdown(f"**{k.replace('_', ' ').title()}** : {v}")
    with col3:
        for k, v in items[6:]:
            st.markdown(f"**{k.replace('_', ' ').title()}** : {v}")

    if prediction:
        st.markdown(
            f"Niveau de risque initial (EBIOS RM) : {risk_badge(prediction)}",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    if not api_key:
        st.warning("Clé API Anthropic non configurée. Renseignez-la dans la barre latérale.")
        return

    if st.button("Générer l'analyse ISO 27001", use_container_width=True):
        scenario_with_risk = {**scenario, "risk_level": prediction or "HIGH"}

        # Step 1 — ISO 27001 analysis
        with st.spinner("Génération de l'analyse ISO 27001..."):
            try:
                client  = anthropic.Anthropic(api_key=api_key)
                msg     = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=1400,
                    system=ISO27001_SYSTEM,
                    messages=[{"role": "user",
                               "content": build_iso27001_prompt(scenario_with_risk)}],
                )
                analysis = msg.content[0].text.strip()
                st.session_state["iso_analysis"] = analysis
            except Exception as e:
                st.error(f"Erreur API (analyse) : {e}")
                return

        # Step 2 — Residual risk calculation
        with st.spinner("Calcul du risque résiduel..."):
            try:
                msg2 = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=300,
                    system=RESIDUAL_SYSTEM,
                    messages=[{"role": "user",
                               "content": build_residual_prompt(scenario_with_risk, analysis)}],
                )
                import json
                raw = msg2.content[0].text.strip()
                # Strip markdown code fences Claude sometimes wraps JSON in
                import re as _re
                raw = raw.replace("```json", "").replace("```", "").strip()
                match = _re.search(r'\{.*\}', raw, _re.DOTALL)
                if match:
                    raw = match.group(0)
                residual = json.loads(raw)
                st.session_state["residual"] = residual
            except Exception as e:
                st.session_state["residual"] = None

    if "iso_analysis" in st.session_state:
        st.markdown("---")
        st.markdown("#### Rapport ISO 27001:2022")
        st.markdown(st.session_state["iso_analysis"])

        # Residual risk panel
        st.markdown("---")
        st.markdown("#### Risque résiduel")
        st.caption(
            "Scénario de risque subsistant après application complète du plan de traitement. "
            "Évaluation basée sur la gravité et la vraisemblance résiduelles (ISO 27005)."
        )

        residual = st.session_state.get("residual")
        if residual:
            grav  = residual.get("gravite_residuelle", "-")
            vrai  = residual.get("vraisemblance_residuelle", "-")
            score = residual.get("score_residuel", "-")
            level = residual.get("niveau_residuel", "-")
            just  = residual.get("justification", "")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Gravité résiduelle",       f"{grav} / 5")
            col2.metric("Vraisemblance résiduelle",  f"{vrai} / 5")
            col3.metric("Score résiduel",            f"{score} / 25")
            col4.metric("Niveau résiduel",           level)

            if prediction and level in RISK_ORDER:
                initial_idx  = RISK_ORDER.index(prediction)
                residual_idx = RISK_ORDER.index(level)
                delta        = initial_idx - residual_idx

                if delta > 0:
                    st.success(
                        f"Le traitement réduit le niveau de risque de **{prediction}** "
                        f"à **{level}** — réduction effective confirmée."
                    )
                elif delta == 0:
                    st.warning(
                        f"Le niveau résiduel reste **{level}** après traitement. "
                        "Des mesures complémentaires ou un transfert du risque (assurance cyber) "
                        "sont à envisager."
                    )
                else:
                    st.error(
                        "Le risque résiduel estimé dépasse le risque initial. "
                        "Réviser le plan de traitement."
                    )

            if just:
                st.markdown(
                    f"<div style='background:#f8fafc;border-left:3px solid #64748b;"
                    f"padding:12px 16px;border-radius:4px;font-size:0.9rem;margin-top:8px;'>"
                    f"{just}</div>",
                    unsafe_allow_html=True,
                )

            # Visual — before/after
            fig, ax = plt.subplots(figsize=(7, 2.5))
            labels  = ["Risque initial", "Risque résiduel"]
            levels  = [prediction, level if level in RISK_ORDER else prediction]
            values  = [RISK_ORDER.index(l) + 1 for l in levels]
            colors  = [RISK_COLORS[l] for l in levels]
            bars    = ax.barh(labels, values, color=colors, height=0.4)
            ax.set_xlim(0, 3.5)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["LOW", "MEDIUM", "HIGH"], fontsize=9)
            ax.bar_label(bars, labels=[f"{l}" for l in levels], padding=6, fontsize=9)
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.tick_params(left=False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close()
        else:
            st.info("Le calcul du risque résiduel n'a pas pu être complété.")

        st.markdown(
            "<p class='caption'>Analyse générée par Claude (Anthropic) — "
            "Cadre ISO/IEC 27001:2022</p>",
            unsafe_allow_html=True,
        )


# ── Page 3 : Dataset ───────────────────────────────────────────────────────────

def page_dataset(df: pd.DataFrame) -> None:
    st.title("Portefeuille de risques")
    st.caption("Dataset synthétique — 10 000 scénarios de risques cyber, secteur assurance")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Scénarios", f"{len(df):,}")
    col2.metric("Risques HIGH",   f"{(df['risk_level']=='HIGH').sum():,}",
                f"{(df['risk_level']=='HIGH').mean()*100:.1f}%")
    col3.metric("Risques MEDIUM", f"{(df['risk_level']=='MEDIUM').sum():,}",
                f"{(df['risk_level']=='MEDIUM').mean()*100:.1f}%")
    col4.metric("Risques LOW",    f"{(df['risk_level']=='LOW').sum():,}",
                f"{(df['risk_level']=='LOW').mean()*100:.1f}%")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Distribution des niveaux de risque")
        counts = df["risk_level"].value_counts().reindex(RISK_ORDER)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(RISK_ORDER, counts.values, color=[RISK_COLORS[r] for r in RISK_ORDER], width=0.5)
        ax.set_ylabel("Nombre de scénarios", fontsize=9)
        ax.tick_params(labelsize=9)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 40, str(v), ha="center", fontsize=9, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Taux de risque HIGH par secteur")
        high_s = (
            df.groupby("industry_sector")["risk_level"]
            .apply(lambda s: (s == "HIGH").mean() * 100)
            .sort_values(ascending=True)
        )
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.barh(high_s.index, high_s.values, color="#b71c1c", height=0.5)
        ax.set_xlabel("Taux de risque HIGH (%)", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Exposition par profil d'attaquant")
        actor_order = (
            df.groupby("threat_actor_profile")["risk_level"]
            .apply(lambda s: (s == "HIGH").mean())
            .sort_values(ascending=False).index.tolist()
        )
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(
            data=df, y="threat_actor_profile", hue="risk_level",
            order=actor_order, hue_order=RISK_ORDER,
            palette=[RISK_COLORS[r] for r in RISK_ORDER], ax=ax,
        )
        ax.set_xlabel("Nombre de scénarios", fontsize=9)
        ax.set_ylabel("", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(title="Niveau", fontsize=8, title_fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Exposition par type de menace")
        threat_order = (
            df.groupby("threat_type")["risk_level"]
            .apply(lambda s: (s == "HIGH").mean())
            .sort_values(ascending=False).index.tolist()
        )
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(
            data=df, y="threat_type", hue="risk_level",
            order=threat_order, hue_order=RISK_ORDER,
            palette=[RISK_COLORS[r] for r in RISK_ORDER], ax=ax,
        )
        ax.set_xlabel("Nombre de scénarios", fontsize=9)
        ax.set_ylabel("", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(title="Niveau", fontsize=8, title_fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("#### Matrice d'exposition — Secteur × Profil d'attaquant")
    pivot = df.pivot_table(
        index="industry_sector", columns="threat_actor_profile",
        values="risk_level",
        aggfunc=lambda s: (s == "HIGH").mean() * 100
    ).round(1)
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap="Reds",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Taux HIGH (%)"},
    )
    ax.set_xlabel("Profil d'attaquant", fontsize=9)
    ax.set_ylabel("Secteur", fontsize=9)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Page 4 : Performances ──────────────────────────────────────────────────────

def page_performances() -> None:
    st.title("Performances des modèles ML")
    st.caption("Cadre : EBIOS RM / ISO 27005 — Classification supervisée multi-classe (LOW / MEDIUM / HIGH)")
    st.markdown("---")

    st.markdown("#### Résumé — Validation croisée stratifiée (5 folds)")
    perf = pd.DataFrame({
        "Modèle":         ["Logistic Regression", "XGBoost", "Gradient Boosting", "Random Forest"],
        "Accuracy (CV)":  [0.7387, 0.7524, 0.7466, 0.7263],
        "F1 macro (CV)":  [0.7413, 0.7399, 0.7350, 0.7033],
        "Écart-type F1":  [0.0106, 0.0084, 0.0075, 0.0162],
        "Surapprentissage": ["Stable", "Léger", "Modéré", "Élevé"],
    })
    st.dataframe(perf, use_container_width=True, hide_index=True)

    if not FIGURES_DIR.exists():
        st.warning("Figures non disponibles. Exécutez : python src/train_model.py")
        return

    st.markdown("---")

    figures = {
        "Comparaison des modèles (validation croisée)": "model_comparison_cv_v2.png",
        "Matrice de confusion — Logistic Regression":   "confusion_matrix_v2_logistic_regression.png",
        "Matrice de confusion — Random Forest":          "confusion_matrix_v2_random_forest.png",
        "Matrice de confusion — Gradient Boosting":      "confusion_matrix_v2_gradient_boosting.png",
        "Matrice de confusion — XGBoost":                "confusion_matrix_v2_xgboost.png",
        "Courbe ROC — Classe LOW":                       "roc_auc_v2_low.png",
        "Courbe ROC — Classe MEDIUM":                    "roc_auc_v2_medium.png",
        "Courbe ROC — Classe HIGH":                      "roc_auc_v2_high.png",
        "Importance des variables — Random Forest":      "feature_importance_v2_random_forest.png",
        "Importance des variables — Gradient Boosting":  "feature_importance_v2_gradient_boosting.png",
        "Importance des variables — XGBoost":            "feature_importance_v2_xgboost.png",
        "SHAP — XGBoost (classe HIGH)":                  "shap_v2_xgboost.png",
        "Analyse de sensibilité aux hyperparamètres":    "sensitivity_analysis_v2.png",
    }

    groups = {
        "Comparaison globale":      ["Comparaison des modèles (validation croisée)"],
        "Matrices de confusion":    [k for k in figures if "Matrice" in k],
        "Courbes ROC / AUC":        [k for k in figures if "Courbe ROC" in k],
        "Importance des variables": [k for k in figures if "Importance" in k],
        "Analyse avancée":          ["SHAP — XGBoost (classe HIGH)",
                                     "Analyse de sensibilité aux hyperparamètres"],
    }

    for group_name, fig_keys in groups.items():
        st.markdown(f"#### {group_name}")
        cols = st.columns(min(len(fig_keys), 2))
        for i, key in enumerate(fig_keys):
            path = FIGURES_DIR / figures[key]
            with cols[i % 2]:
                if path.exists():
                    st.image(str(path), caption=key, use_container_width=True)
                else:
                    st.caption(f"Fichier manquant : {figures[key]}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="Cyber Risk — EBIOS RM · ISO 27001",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()

    # Sidebar
    with st.sidebar:
        st.markdown(
            "<div style='padding:16px 0 8px;'>"
            "<p style='font-size:1.1rem;font-weight:700;margin:0;'>Cyber Risk GRC</p>"
            "<p style='font-size:0.78rem;margin:4px 0 0;opacity:0.7;'>"
            "IA appliquée à la gestion des risques cyber en assurance</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["Classification", "Analyse ISO 27001", "Portefeuille", "Performances"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        api_key = st.text_input(
            "Clé API Anthropic",
            type="password",
            placeholder="sk-ant-api03-...",
            help="Requise pour la page Analyse ISO 27001",
        )
        if not api_key:
            api_key = os.getenv("ANTHROPIC_API_KEY", "")

        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.78rem;opacity:0.75;line-height:1.8;'>"
            "<b>Cadres normatifs</b><br>"
            "Classification : EBIOS RM / ISO 27005<br>"
            "Analyse LLM : ISO/IEC 27001:2022<br><br>"
            "<b>Modèles ML</b><br>"
            "Logistic Regression · Random Forest<br>"
            "Gradient Boosting · XGBoost<br><br>"
            "<b>Dataset</b><br>"
            "10 000 scénarios synthétiques<br>"
            "Secteur assurance — France"
            "</div>",
            unsafe_allow_html=True,
        )

    # Load data & train
    with st.spinner("Initialisation..."):
        df = load_data()
        models, le = train_models(df)

    if page == "Classification":
        page_classification(models, le)
    elif page == "Analyse ISO 27001":
        page_iso27001(api_key)
    elif page == "Portefeuille":
        page_dataset(df)
    elif page == "Performances":
        page_performances()


if __name__ == "__main__":
    main()