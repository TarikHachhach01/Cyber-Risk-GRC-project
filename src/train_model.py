"""
train_model.py
--------------
Entraîne et compare des classifiants pour prédire le niveau de risque cyber.

Features utilisées (AUCUNE data leakage) :
  Catégorielles ordinales : asset_criticality, security_controls,
                            remediation_cost_estimate
  Catégorielles nominales : threat_type, asset_type, industry_sector,
                            time_of_year, threat_actor_profile
  Numérique               : compliance_gap

Cible : risk_level  (LOW / MEDIUM / HIGH)

Modèles comparés :
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost (si installé)

Évaluation :
  - Validation croisée stratifiée 5 folds
  - Test set hold-out 20 %
  - Matrices de confusion
  - Courbes ROC / AUC (one-vs-rest)
  - Importance des variables
  - SHAP (XGBoost — multi-class)
  - Analyse de sensibilité (hyperparamètres)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelBinarizer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("ℹ️  XGBoost non disponible — installe-le avec : pip install xgboost")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("ℹ️  SHAP non disponible — installe-le avec : pip install shap")

# ── Configuration ──────────────────────────────────────────────────────────────
ENRICHED_PATH = Path("data/raw/cyber_risk_dataset_v2_enriched.csv")
BASE_PATH     = Path("data/raw/cyber_risk_dataset_v2.csv")
FIGURES_DIR   = Path("reports/figures")

TARGET_COLUMN = "risk_level"
RISK_ORDER    = ["LOW", "MEDIUM", "HIGH"]
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
CV_FOLDS      = 5

# ── Feature definitions ────────────────────────────────────────────────────────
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


# ── Data loading ───────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    path = ENRICHED_PATH if ENRICHED_PATH.exists() else BASE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}\n"
            f"Lance d'abord : python src/generate_dataset.py"
        )
    df = pd.read_csv(path)
    print(f"✅  Dataset chargé : {path}")
    print(f"    Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    return df


# ── Preprocessor ───────────────────────────────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=list(ORDINAL_FEATURES.values()),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                list(ORDINAL_FEATURES.keys()),
            ),
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                NOMINAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# ── Model definitions ──────────────────────────────────────────────────────────

def build_models() -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(
                max_iter=1_000, class_weight="balanced", random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=4,
                subsample=0.8, random_state=RANDOM_STATE,
            )),
        ]),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=4,
                subsample=0.8, eval_metric="mlogloss",
                random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ])
    return models


# ── Cross-validation ───────────────────────────────────────────────────────────

def cross_validate_model(name: str, pipeline: Pipeline, X: pd.DataFrame, y) -> dict:
    cv     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"],
        return_train_score=True, n_jobs=-1,
    )
    result = {
        "model":             name,
        "cv_accuracy_mean":  scores["test_accuracy"].mean(),
        "cv_accuracy_std":   scores["test_accuracy"].std(),
        "cv_f1_mean":        scores["test_f1_macro"].mean(),
        "cv_f1_std":         scores["test_f1_macro"].std(),
        "cv_precision_mean": scores["test_precision_macro"].mean(),
        "cv_recall_mean":    scores["test_recall_macro"].mean(),
        "train_f1_mean":     scores["train_f1_macro"].mean(),
    }
    gap = result["train_f1_mean"] - result["cv_f1_mean"]
    print(f"\n  {'─' * 60}")
    print(f"  {name}")
    print(f"  {'─' * 60}")
    print(f"  Accuracy  (CV) : {result['cv_accuracy_mean']:.4f} ± {result['cv_accuracy_std']:.4f}")
    print(f"  F1 macro  (CV) : {result['cv_f1_mean']:.4f} ± {result['cv_f1_std']:.4f}")
    print(f"  Précision (CV) : {result['cv_precision_mean']:.4f}")
    print(f"  Rappel    (CV) : {result['cv_recall_mean']:.4f}")
    print(f"  Écart train/val: {gap:+.4f}  {'⚠️  overfitting probable' if gap > 0.05 else '✅ stable'}")
    return result


# ── Test evaluation ────────────────────────────────────────────────────────────

def evaluate_on_test(name, pipeline, X_test, y_test, label_encoder=None) -> dict:
    y_pred = pipeline.predict(X_test)
    if label_encoder is not None:
        y_pred = label_encoder.inverse_transform(y_pred.astype(int))
    print(f"\n  {name} — Test set")
    print(classification_report(y_test, y_pred, labels=RISK_ORDER, zero_division=0))
    return {
        "model":    name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }


# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(name, pipeline, X_test, y_test, label_encoder=None) -> None:
    y_pred = pipeline.predict(X_test)
    if label_encoder is not None:
        y_pred = label_encoder.inverse_transform(y_pred.astype(int))
    cm = confusion_matrix(y_test, y_pred, labels=RISK_ORDER)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=RISK_ORDER, yticklabels=RISK_ORDER)
    plt.title(f"Matrice de confusion — {name}")
    plt.xlabel("Prédiction")
    plt.ylabel("Valeur réelle")
    plt.tight_layout()
    fname = f"confusion_matrix_v2_{name.lower().replace(' ', '_')}.png"
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()
    print(f"  💾 {FIGURES_DIR / fname}")


def plot_cv_comparison(cv_df: pd.DataFrame) -> None:
    metrics = ["cv_accuracy_mean", "cv_f1_mean", "cv_precision_mean", "cv_recall_mean"]
    labels  = ["Accuracy", "F1 macro", "Précision macro", "Rappel macro"]
    colors  = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    x, w    = np.arange(len(cv_df)), 0.2
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (m, l, c) in enumerate(zip(metrics, labels, colors)):
        ax.bar(x + i * w, cv_df[m], w, label=l, color=c)
        if m == "cv_f1_mean":
            ax.errorbar(x + i * w, cv_df[m], yerr=cv_df["cv_f1_std"],
                        fmt="none", color="black", capsize=4, linewidth=1.2)
    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(cv_df["model"], rotation=10, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"Comparaison des modèles — Validation croisée {CV_FOLDS} folds")
    ax.legend(title="Métrique")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_cv_v2.png", dpi=150)
    plt.close()
    print(f"  💾 {FIGURES_DIR / 'model_comparison_cv_v2.png'}")


def plot_roc_auc(models: dict, X_test, y_test, le: LabelEncoder) -> None:
    """Courbes ROC one-vs-rest — une figure par classe LOW / MEDIUM / HIGH."""
    lb    = LabelBinarizer()
    y_bin = lb.fit_transform(le.transform(y_test))   # (n_samples, 3)
    colors_map = {
        "Logistic Regression": "#4C78A8",
        "Random Forest":       "#F58518",
        "Gradient Boosting":   "#54A24B",
        "XGBoost":             "#E45756",
    }
    for class_idx, class_name in enumerate(RISK_ORDER):
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, pipeline in models.items():
            try:
                proba       = pipeline.predict_proba(X_test)
                fpr, tpr, _ = roc_curve(y_bin[:, class_idx], proba[:, class_idx])
                roc_auc     = auc(fpr, tpr)
                ax.plot(fpr, tpr,
                        label=f"{name} (AUC = {roc_auc:.3f})",
                        color=colors_map.get(name, "gray"), linewidth=2)
            except Exception:
                pass
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.set_title(f"Courbe ROC — Classe {class_name} (one-vs-rest)")
        ax.legend(loc="lower right")
        plt.tight_layout()
        fname = f"roc_auc_v2_{class_name.lower()}.png"
        plt.savefig(FIGURES_DIR / fname, dpi=150)
        plt.close()
        print(f"  💾 {FIGURES_DIR / fname}")


def plot_feature_importance(pipeline, model_name, top_n=20):
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    plt.figure(figsize=(11, 8))
    sns.barplot(data=imp_df, x="importance", y="feature", color="#4C78A8")
    plt.title(f"Top {top_n} variables importantes — {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Variable")
    plt.tight_layout()
    fname = f"feature_importance_v2_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()
    print(f"  💾 {FIGURES_DIR / fname}")
    return imp_df


def plot_shap_xgboost(pipeline, X_test, le: LabelEncoder) -> None:
    """SHAP multi-class via TreeExplainer — fonctionne uniquement avec XGBoost."""
    if not SHAP_AVAILABLE:
        print("  ℹ️  SHAP non installé.")
        return
    try:
        preprocessor  = pipeline.named_steps["preprocessor"]
        model         = pipeline.named_steps["model"]
        X_t           = preprocessor.transform(X_test)
        feature_names = preprocessor.get_feature_names_out()

        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_t)
        # shap_values : (n_samples, n_features, n_classes)
        sv_high = shap_values[:, :, RISK_ORDER.index("HIGH")]

        plt.figure(figsize=(10, 8))
        shap.summary_plot(sv_high, X_t, feature_names=feature_names,
                          show=False, max_display=15)
        plt.title("SHAP — XGBoost (classe HIGH)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_v2_xgboost.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  💾 {FIGURES_DIR / 'shap_v2_xgboost.png'}")
    except Exception as e:
        print(f"  ⚠️  SHAP erreur : {e}")


def plot_sensitivity_analysis(X_train, y_train, X_test, y_test) -> None:
    """
    Analyse de sensibilité : F1 macro en fonction des hyperparamètres clés.
    Varie un paramètre à la fois (ceteris paribus) pour XGBoost et Random Forest.
    """
    print("\n  Calcul en cours (2-3 min)...")
    le          = LabelEncoder().fit(RISK_ORDER)
    y_train_enc = le.transform(y_train)
    prep        = build_preprocessor()
    X_tr_t      = prep.fit_transform(X_train)
    X_te_t      = prep.transform(X_test)

    def xgb_f1(preds_enc):
        return f1_score(y_test, le.inverse_transform(preds_enc), average="macro", zero_division=0)

    def rf_f1(preds):
        return f1_score(y_test, preds, average="macro", zero_division=0)

    # XGBoost — n_estimators
    n_est_vals = [50, 100, 150, 200, 300, 400]
    f1_n_est   = [xgb_f1(XGBClassifier(n_estimators=n, learning_rate=0.1, max_depth=4,
                           eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1)
                          .fit(X_tr_t, y_train_enc).predict(X_te_t)) for n in n_est_vals]

    # XGBoost — max_depth
    depth_vals = [2, 3, 4, 5, 6, 7]
    f1_depth   = [xgb_f1(XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=d,
                           eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1)
                          .fit(X_tr_t, y_train_enc).predict(X_te_t)) for d in depth_vals]

    # XGBoost — learning_rate
    lr_vals = [0.01, 0.05, 0.1, 0.2, 0.3]
    f1_lr   = [xgb_f1(XGBClassifier(n_estimators=200, learning_rate=lr, max_depth=4,
                        eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1)
                       .fit(X_tr_t, y_train_enc).predict(X_te_t)) for lr in lr_vals]

    # Random Forest — n_estimators
    rf_vals    = [50, 100, 200, 300, 400, 500]
    f1_rf_nest = [rf_f1(RandomForestClassifier(n_estimators=n, class_weight="balanced",
                          random_state=RANDOM_STATE, n_jobs=-1)
                         .fit(X_tr_t, y_train).predict(X_te_t)) for n in rf_vals]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Analyse de sensibilité aux hyperparamètres", fontsize=14, fontweight="bold")

    cfg = [
        (axes[0, 0], n_est_vals,  f1_n_est,   "#E45756", "XGBoost — n_estimators",   "Nombre d'arbres"),
        (axes[0, 1], depth_vals,  f1_depth,   "#4C78A8", "XGBoost — max_depth",      "Profondeur maximale"),
        (axes[1, 0], lr_vals,     f1_lr,      "#54A24B", "XGBoost — learning_rate",  "Taux d'apprentissage"),
        (axes[1, 1], rf_vals,     f1_rf_nest, "#F58518", "Random Forest — n_estimators", "Nombre d'arbres"),
    ]
    for ax, x_vals, y_vals, color, title, xlabel in cfg:
        ax.plot(x_vals, y_vals, "o-", color=color, linewidth=2, markersize=6)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("F1 macro (test)")
        ax.set_ylim(0.60, 0.85)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sensitivity_analysis_v2.png", dpi=150)
    plt.close()
    print(f"  💾 {FIGURES_DIR / 'sensitivity_analysis_v2.png'}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate
    df = load_dataset()
    assert not {"probability", "impact"}.intersection(df.columns), "Leakage détecté !"
    X, y = df[ALL_FEATURES], df[TARGET_COLUMN]

    print(f"\nFeatures ({len(ALL_FEATURES)}) :")
    print(f"  Ordinales  : {list(ORDINAL_FEATURES.keys())}")
    print(f"  Nominales  : {NOMINAL_FEATURES}")
    print(f"  Numériques : {NUMERIC_FEATURES}")
    print(f"\nRépartition cible :")
    for level in RISK_ORDER:
        n = (y == level).sum()
        print(f"  {level:6s} : {n:5d}  ({n / len(y) * 100:.1f}%)")

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nEntraînement : {X_train.shape[0]} lignes  |  Test : {X_test.shape[0]} lignes")

    # 3. Label encoder for XGBoost
    le          = LabelEncoder().fit(RISK_ORDER)
    y_train_enc = le.transform(y_train)

    # 4. Build & cross-validate
    models = build_models()
    print(f"\n{'═' * 65}\n  VALIDATION CROISÉE — {CV_FOLDS} FOLDS STRATIFIÉS\n{'═' * 65}")
    cv_results = []
    for name, pipeline in models.items():
        _y = y_train_enc if name == "XGBoost" else y_train
        cv_results.append(cross_validate_model(name, pipeline, X_train, _y))
    cv_df = pd.DataFrame(cv_results).sort_values("cv_f1_mean", ascending=False)
    plot_cv_comparison(cv_df)

    # 5. Fit + test evaluation + confusion matrices
    print(f"\n{'═' * 65}\n  ÉVALUATION SUR LE JEU DE TEST (hold-out 20 %)\n{'═' * 65}")
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train_enc if name == "XGBoost" else y_train)
        evaluate_on_test(name, pipeline, X_test, y_test,
                         le if name == "XGBoost" else None)
        plot_confusion_matrix(name, pipeline, X_test, y_test,
                              le if name == "XGBoost" else None)

    # 6. ROC / AUC
    print(f"\n{'═' * 65}\n  COURBES ROC / AUC (one-vs-rest)\n{'═' * 65}")
    plot_roc_auc(models, X_test, y_test, le)

    # 7. Feature importance
    print(f"\n{'═' * 65}\n  IMPORTANCE DES VARIABLES\n{'═' * 65}")
    for name in ["Random Forest", "Gradient Boosting", "XGBoost"]:
        if name in models:
            print(f"\n{name} :")
            imp = plot_feature_importance(models[name], name)
            if imp is not None:
                print(imp.head(10).round(4).to_string(index=False))

    # 8. SHAP — XGBoost uniquement (supporte multi-class)
    if XGBOOST_AVAILABLE and SHAP_AVAILABLE and "XGBoost" in models:
        print(f"\n{'═' * 65}\n  SHAP — XGBoost (multi-class)\n{'═' * 65}")
        plot_shap_xgboost(models["XGBoost"], X_test, le)

    # 9. Sensitivity analysis
    if XGBOOST_AVAILABLE:
        print(f"\n{'═' * 65}\n  ANALYSE DE SENSIBILITÉ\n{'═' * 65}")
        plot_sensitivity_analysis(X_train, y_train, X_test, y_test)

    # 10. Summary
    print(f"\n{'═' * 65}\n  RÉSUMÉ FINAL\n{'═' * 65}")
    summary = cv_df[["model", "cv_accuracy_mean", "cv_f1_mean", "cv_f1_std"]].copy()
    summary.columns = ["Modèle", "Accuracy (CV)", "F1 macro (CV)", "Écart-type F1"]
    print(summary.round(4).to_string(index=False))
    best = cv_df.iloc[0]
    print(f"\n🏆 Meilleur modèle : {best['model']}")
    print(f"   F1 macro       : {best['cv_f1_mean']:.4f} ± {best['cv_f1_std']:.4f}")
    print(
        "\nℹ️  Ces scores reflètent un vrai apprentissage : probability et impact "
        "ont été retirés des features.\n"
        "    Le modèle apprend à partir du type de menace, de l'actif, "
        "du secteur, du profil d'acteur et des contrôles."
    )


if __name__ == "__main__":
    main()