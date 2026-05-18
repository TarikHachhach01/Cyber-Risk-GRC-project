"""
enrich_descriptions.py
-----------------------
Remplace les descriptions template du dataset par des textes générés par Claude.

Fonctionnement :
  - Lit data/raw/cyber_risk_dataset_v2.csv
  - Appelle Claude claude-haiku-4-5-20251001 par lots de BATCH_SIZE lignes
  - Sauvegarde un checkpoint toutes les 10 batchs pour éviter de perdre le travail
  - Écrit le résultat dans data/raw/cyber_risk_dataset_v2_enriched.csv

Prérequis :
  export ANTHROPIC_API_KEY='sk-ant-...'
  pip install anthropic

Coût estimé pour 10 000 lignes avec claude-haiku : ~1-3 USD
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_PATH   = Path("data/raw/cyber_risk_dataset_v2.csv")
OUTPUT_PATH = Path("data/raw/cyber_risk_dataset_v2_enriched.csv")
BATCH_SIZE  = 50
SLEEP_BETWEEN_BATCHES = 1.5   # secondes — évite le rate limiting
MODEL      = "claude-haiku-4-5-20251001"
MAX_TOKENS = 220

SYSTEM_PROMPT = (
    "Tu es un expert GRC cyber spécialisé dans le secteur de l'assurance français. "
    "Tu génères des descriptions courtes, réalistes et variées de scénarios de risques cyber, "
    "rédigées dans un style professionnel orienté assurance (EBIOS RM, ISO 27005, ACPR). "
    "Réponds UNIQUEMENT avec la description, sans introduction, sans titre, sans liste. "
    "Maximum 3 phrases. En français uniquement."
)


def build_prompt(row: pd.Series) -> str:
    return (
        "Génère une description concise et réaliste pour ce scénario de risque cyber :\n\n"
        f"- Type de menace        : {row['threat_type']}\n"
        f"- Actif ciblé           : {row['asset_type']}\n"
        f"- Criticité de l'actif  : {row['asset_criticality']}\n"
        f"- Secteur d'activité    : {row['industry_sector']}\n"
        f"- Profil de l'attaquant : {row['threat_actor_profile']}\n"
        f"- Contrôles de sécurité : {row['security_controls']}\n"
        f"- Écart de conformité   : {row['compliance_gap']}/5\n"
        f"- Niveau de risque      : {row['risk_level']}\n"
        f"- Période               : {row['time_of_year']}\n"
        f"- Coût de remédiation   : {row['remediation_cost_estimate']}\n\n"
        "Description GRC (2-3 phrases, style professionnel assurance, en français) :"
    )


def enrich_batch(client, batch: pd.DataFrame) -> list[str]:
    """Envoie chaque ligne du lot à Claude et retourne les descriptions générées."""
    import anthropic  # local import to fail early if missing

    descriptions = []
    for _, row in batch.iterrows():
        try:
            message = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(row)}],
            )
            descriptions.append(message.content[0].text.strip())
        except anthropic.RateLimitError:
            print("  ⏳ Rate limit atteint — pause 30 s...")
            time.sleep(30)
            # Retry once
            try:
                message = client.messages.create(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": build_prompt(row)}],
                )
                descriptions.append(message.content[0].text.strip())
            except Exception as e:
                print(f"  ⚠️  Échec définitif risk_id {row['risk_id']}: {e}")
                descriptions.append(row["description"])
        except Exception as e:
            print(f"  ⚠️  Erreur risk_id {row['risk_id']}: {e}")
            descriptions.append(row["description"])   # garde la description originale
    return descriptions


def save_checkpoint(df: pd.DataFrame, descriptions: list[str], n_done: int) -> None:
    df_out = df.copy()
    df_out.loc[: n_done - 1, "description"] = descriptions
    df_out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"  💾 Checkpoint : {n_done}/{len(df)} descriptions sauvegardées → {OUTPUT_PATH}")


def main() -> None:
    # ── Vérifications ──────────────────────────────────────────────────────────
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "❌  ANTHROPIC_API_KEY introuvable.\n"
            "    Définis-la avec : export ANTHROPIC_API_KEY='sk-ant-...'\n"
            "    Puis relance   : python enrich_descriptions.py",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        import anthropic
    except ImportError:
        print("❌  Package 'anthropic' manquant. Lance : pip install anthropic", file=sys.stderr)
        sys.exit(1)

    # ── Si un checkpoint existe, reprendre là où on s'est arrêté ───────────────
    if OUTPUT_PATH.exists():
        df = pd.read_csv(OUTPUT_PATH)
        # Compter combien de descriptions ont déjà été enrichies
        # (les descriptions enrichies sont plus longues que les templates)
        original_df = pd.read_csv(DATA_PATH)
        enriched_descriptions = df["description"].tolist()
        n_already_done = sum(
            1 for orig, enr in zip(original_df["description"], enriched_descriptions)
            if orig != enr
        )
        print(f"♻️   Reprise depuis le checkpoint : {n_already_done} descriptions déjà enrichies.")
        start_idx = n_already_done
    else:
        if not DATA_PATH.exists():
            print(f"❌  Dataset introuvable : {DATA_PATH}", file=sys.stderr)
            sys.exit(1)
        df = pd.read_csv(DATA_PATH)
        enriched_descriptions = df["description"].tolist()
        start_idx = 0

    total = len(df)
    remaining = total - start_idx

    if remaining == 0:
        print("✅  Toutes les descriptions sont déjà enrichies.")
        return

    client    = anthropic.Anthropic(api_key=api_key)
    n_batches = (remaining + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\n{'─' * 60}")
    print(f"  Enrichissement des descriptions")
    print(f"{'─' * 60}")
    print(f"  Modèle       : {MODEL}")
    print(f"  Total lignes : {total}")
    print(f"  À enrichir   : {remaining}")
    print(f"  Lots         : {n_batches} × {BATCH_SIZE} lignes")
    print(f"  Coût estimé  : ~${remaining * 0.00028:.2f} USD")
    print(f"{'─' * 60}\n")

    for batch_i in range(n_batches):
        start = start_idx + batch_i * BATCH_SIZE
        end   = min(start + BATCH_SIZE, total)
        batch = df.iloc[start:end]

        print(f"Lot {batch_i + 1}/{n_batches} — lignes {start + 1}–{end}...")
        batch_descriptions = enrich_batch(client, batch)

        enriched_descriptions[start:end] = batch_descriptions

        # Checkpoint toutes les 10 batchs
        if (batch_i + 1) % 10 == 0:
            save_checkpoint(df, enriched_descriptions, end)

        if batch_i < n_batches - 1:
            time.sleep(SLEEP_BETWEEN_BATCHES)

    # ── Sauvegarde finale ──────────────────────────────────────────────────────
    df["description"] = enriched_descriptions
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"\n✅  Enrichissement terminé.")
    print(f"    Fichier de sortie : {OUTPUT_PATH}")
    print(f"    Total enrichi     : {total} descriptions")


if __name__ == "__main__":
    main()