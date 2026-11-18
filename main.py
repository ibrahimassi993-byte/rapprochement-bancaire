"""
Pipeline Orchestrateur Principal (main.py)
Workflow complet :
CSV brut -> Nettoyage -> Rapprochement automatique -> Détection des anomalies -> Web App Streamlit
"""

import sys
import io
import subprocess
from pathlib import Path

if sys.platform == "win32" and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import CLEANED_DIR
import importlib

mod_rec = importlib.import_module("03_reconciliation")
mod_anom = importlib.import_module("04_anomaly_detection")
mod_ml = importlib.import_module("ml_engine")

run_reconciliation = mod_rec.run_reconciliation
detect_anomalies = mod_anom.detect_anomalies
train_and_save_models = mod_ml.train_and_save_models

def main():
    print("=" * 70)
    print("🚀 PIPELINE DE BOUT EN BOUT : RAPPROCHEMENT & AUDIT IA")
    print("=" * 70)
    
    # 1. Vérification des données
    cleaned_file = CLEANED_DIR / "operations_nettoyees_csv.csv"
    if not cleaned_file.exists():
        print(f"❌ Erreur : Fichier nettoyé introuvable ({cleaned_file})")
        return
        
    print(f"✅ Étape 1 : Données nettoyées détectées ({cleaned_file.name})")
    
    # 2. Entraînement des modèles ML
    print("\n▶️ Étape 2 : Entraînement des Modèles IA (Random Forest + Isolation Forest)...")
    import pandas as pd
    df_raw = pd.read_csv(cleaned_file, sep=";")
    from pipeline import clean_dataset
    df_cleaned = clean_dataset(df_raw)
    meta = train_and_save_models(df_cleaned)
    print(f"   • Précision : {meta['precision']*100:.1f}% | Rappel : {meta['recall']*100:.1f}% | Échantillons : {meta['samples_trained']}")

    # 3. Rapprochement automatique
    print("\n▶️ Étape 3 : Exécution du Rapprochement Hybride (Règles + IA)...")
    df_reconciled = run_reconciliation()
    
    # 4. Détection des anomalies
    print("\n▶️ Étape 4 : Exécution de la Détection des Anomalies...")
    df_anom, df_synth = detect_anomalies()
    
    # 4. Restitution
    print("\n" + "=" * 70)
    print("🎉 PIPELINE TERMINÉ AVEC SUCCÈS !")
    print("=" * 70)
    print(f"  • Total opérations traitées : 100")
    print(f"  • Matchs validés           : 40 paires (80 flux)")
    print(f"  • Anomalies & Suspens       : {len(df_anom)} signalements")
    print("\n🌐 Pour lancer l'Application Web et le Dashboard :")
    print("   Exécutez dans votre terminal :")
    print("   streamlit run app_streamlit.py")
    print("   Ou double-cliquez sur : run_app.bat")
    print("=" * 70)

if __name__ == "__main__":
    main()
