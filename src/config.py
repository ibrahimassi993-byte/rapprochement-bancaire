import os
from pathlib import Path

# Chemins de base du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "01_raw"
PASSPORT_DIR = DATA_DIR / "02_passport"
CLEANED_DIR = DATA_DIR / "03_cleaned"
RECONCILED_DIR = DATA_DIR / "04_reconciled"
ANOMALIES_DIR = DATA_DIR / "05_anomalies"
VALIDATED_DIR = DATA_DIR / "06_validated"
REPORTING_DIR = DATA_DIR / "07_reporting"

# Seuils de rapprochement (Phase 1)
THRESHOLD_AUTO_MATCH = 85.0   # Score >= 85% : rapprochement validé automatiquement
THRESHOLD_REVIEW_MATCH = 60.0 # 60% <= Score < 85% : nécessite vérification humaine
                              # Score < 60% : Rejet / Non-matché

# Tolérances numériques (optionnelles)
AMOUNT_TOLERANCE_PCT = 0.01   # Tolérance de 1% d'écart sur les montants
DATE_TOLERANCE_DAYS = 5       # Écart max de 5 jours entre dates liées
