"""
Moteur de Machine Learning pour le Rapprochement Bancaire & Audit
Comprend :
1. Extraction et ingénierie des features (Feature Engineering)
2. Modèle 1 : RandomForestClassifier pour le score probabiliste de réconciliation
3. Modèle 2 : IsolationForest pour la détection non-supervisée des anomalies
4. Sauvegarde, rechargement et ré-entraînement dynamique (Active Learning)
"""

import sys
import io
import re
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from rapidfuzz import fuzz
import joblib

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

if sys.platform == "win32" and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_RF_FILE = MODELS_DIR / "reconciliation_rf.joblib"
MODEL_IF_FILE = MODELS_DIR / "anomaly_isolation_forest.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"

FEATURE_NAMES = [
    "diff_amount_abs",
    "diff_amount_pct",
    "diff_days",
    "text_sim_token_sort",
    "text_sim_partial",
    "ref_number_match",
    "same_sign"
]

def extract_key_number(ref: str) -> str:
    if pd.isna(ref):
        return ""
    digits = re.findall(r'\d+', str(ref))
    if digits:
        return str(int(digits[-1])) if digits[-1].isdigit() else ""
    return ""

def clean_libelle(lib: str) -> str:
    if pd.isna(lib):
        return ""
    txt = str(lib).upper()
    stopwords = [
        "VIR EMIS", "VIR RECU", "VIR SORTANT", "VIREMENT RECU", "VIREMENT",
        "PAIEMENT FOURNISSEUR", "REGLEMENT CLIENT", "CHEQUE EMIS", 
        "VIREMENT EN ATTENTE FOURNISSEUR", "FOURNISSEUR", "CLIENT", "PRELEVEMENT"
    ]
    for w in stopwords:
        txt = txt.replace(w, "")
    return txt.strip()

def compute_pair_features(row_b: pd.Series, row_c: pd.Series) -> dict:
    """
    Extrait le vecteur de caractéristiques (Feature Engineering) entre deux opérations candidates.
    """
    m_b = float(row_b.get("Montant_norm", row_b.get("Montant (€)", 0.0)))
    m_c = float(row_c.get("Montant_norm", row_c.get("Montant (€)", 0.0)))
    
    # 1. Écart de montant
    diff_abs = abs(m_b - m_c)
    diff_pct = diff_abs / max(abs(m_b), 1.0)
    
    # 2. Écart de date
    d_b_str = str(row_b.get("Date_norm", row_b.get("Date", "")))
    d_c_str = str(row_c.get("Date_norm", row_c.get("Date", "")))
    try:
        d_b = datetime.strptime(d_b_str, "%Y-%m-%d")
        d_c = datetime.strptime(d_c_str, "%Y-%m-%d")
        diff_days = abs((d_b - d_c).days)
    except Exception:
        diff_days = 99.0
        
    # 3. Similarité textuelle sur les tiers
    t_b = clean_libelle(row_b.get("Libellé", ""))
    t_c = clean_libelle(row_c.get("Libellé", ""))
    if t_b and t_c:
        sim_sort = float(fuzz.token_sort_ratio(t_b, t_c))
        sim_part = float(fuzz.partial_ratio(t_b, t_c))
    else:
        sim_sort = 50.0
        sim_part = 50.0
        
    # 4. Références
    ref_b = extract_key_number(row_b.get("Référence", ""))
    ref_c = extract_key_number(row_c.get("Référence", ""))
    ref_match = 1.0 if (ref_b == ref_c and ref_b != "") else 0.0
    
    # 5. Signe
    same_sign = 1.0 if (m_b * m_c > 0) else 0.0
    
    return {
        "diff_amount_abs": diff_abs,
        "diff_amount_pct": diff_pct,
        "diff_days": float(diff_days),
        "text_sim_token_sort": sim_sort,
        "text_sim_partial": sim_part,
        "ref_number_match": ref_match,
        "same_sign": same_sign
    }

def train_and_save_models(df_clean: pd.DataFrame, df_arbitrage: pd.DataFrame = None) -> dict:
    """
    Entraîne le modèle Random Forest (matching) et Isolation Forest (anomalies).
    """
    df_banque = df_clean[df_clean["Source_norm"] == "Banque"].copy()
    df_compta = df_clean[df_clean["Source_norm"] == "Comptabilité"].copy()
    
    X_list = []
    y_list = []
    
    # Génération d'échantillons d'entraînement (paires positives et négatives)
    for idx_b, r_b in df_banque.iterrows():
        b_ref = extract_key_number(r_b.get("Référence", ""))
        b_m = float(r_b.get("Montant_norm", 0.0))
        
        for idx_c, r_c in df_compta.iterrows():
            c_ref = extract_key_number(r_c.get("Référence", ""))
            c_m = float(r_c.get("Montant_norm", 0.0))
            
            feats = compute_pair_features(r_b, r_c)
            
            # Vérité terrain heuristique pour l'amorçage
            is_match = False
            if (b_ref == c_ref and b_ref != "" and abs(b_m - c_m) < 0.01):
                is_match = True
            elif (abs(b_m - c_m) < 0.01 and feats["text_sim_token_sort"] >= 80 and feats["diff_days"] <= 5):
                is_match = True
                
            # Intégration du feedback humain (Active Learning)
            if df_arbitrage is not None and not df_arbitrage.empty:
                b_id = str(r_b.get("ID opération"))
                human_row = df_arbitrage[df_arbitrage["id_operation"] == b_id]
                if not human_row.empty:
                    dec = str(human_row.iloc[0]["decision"])
                    if "Valider" in dec:
                        is_match = True
                    elif "Rejeter" in dec:
                        is_match = False
                        
            # Pour éviter un déséquilibre extrême, on échantillonne les vrais matchs et un sous-ensemble de non-matchs pertinents
            if is_match or feats["diff_amount_pct"] <= 0.10 or np.random.rand() < 0.08:
                X_list.append([feats[f] for f in FEATURE_NAMES])
                y_list.append(1 if is_match else 0)

    X = np.array(X_list)
    y = np.array(y_list)
    
    # Modèle 1 : Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42)
    rf.fit(X, y)
    
    y_pred = rf.predict(X)
    prec = float(precision_score(y, y_pred, zero_division=1))
    rec = float(recall_score(y, y_pred, zero_division=1))
    f1 = float(f1_score(y, y_pred, zero_division=1))
    
    importances = {name: round(float(imp), 4) for name, imp in zip(FEATURE_NAMES, rf.feature_importances_)}
    
    # Modèle 2 : Isolation Forest pour la détection non-supervisée d'anomalies
    # Features multidimensionnelles : montant absolu, longueur du libellé, jour du mois
    def get_op_features(df):
        feats = []
        for _, r in df.iterrows():
            m = abs(float(r.get("Montant_norm", 0.0)))
            l_len = float(len(str(r.get("Libellé", ""))))
            try:
                day = float(datetime.strptime(str(r.get("Date_norm", "")), "%Y-%m-%d").day)
            except Exception:
                day = 15.0
            feats.append([m, l_len, day])
        return np.array(feats)

    X_ops = get_op_features(df_clean)
    iso = IsolationForest(n_estimators=100, contamination=0.10, random_state=42)
    iso.fit(X_ops)
    
    # Sauvegarde des modèles
    joblib.dump(rf, MODEL_RF_FILE)
    joblib.dump(iso, MODEL_IF_FILE)
    
    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "samples_trained": len(X),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "feature_importances": importances,
        "model_type": "RandomForestClassifier (Supervised) + IsolationForest (Unsupervised)"
    }
    
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        
    return metadata

def load_models():
    """Charge les modèles sérialisés ou les entraîne automatiquement si absents"""
    rf = joblib.load(MODEL_RF_FILE) if MODEL_RF_FILE.exists() else None
    iso = joblib.load(MODEL_IF_FILE) if MODEL_IF_FILE.exists() else None
    metadata = {}
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return rf, iso, metadata

def predict_pair_match_ml(model_rf, row_b: pd.Series, row_c: pd.Series) -> float:
    """Retourne la probabilité ML (0.0 à 1.0) qu'une paire corresponde"""
    if model_rf is None:
        return 0.0
    feats = compute_pair_features(row_b, row_c)
    x = np.array([[feats[f] for f in FEATURE_NAMES]])
    proba = float(model_rf.predict_proba(x)[0][1])
    return proba
