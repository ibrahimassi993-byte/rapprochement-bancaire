"""
Module de Rapprochement Automatique (Reconciliation) - Phase 1
Projet : Rapprochement Bancaire (Relevé Banque vs Grand Livre Comptabilité)

Effectue le rapprochement automatique multicritère :
- Concordance des montants
- Similarité textuelle sur le tiers (RapidFuzz)
- Proximité temporelle (délai d'encaissement / télétransmission)
- Correspondance des numéros de référence
"""

import sys
import io
import re
from datetime import datetime
from pathlib import Path
import pandas as pd
from rapidfuzz import fuzz

if sys.platform == "win32" and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from config import CLEANED_DIR, RECONCILED_DIR, THRESHOLD_AUTO_MATCH, THRESHOLD_REVIEW_MATCH

def extract_key_number(ref: str) -> str:
    """Extrait le numéro clé d'une référence (ex: VIR-00029 -> 29, FAC-26-0029 -> 29)"""
    if pd.isna(ref):
        return ""
    digits = re.findall(r'\d+', str(ref))
    if digits:
        return str(int(digits[-1])) if digits[-1].isdigit() else ""
    return ""

def clean_libelle(lib: str) -> str:
    """Isole le nom du tiers en supprimant les termes bancaires génériques"""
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

def run_reconciliation(
    input_file: Path = CLEANED_DIR / "operations_nettoyees_csv.csv",
    output_dir: Path = RECONCILED_DIR
) -> pd.DataFrame:
    """
    Exécute le rapprochement automatique sur le fichier des opérations nettoyées.
    """
    print("=" * 65)
    print("🚀 EXÉCUTION DU RAPPROCHEMENT BANCAIRE (PHASE 1)")
    print("=" * 65)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Chargement et séparation des sources
    df = pd.read_csv(input_file, sep=";")
    print(f"📥 Fichier chargé : {input_file.name} ({len(df)} opérations au total)")
    
    df_banque = df[df["Source"] == "Banque"].copy()
    df_compta = df[df["Source"] == "Comptabilité"].copy()
    print(f"   • Relevé bancaire   : {len(df_banque)} lignes")
    print(f"   • Grand livre compta : {len(df_compta)} lignes")
    
    matched_compta_indices = set()
    results = []
    
    # 2. Matching multicritère
    for idx_b, row_b in df_banque.iterrows():
        b_id = row_b["ID opération"]
        b_date = datetime.strptime(str(row_b["Date"]), "%Y-%m-%d")
        b_montant = float(row_b["Montant (€)"])
        b_lib = row_b["Libellé"]
        b_tier = clean_libelle(b_lib)
        b_ref_num = extract_key_number(row_b["Référence"])
        
        best_candidate = None
        best_score = -1.0
        best_idx_c = None
        best_details = {"delta_days": None, "diff_montant": None, "text_score": 0.0, "ref_match": False}
        
        for idx_c, row_c in df_compta.iterrows():
            if idx_c in matched_compta_indices:
                continue
            
            c_date = datetime.strptime(str(row_c["Date"]), "%Y-%m-%d")
            c_montant = float(row_c["Montant (€)"])
            c_lib = row_c["Libellé"]
            c_tier = clean_libelle(c_lib)
            c_ref_num = extract_key_number(row_c["Référence"])
            
            # Critère 1 : Montant
            diff_montant = abs(b_montant - c_montant)
            if diff_montant == 0:
                montant_score = 100.0
            elif abs(b_montant) > 0 and (diff_montant / abs(b_montant)) <= 0.01:
                montant_score = 85.0
            elif abs(b_montant) > 0 and (diff_montant / abs(b_montant)) <= 0.05:
                montant_score = 65.0
            else:
                montant_score = 0.0
                
            if montant_score == 0.0:
                continue # Montants incompatibles
                
            # Critère 2 : Tiers
            if b_tier and c_tier:
                text_score = float(fuzz.token_sort_ratio(b_tier, c_tier))
            else:
                text_score = 50.0 # Libellé générique
                
            # Critère 3 : Référence
            ref_match = (b_ref_num == c_ref_num) and (b_ref_num != "")
            
            # Critère 4 : Décalage de date
            delta_days = abs((b_date - c_date).days)
            if delta_days <= 2:
                date_score = 100.0
            elif delta_days <= 5:
                date_score = 80.0
            elif delta_days <= 10:
                date_score = 60.0
            else:
                date_score = 30.0
                
            # Score global pondéré
            score = (
                0.40 * montant_score + 
                0.35 * text_score + 
                0.15 * date_score + 
                0.10 * (100.0 if ref_match else 0.0)
            )
            score = min(100.0, score)
            
            if score > best_score:
                best_score = score
                best_candidate = row_c
                best_idx_c = idx_c
                best_details = {
                    "delta_days": delta_days,
                    "diff_montant": round(diff_montant, 2),
                    "text_score": round(text_score, 1),
                    "ref_match": ref_match
                }
                
        # Classification
        if best_candidate is not None and best_score >= 80.0:
            statut = "MATCH_AUTOMATIQUE"
            matched_compta_indices.add(best_idx_c)
        elif best_candidate is not None and best_score >= 55.0:
            statut = "A_VERIFIER"
            matched_compta_indices.add(best_idx_c)
        else:
            statut = "SUSPENS_BANQUE" # À régulariser en compta
            best_candidate = None
            best_score = 0.0
            best_details = {"delta_days": None, "diff_montant": None, "text_score": 0.0, "ref_match": False}
            
        results.append({
            "id_banque": b_id,
            "date_banque": str(row_b["Date"]),
            "libelle_banque": b_lib,
            "montant_banque": b_montant,
            "type_banque": row_b["Type opération"],
            "id_compta": best_candidate["ID opération"] if best_candidate is not None else None,
            "date_compta": str(best_candidate["Date"]) if best_candidate is not None else None,
            "libelle_compta": best_candidate["Libellé"] if best_candidate is not None else None,
            "montant_compta": best_candidate["Montant (€)"] if best_candidate is not None else None,
            "type_compta": best_candidate["Type opération"] if best_candidate is not None else None,
            "score_confiance": round(best_score, 1),
            "statut_rapprochement": statut,
            "ecart_jours": best_details["delta_days"],
            "ecart_montant": best_details["diff_montant"]
        })
        
    # 3. Traitement des opérations Compta orphelines (en suspens)
    for idx_c, row_c in df_compta.iterrows():
        if idx_c not in matched_compta_indices:
            results.append({
                "id_banque": None,
                "date_banque": None,
                "libelle_banque": None,
                "montant_banque": None,
                "type_banque": None,
                "id_compta": row_c["ID opération"],
                "date_compta": str(row_c["Date"]),
                "libelle_compta": row_c["Libellé"],
                "montant_compta": float(row_c["Montant (€)"]),
                "type_compta": row_c["Type opération"],
                "score_confiance": 0.0,
                "statut_rapprochement": "SUSPENS_COMPTA",
                "ecart_jours": None,
                "ecart_montant": None
            })
            
    df_reconciled = pd.DataFrame(results)
    
    # 4. Exports
    output_file = output_dir / "reconciliation_operations.csv"
    df_reconciled.to_csv(output_file, index=False, encoding="utf-8-sig")
    
    # 5. Synthèse & KPIs
    counts = df_reconciled["statut_rapprochement"].value_counts()
    print("\n📊 RÉSULTATS DU RAPPROCHEMENT :")
    print("-" * 50)
    for statut, cnt in counts.items():
        print(f"  • {statut:<22} : {cnt:>2} opérations")
    print("-" * 50)
    print(f"💾 Fichier complet généré : {output_file}")
    print("=" * 65)
    
    return df_reconciled

if __name__ == "__main__":
    run_reconciliation()
