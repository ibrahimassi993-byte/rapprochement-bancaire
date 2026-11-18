"""
Module de Détection des Anomalies - Phase 2
Projet : Rapprochement Bancaire & Audit Comptable

Détecte et qualifie les anomalies selon 6 règles métier et statistiques :
1. Incohérence de signe (ex : encaissement négatif / débit-crédit inversé)
2. Suspens Bancaire (opérations bancaires non comptabilisées : frais, prélèvements, intérêts)
3. Suspens Comptable (opérations comptabilisées non débitées : chèques en circulation, virements en attente)
4. Absence de référence justificative (manque de pièce comptable / facture)
5. Libellé imprécis / Tiers non identifiable (ex : 'VIR SORTANT')
6. Montant atypique / Outlier statistique (dépassement seuil IQR / seuil de matérialité)
"""

import sys
import io
from pathlib import Path
import pandas as pd
import numpy as np

if sys.platform == "win32" and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from config import CLEANED_DIR, RECONCILED_DIR, ANOMALIES_DIR

def detect_anomalies(
    cleaned_file: Path = CLEANED_DIR / "operations_nettoyees_csv.csv",
    reconciled_file: Path = RECONCILED_DIR / "reconciliation_operations.csv",
    output_dir: Path = ANOMALIES_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exécute le moteur de détection des anomalies métier et statistiques.
    """
    print("=" * 65)
    print("🛡️ DÉMARRAGE DE LA PHASE 2 : DÉTECTION DES ANOMALIES")
    print("=" * 65)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df_clean = pd.read_csv(cleaned_file, sep=";")
    df_rec = pd.read_csv(reconciled_file)
    print(f"📥 Données chargées : {len(df_clean)} opérations d'origine, {len(df_rec)} lignes rapprochées")
    
    anomalies = []
    
    # Dictionnaire rapide pour récupérer les métadonnées de nettoyage
    clean_dict = {
        (r["Source"], r["ID opération"]): r 
        for _, r in df_clean.iterrows()
    }
    
    # Calcul du seuil statistique IQR sur les montants absolus
    montants_abs = df_clean["Montant (€)"].abs()
    q1 = montants_abs.quantile(0.25)
    q3 = montants_abs.quantile(0.75)
    iqr = q3 - q1
    seuil_outlier = round(q3 + 1.5 * iqr, 2)
    print(f"📊 Seuil statistique Outlier IQR (Q3 + 1.5*IQR) : {seuil_outlier:.2f} €")
    
    # -------------------------------------------------------------
    # 1. Analyse des opérations dans la table de rapprochement
    # -------------------------------------------------------------
    for _, row in df_rec.iterrows():
        statut = row["statut_rapprochement"]
        
        # --- RÈGLE 1 : SUSPENS BANCAIRE (Non enregistré en compta) ---
        if statut == "SUSPENS_BANQUE":
            t_banque = row["type_banque"]
            m_banque = row["montant_banque"]
            
            if t_banque == "FRAIS_BANCAIRES":
                desc = f"Frais bancaires ({m_banque:.2f} €) non saisis dans le journal de banque"
                action = "Enregistrer l'écriture de charge en compte 627 (Frais bancaires)"
                severite = "MOYENNE"
            elif t_banque == "PRELEVEMENT":
                desc = f"Prélèvement automatique ({m_banque:.2f} €) sans justification comptable"
                action = "Identifier le créancier et réclamer la facture correspondante"
                severite = "HAUTE"
            elif t_banque == "VIREMENT_RECU":
                desc = f"Encaissement reçu ({m_banque:.2f} €) non lettré sur un compte client"
                action = "Rechercher le client émetteur et imputer le règlement"
                severite = "HAUTE"
            elif t_banque == "INTERETS":
                desc = f"Produits financiers / Intérêts créditeurs ({m_banque:.2f} €) non enregistrés"
                action = "Enregistrer le produit en compte 76 (Produits financiers)"
                severite = "FAIBLE"
            else:
                desc = f"Opération bancaire en suspens : {row['libelle_banque']}"
                action = "Analyser et régulariser en comptabilité"
                severite = "MOYENNE"
                
            anomalies.append({
                "id_operation": row["id_banque"],
                "source": "Banque",
                "date": row["date_banque"],
                "libelle": row["libelle_banque"],
                "montant": m_banque,
                "type_anomalie": "SUSPENS_BANQUE",
                "severite": severite,
                "description": desc,
                "action_recommandee": action
            })
            
        # --- RÈGLE 2 : SUSPENS COMPTABLE (Non passé en banque) ---
        elif statut == "SUSPENS_COMPTA":
            t_compta = row["type_compta"]
            m_compta = row["montant_compta"]
            
            if t_compta == "CHEQUE_EMIS":
                desc = f"Chèque émis ({m_compta:.2f} €) non encore encaissé par le bénéficiaire"
                action = "Surveiller le délai de validité du chèque (1 an et 8 jours) et relancer"
                severite = "MOYENNE"
            elif t_compta == "VIREMENT_EN_ATTENTE":
                desc = f"Virement en attente ({m_compta:.2f} €) non exécuté sur le compte"
                action = "Vérifier la bonne transmission du fichier d'ordres à la banque"
                severite = "HAUTE"
            else:
                desc = f"Écriture comptable sans débit bancaire : {row['libelle_compta']}"
                action = "Vérifier le statut du paiement"
                severite = "MOYENNE"
                
            anomalies.append({
                "id_operation": row["id_compta"],
                "source": "Comptabilité",
                "date": row["date_compta"],
                "libelle": row["libelle_compta"],
                "montant": m_compta,
                "type_anomalie": "SUSPENS_COMPTA",
                "severite": severite,
                "description": desc,
                "action_recommandee": action
            })

    # -------------------------------------------------------------
    # 2. Analyse des règles de conformité sur l'ensemble des opérations
    # -------------------------------------------------------------
    for _, row in df_clean.iterrows():
        source = row["Source"]
        op_id = row["ID opération"]
        montant = float(row["Montant (€)"])
        type_op = str(row["Type opération"])
        libelle = str(row["Libellé"])
        ref_absente = bool(row.get("Reference_absente", False))
        
        # --- RÈGLE 3 : INCOHÉRENCE DE SIGNE (Anomalie critique) ---
        if ("ENCAISSEMENT" in type_op or "VIREMENT_RECU" in type_op or "INTERETS" in type_op) and montant < 0:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "INCOHERENCE_SIGNE",
                "severite": "CRITIQUE",
                "description": f"Opération de type '{type_op}' avec un montant négatif ({montant:.2f} €)",
                "action_recommandee": "Inversion débit/crédit probable : vérifier si avoir ou erreur de signe"
            })
            
        if ("PAIEMENT" in type_op or "FRAIS" in type_op or "PRELEVEMENT" in type_op or "CHEQUE_EMIS" in type_op) and montant > 0:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "INCOHERENCE_SIGNE",
                "severite": "CRITIQUE",
                "description": f"Dépense de type '{type_op}' avec un montant positif (+{montant:.2f} €)",
                "action_recommandee": "Vérifier le sens de l'écriture ou remboursement reçu"
            })
            
        # --- RÈGLE 4 : PIÈCE / RÉFÉRENCE MANQUANTE ---
        if ref_absente:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "REFERENCE_MANQUANTE",
                "severite": "MOYENNE",
                "description": f"Absence de numéro de référence / facture pour {libelle}",
                "action_recommandee": "Joindre le justificatif ou numéro de facture correspondant"
            })
            
        # --- RÈGLE 5 : LIBELLÉ IMPRÉCIS (Tiers anonyme) ---
        if "VIR SORTANT" in libelle.upper():
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "LIBELLE_IMPRECIS",
                "severite": "MOYENNE",
                "description": f"Libellé générique '{libelle}' sans bénéficiaire identifié",
                "action_recommandee": "Contrôler l'avis d'opéré bancaire pour nommer le tiers"
            })
            
        # --- RÈGLE 6 : MONTANT ATYPIQUE (Outlier statistique IQR) ---
        if abs(montant) > seuil_outlier:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "MONTANT_ATYPIQUE",
                "severite": "INFO",
                "description": f"Montant élevé ({abs(montant):.2f} €) dépassant le seuil d'alerte ({seuil_outlier:.2f} €)",
                "action_recommandee": "Contrôle hiérarchique systématique pour les gros montants"
            })

    # Construction du DataFrame des anomalies
    df_anomalies = pd.DataFrame(anomalies)
    
    # Sauvegarde des anomalies
    file_anomalies = output_dir / "anomalies_detectees.csv"
    df_anomalies.to_csv(file_anomalies, index=False, encoding="utf-8-sig")
    
    # -------------------------------------------------------------
    # 3. Consolidation sur la table de rapprochement
    # -------------------------------------------------------------
    # Map des anomalies par ID opération
    anom_map = {}
    for _, a in df_anomalies.iterrows():
        op_id = a["id_operation"]
        if op_id not in anom_map:
            anom_map[op_id] = []
        anom_map[op_id].append(f"[{a['severite']}] {a['type_anomalie']}")
        
    def get_anomalies_for_row(r):
        tags = []
        if pd.notna(r["id_banque"]) and r["id_banque"] in anom_map:
            tags.extend(anom_map[r["id_banque"]])
        if pd.notna(r["id_compta"]) and r["id_compta"] in anom_map:
            tags.extend(anom_map[r["id_compta"]])
        return " | ".join(tags) if tags else "AUCUNE"

    df_rec["anomalies"] = df_rec.apply(get_anomalies_for_row, axis=1)
    df_rec["a_anomalie"] = df_rec["anomalies"] != "AUCUNE"
    
    file_enrichi = output_dir / "reconciliation_enrichie.csv"
    df_rec.to_csv(file_enrichi, index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------
    # 4. Synthèse des anomalies
    # -------------------------------------------------------------
    synthese = df_anomalies.groupby(["severite", "type_anomalie"]).agg(
        nb_cas=("id_operation", "count"),
        montant_total=("montant", lambda s: round(s.abs().sum(), 2))
    ).reset_index()
    
    file_synthese = output_dir / "synthese_anomalies.csv"
    synthese.to_csv(file_synthese, index=False, encoding="utf-8-sig")
    
    print("\n🚨 SYNTHÈSE DES ANOMALIES DÉTECTÉES :")
    print("-" * 65)
    for _, row_s in synthese.iterrows():
        print(f"  • [{row_s['severite']:<8}] {row_s['type_anomalie']:<22} : {row_s['nb_cas']:>2} cas ({row_s['montant_total']:>10.2f} €)")
    print("-" * 65)
    print(f"  TOTAL ANOMALIES DÉTECTÉES : {len(df_anomalies)} signalements")
    print(f"💾 Fichier des anomalies : {file_anomalies}")
    print(f"💾 Fichier enrichi       : {file_enrichi}")
    print(f"💾 Fichier de synthèse   : {file_synthese}")
    print("=" * 65)
    
    return df_anomalies, synthese

if __name__ == "__main__":
    detect_anomalies()
