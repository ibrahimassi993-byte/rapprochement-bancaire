"""
Module Pipeline Unifié : Nettoyage, Rapprochement & Détection d'Anomalies
Conçu pour fonctionner de manière dynamique sur n'importe quel fichier CSV importé.
"""

import re
from datetime import datetime
import pandas as pd
import numpy as np
from rapidfuzz import fuzz
from ml_engine import load_models, predict_pair_match_ml, train_and_save_models, compute_pair_features

# Colonnes attendues obligatoires
EXPECTED_COLUMNS = [
    "Source", "ID opération", "Date", "Libellé", 
    "Référence", "Montant (€)", "Type opération", "Compte bancaire"
]

def load_and_validate_csv(file_buffer) -> tuple[pd.DataFrame | None, str | None]:
    """
    Charge et valide un fichier CSV importé :
    - Détecte l'encodage (utf-8, utf-8-sig, latin-1, cp1252)
    - Détecte le séparateur (, ou ;)
    - Vérifie la présence des colonnes requises
    - Vérifie la présence des sources 'Banque' et 'Comptabilité'
    """
    df = None
    encodings = ["utf-8-sig", "utf-8", "latin-1", "cp1252"]
    
    # Lecture des premiers octets pour détecter l'encodage et le séparateur
    raw_bytes = file_buffer.read()
    file_buffer.seek(0)
    
    for enc in encodings:
        try:
            content = raw_bytes.decode(enc)
            # Détection du séparateur sur la première ligne
            first_line = content.splitlines()[0] if content.splitlines() else ""
            sep = ";" if ";" in first_line else ","
            
            import io
            df = pd.read_csv(io.StringIO(content), sep=sep)
            break
        except Exception:
            continue
            
    if df is None:
        return None, "Impossible de lire le fichier. Veuillez vérifier qu'il s'agit d'un fichier CSV valide avec encodage UTF-8 ou Latin-1."

    # Normalisation souple des noms de colonnes pour tolérer légères variantes sans écraser les doublons
    col_mapping = {}
    for col in df.columns:
        c_clean = str(col).strip()
        c_upper = c_clean.upper()
        if c_clean in EXPECTED_COLUMNS:
            continue
        if c_upper == "SOURCE":
            col_mapping[col] = "Source"
        elif c_upper in ["ID OPERATION", "ID OPÉRATION", "ID_OPERATION", "ID_OPÉRATION", "ID"]:
            col_mapping[col] = "ID opération"
        elif c_upper in ["DATE", "DATE_TRANSACTION", "DATE TRANSACTION"]:
            col_mapping[col] = "Date"
        elif c_upper in ["LIBELLE", "LIBELLÉ", "DESCRIPTION", "MOTIF"]:
            col_mapping[col] = "Libellé"
        elif c_upper in ["REFERENCE", "RÉFÉRENCE", "REF", "RÉF"]:
            col_mapping[col] = "Référence"
        elif c_upper in ["MONTANT", "MONTANT (€)", "MONTANT (EUR)", "MONTANT_EUR", "MONTANT TTC", "MONTANT HT"]:
            col_mapping[col] = "Montant (€)"
        elif c_upper in ["TYPE OPERATION", "TYPE OPÉRATION", "TYPE_OPERATION", "TYPE_OPÉRATION", "TYPE"]:
            col_mapping[col] = "Type opération"
        elif c_upper in ["COMPTE BANCAIRE", "COMPTE_BANCAIRE", "COMPTE"]:
            col_mapping[col] = "Compte bancaire"
            
    df = df.rename(columns=col_mapping)
    
    # Vérification des colonnes obligatoires
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        return None, f"Colonnes obligatoires manquantes dans le CSV : {', '.join(missing_cols)}."
        
    # Vérification des sources
    sources = df["Source"].dropna().astype(str).str.strip().str.upper().unique()
    has_banque = any("BANQUE" in s for s in sources)
    has_compta = any("COMPTA" in s for s in sources)
    
    if not (has_banque and has_compta):
        return None, "Le fichier doit contenir à la fois des opérations 'Banque' et des écritures 'Comptabilité' dans la colonne 'Source'."

    return df, None


def clean_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Étape 1 — Nettoyage des données selon le Data Passport :
    - Conserve les colonnes originales
    - Normalise les dates (YYYY-MM-DD)
    - Normalise les montants en float
    - Nettoie les textes
    - Identifie les références manquantes et les doublons
    """
    df = df_raw.copy()
    
    # 1. Normalisation de la Source ('Banque' / 'Comptabilité')
    df["Source_norm"] = df["Source"].apply(
        lambda s: "Banque" if "BANQ" in str(s).upper() else ("Comptabilité" if "COMPT" in str(s).upper() else str(s).strip())
    )
    
    # 2. Normalisation des montants
    def parse_amount(val):
        if pd.isna(val):
            return 0.0
        s = str(val).replace("€", "").replace("EUR", "").replace(" ", "").replace("\xa0", "").strip()
        # Remplacement de la virgule décimale par un point si besoin
        if "," in s and "." not in s:
            s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return 0.0

    df["Montant_norm"] = df["Montant (€)"].apply(parse_amount)
    
    # 3. Normalisation des dates (YYYY-MM-DD)
    def parse_date(val):
        if pd.isna(val):
            return datetime.now().strftime("%Y-%m-%d")
        s = str(val).strip()
        # Essai de formats courants
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return s

    df["Date_norm"] = df["Date"].apply(parse_date)
    
    # 4. Textes nettoyés
    df["Libellé_norm"] = df["Libellé"].fillna("").astype(str).str.strip().str.upper()
    df["Référence_norm"] = df["Référence"].fillna("").astype(str).str.strip().str.upper()
    df["Type_norm"] = df["Type opération"].fillna("AUTRE").astype(str).str.strip().str.upper()
    
    # 5. Détection des métadonnées
    df["Reference_absente"] = df["Référence"].isna() | (df["Référence"].astype(str).str.strip() == "")
    
    # Doublons stricts potentiels (même source, date, montant et libellé)
    df["Doublon_potentiel"] = df.duplicated(subset=["Source_norm", "Date_norm", "Montant_norm", "Libellé_norm"], keep=False)
    
    return df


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


def reconcile_dataset(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Étape 2 — Rapprochement bancaire multicritère & Machine Learning :
    - Sépare Banque et Comptabilité
    - Compare montants, dates, tiers (RapidFuzz), et références
    - Calcule la probabilité de correspondance via Random Forest (ML)
    - Évite les doubles rapprochements
    - Segmente en MATCH_AUTOMATIQUE, A_VERIFIER, SUSPENS_BANQUE, SUSPENS_COMPTA
    """
    df_banque = df_clean[df_clean["Source_norm"] == "Banque"].copy()
    df_compta = df_clean[df_clean["Source_norm"] == "Comptabilité"].copy()
    
    # Chargement du modèle Random Forest
    rf_model, _, _ = load_models()
    if rf_model is None:
        try:
            train_and_save_models(df_clean)
            rf_model, _, _ = load_models()
        except Exception:
            pass

    matched_compta_indices = set()
    results = []
    
    for idx_b, row_b in df_banque.iterrows():
        b_id = str(row_b["ID opération"])
        b_date_str = str(row_b["Date_norm"])
        try:
            b_date = datetime.strptime(b_date_str, "%Y-%m-%d")
        except ValueError:
            b_date = datetime.now()
            
        b_montant = float(row_b["Montant_norm"])
        b_lib = str(row_b["Libellé"])
        b_tier = clean_libelle(b_lib)
        b_ref_num = extract_key_number(row_b["Référence"])
        
        best_candidate = None
        best_score = -1.0
        best_ml_score = 0.0
        best_idx_c = None
        best_details = {"delta_days": None, "diff_montant": None, "text_score": 0.0, "ref_match": False}
        
        for idx_c, row_c in df_compta.iterrows():
            if idx_c in matched_compta_indices:
                continue
            
            c_date_str = str(row_c["Date_norm"])
            try:
                c_date = datetime.strptime(c_date_str, "%Y-%m-%d")
            except ValueError:
                c_date = datetime.now()
                
            c_montant = float(row_c["Montant_norm"])
            c_lib = str(row_c["Libellé"])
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
                continue
                
            # Critère 2 : Tiers
            if b_tier and c_tier:
                text_score = float(fuzz.token_sort_ratio(b_tier, c_tier))
            else:
                text_score = 50.0
                
            # Critère 3 : Référence
            ref_match = (b_ref_num == c_ref_num) and (b_ref_num != "")
            
            # Critère 4 : Date
            delta_days = abs((b_date - c_date).days)
            if delta_days <= 2:
                date_score = 100.0
            elif delta_days <= 5:
                date_score = 80.0
            elif delta_days <= 10:
                date_score = 60.0
            else:
                date_score = 30.0
                
            score = (
                0.40 * montant_score + 
                0.35 * text_score + 
                0.15 * date_score + 
                0.10 * (100.0 if ref_match else 0.0)
            )
            score = min(100.0, score)
            
            # Score probabiliste Machine Learning
            ml_prob = predict_pair_match_ml(rf_model, row_b, row_c) if rf_model is not None else (score / 100.0)
            
            if score > best_score:
                best_score = score
                best_ml_score = ml_prob
                best_candidate = row_c
                best_idx_c = idx_c
                best_details = {
                    "delta_days": delta_days,
                    "diff_montant": round(diff_montant, 2),
                    "text_score": round(text_score, 1),
                    "ref_match": ref_match
                }
                
        # Classification hybride (Règles métier + Machine Learning)
        if best_candidate is not None and (best_score >= 80.0 or best_ml_score >= 0.85):
            statut = "MATCH_AUTOMATIQUE"
            matched_compta_indices.add(best_idx_c)
        elif best_candidate is not None and (best_score >= 55.0 or best_ml_score >= 0.50):
            statut = "A_VERIFIER"
            matched_compta_indices.add(best_idx_c)
        else:
            statut = "SUSPENS_BANQUE"
            best_candidate = None
            best_score = 0.0
            best_ml_score = 0.0
            best_details = {"delta_days": None, "diff_montant": None, "text_score": 0.0, "ref_match": False}
            
        results.append({
            "id_banque": b_id,
            "date_banque": b_date_str,
            "libelle_banque": b_lib,
            "montant_banque": b_montant,
            "type_banque": row_b["Type opération"],
            "id_compta": str(best_candidate["ID opération"]) if best_candidate is not None else None,
            "date_compta": str(best_candidate["Date_norm"]) if best_candidate is not None else None,
            "libelle_compta": str(best_candidate["Libellé"]) if best_candidate is not None else None,
            "montant_compta": float(best_candidate["Montant_norm"]) if best_candidate is not None else None,
            "type_compta": str(best_candidate["Type opération"]) if best_candidate is not None else None,
            "score_confiance": round(best_score, 1),
            "score_ml": round(best_ml_score * 100, 1),
            "statut_rapprochement": statut,
            "ecart_jours": best_details["delta_days"],
            "ecart_montant": best_details["diff_montant"]
        })
        
    # Opérations comptables non rapprochées
    for idx_c, row_c in df_compta.iterrows():
        if idx_c not in matched_compta_indices:
            results.append({
                "id_banque": None,
                "date_banque": None,
                "libelle_banque": None,
                "montant_banque": None,
                "type_banque": None,
                "id_compta": str(row_c["ID opération"]),
                "date_compta": str(row_c["Date_norm"]),
                "libelle_compta": str(row_c["Libellé"]),
                "montant_compta": float(row_c["Montant_norm"]),
                "type_compta": str(row_c["Type opération"]),
                "score_confiance": 0.0,
                "score_ml": 0.0,
                "statut_rapprochement": "SUSPENS_COMPTA",
                "ecart_jours": None,
                "ecart_montant": None
            })
            
    return pd.DataFrame(results)


def detect_anomalies_dataset(df_clean: pd.DataFrame, df_rec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Étape 3 — Détection des anomalies :
    - Incohérences de signes (Débit/Crédit)
    - Suspens bancaires et comptables
    - Références manquantes
    - Libellés imprécis
    - Outliers statistiques IQR
    - Enrichit le DataFrame de rapprochement
    """
    anomalies = []
    
    # 1. Calcul dynamique du seuil Outlier IQR
    montants_abs = df_clean["Montant_norm"].abs()
    q1 = montants_abs.quantile(0.25)
    q3 = montants_abs.quantile(0.75)
    iqr = q3 - q1
    seuil_outlier = round(q3 + 1.5 * iqr, 2) if iqr > 0 else 5000.0
    
    # 2. Analyse des suspens
    for _, row in df_rec.iterrows():
        statut = row["statut_rapprochement"]
        if statut == "SUSPENS_BANQUE":
            t_bq = str(row["type_banque"]).upper()
            m_bq = float(row["montant_banque"]) if pd.notna(row["montant_banque"]) else 0.0
            
            if "FRAIS" in t_bq:
                desc = f"Frais bancaires ({m_bq:.2f} €) non saisis en comptabilité"
                action = "Enregistrer la charge en compte 627 (Frais bancaires)"
                sev = "MOYENNE"
            elif "PRELEVEMENT" in t_bq:
                desc = f"Prélèvement automatique ({m_bq:.2f} €) sans justification comptable"
                action = "Identifier le créancier et réclamer la facture"
                sev = "HAUTE"
            elif "VIREMENT" in t_bq and m_bq > 0:
                desc = f"Virement reçu ({m_bq:.2f} €) non lettré sur un compte client"
                action = "Identifier le client émetteur et lettrer le compte"
                sev = "HAUTE"
            elif "INTERET" in t_bq:
                desc = f"Intérêts créditeurs ({m_bq:.2f} €) non enregistrés"
                action = "Enregistrer le produit financier en compte 76"
                sev = "FAIBLE"
            else:
                desc = f"Opération bancaire en suspens : {row['libelle_banque']}"
                action = "Analyser et régulariser en comptabilité"
                sev = "MOYENNE"
                
            anomalies.append({
                "id_operation": row["id_banque"],
                "source": "Banque",
                "date": row["date_banque"],
                "libelle": row["libelle_banque"],
                "montant": m_bq,
                "type_anomalie": "SUSPENS_BANQUE",
                "severite": sev,
                "description": desc,
                "action_recommandee": action
            })
            
        elif statut == "SUSPENS_COMPTA":
            t_cp = str(row["type_compta"]).upper()
            m_cp = float(row["montant_compta"]) if pd.notna(row["montant_compta"]) else 0.0
            
            if "CHEQUE" in t_cp:
                desc = f"Chèque émis ({m_cp:.2f} €) non encore débité par la banque"
                action = "Surveiller le délai de validité (1 an et 8 jours)"
                sev = "MOYENNE"
            elif "ATTENTE" in t_cp or "VIREMENT" in t_cp:
                desc = f"Virement en attente ({m_cp:.2f} €) non exécuté sur le compte"
                action = "Vérifier la bonne transmission de l'ordre bancaire"
                sev = "HAUTE"
            else:
                desc = f"Écriture comptable sans débit bancaire : {row['libelle_compta']}"
                action = "Vérifier l'état du paiement"
                sev = "MOYENNE"
                
            anomalies.append({
                "id_operation": row["id_compta"],
                "source": "Comptabilité",
                "date": row["date_compta"],
                "libelle": row["libelle_compta"],
                "montant": m_cp,
                "type_anomalie": "SUSPENS_COMPTA",
                "severite": sev,
                "description": desc,
                "action_recommandee": action
            })

        elif statut == "A_VERIFIER":
            anomalies.append({
                "id_operation": f"{row['id_banque']}/{row['id_compta']}",
                "source": "Banque & Compta",
                "date": row["date_banque"],
                "libelle": f"{row['libelle_banque']} ➔ {row['libelle_compta']}",
                "montant": row["montant_banque"],
                "type_anomalie": "MATCH_INCERTAIN",
                "severite": "HAUTE",
                "description": f"Correspondance ambiguë (score: {row['score_confiance']}%) - validation humaine requise",
                "action_recommandee": "Arbitrage humain obligatoire avant validation"
            })

    # 3. Analyse des règles d'audit sur df_clean
    for _, row in df_clean.iterrows():
        source = row["Source_norm"]
        op_id = str(row["ID opération"])
        montant = float(row["Montant_norm"])
        type_op = str(row["Type opération"]).upper()
        libelle = str(row["Libellé"])
        ref_absente = bool(row.get("Reference_absente", False))
        
        # Incohérence de signe
        if ("ENCAISSEMENT" in type_op or "VIREMENT_RECU" in type_op or "INTERET" in type_op) and montant < 0:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date_norm"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "INCOHERENCE_SIGNE",
                "severite": "CRITIQUE",
                "description": f"Opération '{type_op}' avec un montant négatif ({montant:.2f} €)",
                "action_recommandee": "Inversion débit/crédit : vérifier si avoir ou erreur de saisie"
            })
            
        if ("PAIEMENT" in type_op or "FRAIS" in type_op or "PRELEVEMENT" in type_op or "CHEQUE" in type_op) and montant > 0:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date_norm"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "INCOHERENCE_SIGNE",
                "severite": "CRITIQUE",
                "description": f"Dépense '{type_op}' avec un montant positif (+{montant:.2f} €)",
                "action_recommandee": "Vérifier le sens de l'écriture ou s'il s'agit d'un remboursement"
            })
            
        # Référence manquante
        if ref_absente:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date_norm"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "REFERENCE_MANQUANTE",
                "severite": "MOYENNE",
                "description": f"Absence de numéro de facture / référence pour {libelle}",
                "action_recommandee": "Joindre la pièce justificative correspondante"
            })
            
        # Libellé imprécis
        if "VIR SORTANT" in libelle.upper():
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date_norm"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "LIBELLE_IMPRECIS",
                "severite": "MOYENNE",
                "description": f"Libellé générique '{libelle}' sans bénéficiaire précisé",
                "action_recommandee": "Consulter l'avis d'opéré bancaire pour identifier le tiers"
            })
            
        # Outlier statistique
        if abs(montant) > seuil_outlier:
            anomalies.append({
                "id_operation": op_id,
                "source": source,
                "date": row["Date_norm"],
                "libelle": libelle,
                "montant": montant,
                "type_anomalie": "MONTANT_ATYPIQUE",
                "severite": "INFO",
                "description": f"Montant élevé ({abs(montant):.2f} €) dépassant le seuil d'alerte ({seuil_outlier:.2f} €)",
                "action_recommandee": "Contrôle hiérarchique systématique pour les montants majeurs"
            })
            
        # Outlier multidimensionnel Machine Learning (Isolation Forest)
        _, iso_model, _ = load_models()
        if iso_model is not None:
            try:
                day = float(datetime.strptime(str(row["Date_norm"]), "%Y-%m-%d").day)
            except Exception:
                day = 15.0
            x_op = np.array([[abs(montant), float(len(libelle)), day]])
            if iso_model.predict(x_op)[0] == -1 and abs(montant) <= seuil_outlier:
                anomalies.append({
                    "id_operation": op_id,
                    "source": source,
                    "date": row["Date_norm"],
                    "libelle": libelle,
                    "montant": montant,
                    "type_anomalie": "OUTLIER_ISOLATION_FOREST",
                    "severite": "INFO",
                    "description": "Détecté par le modèle IA Isolation Forest (combinaison montant/date/libellé atypique)",
                    "action_recommandee": "Contrôle de cohérence par l'auditeur"
                })

    df_anom = pd.DataFrame(anomalies) if anomalies else pd.DataFrame(columns=[
        "id_operation", "source", "date", "libelle", "montant", 
        "type_anomalie", "severite", "description", "action_recommandee"
    ])
    
    # Enrichissement de la table de réconciliation
    anom_map = {}
    for _, a in df_anom.iterrows():
        op_id = str(a["id_operation"])
        if op_id not in anom_map:
            anom_map[op_id] = []
        anom_map[op_id].append(f"[{a['severite']}] {a['type_anomalie']}")
        
    def get_anomalies_for_row(r):
        tags = []
        if pd.notna(r["id_banque"]) and str(r["id_banque"]) in anom_map:
            tags.extend(anom_map[str(r["id_banque"])])
        if pd.notna(r["id_compta"]) and str(r["id_compta"]) in anom_map:
            tags.extend(anom_map[str(r["id_compta"])])
        return " | ".join(tags) if tags else "AUCUNE"

    df_rec_enrichi = df_rec.copy()
    df_rec_enrichi["anomalies"] = df_rec_enrichi.apply(get_anomalies_for_row, axis=1)
    df_rec_enrichi["a_anomalie"] = df_rec_enrichi["anomalies"] != "AUCUNE"
    
    # Synthèse
    if not df_anom.empty:
        df_synth = df_anom.groupby(["severite", "type_anomalie"]).agg(
            nb_cas=("id_operation", "count"),
            montant_total=("montant", lambda s: round(s.abs().sum(), 2))
        ).reset_index()
    else:
        df_synth = pd.DataFrame(columns=["severite", "type_anomalie", "nb_cas", "montant_total"])
        
    return df_anom, df_synth, df_rec_enrichi
