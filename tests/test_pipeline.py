import sys
from pathlib import Path
import io

if sys.platform == "win32" and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline import load_and_validate_csv, clean_dataset, reconcile_dataset, detect_anomalies_dataset

def test_full_workflow():
    print("=== TEST 1 : Fichier existant (100 opérations avec point-virgule) ===")
    test_csv = PROJECT_ROOT / "data" / "03_cleaned" / "operations_nettoyees_csv.csv"
    with open(test_csv, "rb") as f:
        df, err = load_and_validate_csv(f)
        assert err is None, f"Erreur inattendue : {err}"
        assert len(df) == 100, f"Nombre de lignes incorrect : {len(df)}"
        print(f"Validation OK : {len(df)} lignes chargées sans erreur.")
        
        df_clean = clean_dataset(df)
        assert len(df_clean) == 100
        print("Nettoyage OK : 100 lignes normalisées.")
        
        df_rec = reconcile_dataset(df_clean)
        assert len(df_rec) == 60 # 40 paires + 10 orphelins BQ + 10 orphelins CPT
        print("Rapprochement OK : 40 paires, 10 suspens banque, 10 suspens compta.")
        
        df_anom, df_synth, df_rec_enr = detect_anomalies_dataset(df_clean, df_rec)
        assert len(df_anom) > 0
        print(f"Détection anomalies OK : {len(df_anom)} anomalies détectées.")

    print("\n=== TEST 2 : Fichier invalide (colonnes manquantes) ===")
    invalid_csv = b"Col1,Col2,Col3\n1,2,3\n"
    df_inv, err_inv = load_and_validate_csv(io.BytesIO(invalid_csv))
    assert df_inv is None
    assert "Colonnes obligatoires manquantes" in err_inv
    print(f"Détection erreur OK : '{err_inv}'")

    print("\n=== TEST 3 : Fichier valide avec séparateur VIRGULE et accents ===")
    valid_comma = (
        "Source,ID opération,Date,Libellé,Référence,Montant (€),Type opération,Compte bancaire\n"
        "Banque,B001,2026-09-01,VIR EMIS ACHAT MATÉRIEL,VIR-101,-500.00,PAIEMENT_FOURNISSEUR,BQ-01\n"
        "Comptabilité,C001,2026-09-01,Paiement matériel informatique,FAC-101,-500.00,PAIEMENT_FOURNISSEUR,BQ-01\n"
    ).encode("utf-8")
    
    df_comma, err_comma = load_and_validate_csv(io.BytesIO(valid_comma))
    assert err_comma is None
    assert len(df_comma) == 2
    df_c_clean = clean_dataset(df_comma)
    df_c_rec = reconcile_dataset(df_c_clean)
    assert len(df_c_rec) == 1
    assert df_c_rec.iloc[0]["statut_rapprochement"] == "MATCH_AUTOMATIQUE"
    print("Test virgule & accents OK : 1 paire parfaitement matchée !")

    print("\n✅ TOUS LES TESTS UNITAIRES ET D'INTÉGRATION SONT VALIDÉS AVEC SUCCÈS !")

if __name__ == "__main__":
    test_full_workflow()
