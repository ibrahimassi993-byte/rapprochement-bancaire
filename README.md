# Projet de Rapprochement & Détection d'Anomalies (Data Pipeline)

## 📌 Présentation du Projet
Pipeline automatisé de bout en bout pour le rapprochement de données hétérogènes (*Record Linkage / Fuzzy Matching*), la détection des anomalies métier et l'arbitrage humain (*Human-in-the-Loop*).

### 🔄 Workflow du Projet
```text
CSV brut ➔ Data Passport ➔ Nettoyage Python ➔ Rapprochement automatique ➔ Détection anomalies ➔ Vérification humaine ➔ Reporting
```

---

## 📁 Structure du Projet

```text
reconciliation_project/
│
├── data/
│   ├── 01_raw/          # Fichiers bruts initiaux
│   ├── 02_passport/     # Rapports de profiling & métadonnées
│   ├── 03_cleaned/      # Données nettoyées prêtes pour le rapprochement
│   ├── 04_reconciled/   # Résultats du matching (automatique, douteux, orphelins)
│   ├── 05_anomalies/    # Anomalies qualifiées (critiques, moyennes, suspens)
│   ├── 06_validated/    # Pour la Phase 3 (Arbitrage humain)
│   └── 07_reporting/    # Pour la Phase 3 (Dashboard KPI)
│
├── src/
│   ├── config.py                 # Configuration globale et seuils
│   ├── 03_reconciliation.py      # Algorithme de matching multicritère (RapidFuzz)
│   └── 04_anomaly_detection.py   # Moteur de détection et qualification des anomalies
│
├── requirements.txt     # Dépendances Python
└── README.md
```

---

---

## 🌐 Application Web Interactive (Streamlit)
L'application démarre sans données préchargées et permet d'importer dynamiquement n'importe quel fichier CSV conforme.

### Lancement de l'application :
* **Option 1** : Double-cliquez sur `run_app.bat`
* **Option 2** : Dans votre terminal :
  ```bash
  streamlit run app_streamlit.py
  ```
L'interface s'ouvre sur **http://localhost:8501**.

### Fonctionnalités :
1. **Importation CSV** : Détection automatique des séparateurs (`,` ou `;`) et encodages (UTF-8, Latin-1).
2. **Validation des colonnes** : Vérifie la présence de `Source`, `ID opération`, `Date`, `Libellé`, `Référence`, `Montant (€)`, `Type opération`, `Compte bancaire`.
3. **Bouton 🚀 Lancer le rapprochement automatique** : Enchaîne le nettoyage, le matching multicritère et l'audit des anomalies.
4. **Dashboard & KPIs dynamiques** : Calculés sur le fichier importé (aucun chiffre en dur).
5. **Espace d'Arbitrage Humain** : Enregistrement des décisions et traçabilité d'audit.
6. **Explorateur & Export** : Téléchargement du fichier de rapprochement consolidé.


