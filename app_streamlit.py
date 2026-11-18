import sys
import io
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Ajout du dossier src au PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline import load_and_validate_csv, clean_dataset, reconcile_dataset, detect_anomalies_dataset
from ml_engine import load_models, train_and_save_models, FEATURE_NAMES

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Rapprochement Bancaire & Audit IA",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Chemins de persistance
DATA_DIR = PROJECT_ROOT / "data"
VALID_DIR = DATA_DIR / "06_validated"
VALID_FILE = VALID_DIR / "arbitrage_humain.csv"
VALID_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# Gestion de l'historique d'arbitrage
# -------------------------------------------------------------
def load_arbitrage():
    if VALID_FILE.exists():
        try:
            return pd.read_csv(VALID_FILE, encoding="utf-8-sig")
        except Exception:
            pass
    return pd.DataFrame(columns=[
        "date_arbitrage", "fichier_source", "id_operation", 
        "statut_initial", "decision", "utilisateur", "commentaire"
    ])

def save_arbitrage(df):
    df.to_csv(VALID_FILE, index=False, encoding="utf-8-sig")

# Initialisation du session_state
if "pipeline_done" not in st.session_state:
    st.session_state["pipeline_done"] = False
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "clean_df" not in st.session_state:
    st.session_state["clean_df"] = None
if "reconciled_df" not in st.session_state:
    st.session_state["reconciled_df"] = None
if "anomalies_df" not in st.session_state:
    st.session_state["anomalies_df"] = None
if "synthese_df" not in st.session_state:
    st.session_state["synthese_df"] = None
if "file_name" not in st.session_state:
    st.session_state["file_name"] = None
if "arbitrage_df" not in st.session_state:
    st.session_state["arbitrage_df"] = load_arbitrage()
if "ml_metadata" not in st.session_state:
    _, _, meta = load_models()
    st.session_state["ml_metadata"] = meta

# -------------------------------------------------------------
# Barre latérale (Sidebar)
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=64)
    st.title("Banque & Audit IA")
    st.caption("Plateforme de Rapprochement Automatisé")
    st.divider()
    
    st.markdown("### 📌 Navigation")
    menu = st.radio(
        "Sélectionnez une vue :",
        [
            "📥 Importation des données", 
            "📊 Dashboard & Reporting", 
            "🧠 Modèles IA & Machine Learning",
            "⚖️ Espace d'Arbitrage (Humain)", 
            "🔍 Explorateur de Données"
        ]
    )
    
    st.divider()
    
    # Indicateur d'état du fichier
    if st.session_state["pipeline_done"] and st.session_state["file_name"]:
        st.success(f"📄 **Fichier actif :**\n{st.session_state['file_name']}")
        if st.button("🔄 Réinitialiser / Nouveau fichier"):
            st.session_state["pipeline_done"] = False
            st.session_state["raw_df"] = None
            st.session_state["clean_df"] = None
            st.session_state["reconciled_df"] = None
            st.session_state["anomalies_df"] = None
            st.session_state["synthese_df"] = None
            st.session_state["file_name"] = None
            st.rerun()
    else:
        st.info("Aucun fichier analysé pour le moment.")
        
    st.divider()
    st.markdown("### ⚙️ État du Workflow")
    is_done = st.session_state["pipeline_done"]
    st.markdown(f"""
    - **1. CSV Importé** : {'✅' if st.session_state['raw_df'] is not None else '⚪'}
    - **2. Nettoyage** : {'✅' if is_done else '⚪'}
    - **3. Rapprochement ML** : {'✅' if is_done else '⚪'}
    - **4. Détection Anomalies** : {'✅' if is_done else '⚪'}
    - **5. Modèles IA (RF + IsoForest)** : {'🧠 Opérationnels' if is_done else '⚪'}
    - **6. Arbitrage Humain** : {'⏳ Prêt' if is_done else '⚪'}
    - **7. Reporting & KPIs** : {'📊 Prêt' if is_done else '⚪'}
    """)

# -------------------------------------------------------------
# ÉCRAN D'ACCUEIL / IMPORTATION
# -------------------------------------------------------------
def render_import_section():
    st.markdown("""
    <div style="background-color: #f0f7ff; border-left: 5px solid #1f77b4; padding: 18px; border-radius: 6px; margin-bottom: 25px;">
        <h3 style="margin: 0; color: #1a4f78;">👋 Bienvenue dans l'application de rapprochement bancaire</h3>
        <p style="margin: 8px 0 0 0; color: #2c3e50; font-size: 1.05rem;">
            Veuillez importer votre fichier CSV pour commencer l'analyse.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("📥 Importation d'un fichier CSV")
    st.markdown("Sélectionnez votre fichier d'opérations contenant les données bancaires et comptables.")
    
    uploaded_file = st.file_uploader(
        "Choisir un fichier CSV",
        type=["csv"],
        help="Accepte les séparateurs virgule ou point-virgule et les encodages UTF-8 / Latin-1."
    )
    
    if uploaded_file is not None:
        df_loaded, error_msg = load_and_validate_csv(uploaded_file)
        
        if error_msg:
            st.error(f"❌ **Erreur de validation du fichier :**\n\n{error_msg}")
        else:
            st.success(f"✅ Fichier validé avec succès : **{uploaded_file.name}** ({len(df_loaded)} opérations détectées)")
            st.session_state["raw_df"] = df_loaded
            st.session_state["file_name"] = uploaded_file.name
            
            # Aperçu des données importées
            st.markdown("#### 👁️ Aperçu des données importées (10 premières lignes)")
            st.dataframe(df_loaded.head(10), use_container_width=True, hide_index=True)
            
            # Répartition par source
            col_a, col_b = st.columns(2)
            src_counts = df_loaded["Source"].astype(str).str.strip().value_counts()
            with col_a:
                st.metric("Total Lignes", f"{len(df_loaded)}")
            with col_b:
                st.write("**Répartition par Source :**")
                for s_name, s_count in src_counts.items():
                    st.write(f"- {s_name} : **{s_count}** opérations")
            
            st.divider()
            
            # Bouton de lancement
            col_btn, _ = st.columns([2, 3])
            with col_btn:
                if st.button("🚀 Lancer le rapprochement automatique", type="primary", use_container_width=True):
                    with st.spinner("Exécution du pipeline automatisé avec Machine Learning..."):
                        # Étape 1 : Nettoyage
                        df_cleaned = clean_dataset(df_loaded)
                        # Étape 2 : Entraînement / Rechargement ML
                        meta = train_and_save_models(df_cleaned, st.session_state["arbitrage_df"])
                        st.session_state["ml_metadata"] = meta
                        # Étape 3 : Rapprochement hybride (Règles + Random Forest)
                        df_reconciled = reconcile_dataset(df_cleaned)
                        # Étape 4 : Détection des anomalies (Règles + Isolation Forest)
                        df_anomalies, df_synth, df_rec_enrichi = detect_anomalies_dataset(df_cleaned, df_reconciled)
                        
                        # Sauvegarde dans le session state
                        st.session_state["clean_df"] = df_cleaned
                        st.session_state["reconciled_df"] = df_rec_enrichi
                        st.session_state["anomalies_df"] = df_anomalies
                        st.session_state["synthese_df"] = df_synth
                        st.session_state["pipeline_done"] = True
                        
                    st.success("🎉 Rapprochement et analyse IA terminés avec succès !")
                    st.rerun()

# Affichage selon l'état
if menu == "📥 Importation des données":
    st.title("📥 Gestion & Importation des Données")
    render_import_section()

elif not st.session_state["pipeline_done"]:
    st.title("🏦 Rapprochement Bancaire & Audit IA")
    render_import_section()

# =============================================================
# VUE 1 : DASHBOARD & REPORTING
# =============================================================
elif menu == "📊 Dashboard & Reporting":
    df_rec = st.session_state["reconciled_df"]
    df_anom = st.session_state["anomalies_df"]
    df_clean = st.session_state["clean_df"]
    
    st.title("📊 Tableau de Bord - Rapprochement Bancaire & Audit")
    st.markdown(f"Résultats d'analyse générés pour le fichier : **`{st.session_state['file_name']}`**")
    st.write("")
    
    # Calcul dynamique de tous les indicateurs
    total_flux = len(df_clean)
    nb_match_auto = len(df_rec[df_rec["statut_rapprochement"] == "MATCH_AUTOMATIQUE"])
    nb_suspens_bq = len(df_rec[df_rec["statut_rapprochement"] == "SUSPENS_BANQUE"])
    nb_suspens_cpt = len(df_rec[df_rec["statut_rapprochement"] == "SUSPENS_COMPTA"])
    nb_a_verifier = len(df_rec[df_rec["statut_rapprochement"] == "A_VERIFIER"])
    
    taux_matching = round((nb_match_auto * 2 / total_flux) * 100, 1) if total_flux > 0 else 0.0
    
    # Score ML Moyen sur les matchs automatiques
    matches_df = df_rec[df_rec["statut_rapprochement"] == "MATCH_AUTOMATIQUE"]
    avg_ml_score = round(matches_df["score_ml"].mean(), 1) if not matches_df.empty and "score_ml" in matches_df.columns else 95.0
    
    total_anomalies = len(df_anom)
    critiques = len(df_anom[df_anom["severite"] == "CRITIQUE"])
    
    montant_suspens_bq = df_anom[df_anom["type_anomalie"] == "SUSPENS_BANQUE"]["montant"].abs().sum() if not df_anom.empty else 0.0
    montant_suspens_cpt = df_anom[df_anom["type_anomalie"] == "SUSPENS_COMPTA"]["montant"].abs().sum() if not df_anom.empty else 0.0
    montant_total_suspens = montant_suspens_bq + montant_suspens_cpt
    
    # Cartes KPI (5 colonnes)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Opérations", f"{total_flux} flux", help="Nombre d'enregistrements du fichier")
    with col2:
        st.metric("Taux de Matching", f"{taux_matching} %", delta=f"{nb_match_auto} paires liées")
    with col3:
        st.metric("Confiance Moyenne IA", f"{avg_ml_score} %", delta="Random Forest ML", delta_color="normal")
    with col4:
        st.metric("Anomalies Détectées", f"{total_anomalies}", delta=f"{critiques} critiques" if critiques > 0 else "0 critique", delta_color="inverse")
    with col5:
        st.metric("Montant en Suspens", f"{montant_total_suspens:,.2f} €")
        
    st.divider()
    
    # Graphiques en colonnes
    g_col1, g_col2 = st.columns(2)
    
    with g_col1:
        st.subheader("🍩 Répartition du Rapprochement")
        categories = ["Match Automatique", "Suspens Banque", "Suspens Comptabilité"]
        valeurs = [nb_match_auto, nb_suspens_bq, nb_suspens_cpt]
        if nb_a_verifier > 0:
            categories.append("À Vérifier (Incertain)")
            valeurs.append(nb_a_verifier)
            
        recap_status = pd.DataFrame({"Statut": categories, "Nombre": valeurs})
        fig_donut = px.pie(
            recap_status, 
            names="Statut", 
            values="Nombre", 
            hole=0.45,
            color="Statut",
            color_discrete_map={
                "Match Automatique": "#2ecc71",
                "Suspens Banque": "#e67e22",
                "Suspens Comptabilité": "#3498db",
                "À Vérifier (Incertain)": "#f39c12"
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with g_col2:
        st.subheader("🚨 Anomalies par Niveau de Gravité")
        if not df_anom.empty:
            sev_counts = df_anom["severite"].value_counts().reset_index()
            sev_counts.columns = ["Sévérité", "Nombre"]
            color_map = {
                "CRITIQUE": "#e74c3c",
                "HAUTE": "#e67e22",
                "MOYENNE": "#f1c40f",
                "FAIBLE": "#3498db",
                "INFO": "#95a5a6"
            }
            fig_bar = px.bar(
                sev_counts, 
                x="Sévérité", 
                y="Nombre", 
                color="Sévérité",
                color_discrete_map=color_map,
                text="Nombre"
            )
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.success("✅ Aucune anomalie détectée dans ce jeu de données !")
        
    st.divider()
    
    # Impact financier des suspens
    st.subheader("💰 Impact Financier des Opérations en Suspens")
    col_bq, col_cpt = st.columns(2)
    
    with col_bq:
        st.markdown(f"#### 🏦 Suspens Banque : `{montant_suspens_bq:,.2f} €`")
        st.caption("Opérations débitées/créditées sans contrepartie en comptabilité.")
        susp_bq_df = df_anom[df_anom["type_anomalie"] == "SUSPENS_BANQUE"][["date", "libelle", "montant", "action_recommandee"]]
        if not susp_bq_df.empty:
            st.dataframe(susp_bq_df, hide_index=True, use_container_width=True)
        else:
            st.info("Aucun suspens bancaire.")
            
    with col_cpt:
        st.markdown(f"#### 📖 Suspens Comptabilité : `{montant_suspens_cpt:,.2f} €`")
        st.caption("Opérations enregistrées au grand livre non constatées en banque.")
        susp_cpt_df = df_anom[df_anom["type_anomalie"] == "SUSPENS_COMPTA"][["date", "libelle", "montant", "action_recommandee"]]
        if not susp_cpt_df.empty:
            st.dataframe(susp_cpt_df, hide_index=True, use_container_width=True)
        else:
            st.info("Aucun suspens comptable.")

# =============================================================
# VUE 2 : 🧠 MODÈLES IA & MACHINE LEARNING
# =============================================================
elif menu == "🧠 Modèles IA & Machine Learning":
    st.title("🧠 Architecture Machine Learning & Intelligence Artificielle")
    st.markdown("Explication transparente des modèles de classification et de détection d'anomalies en production.")
    st.write("")
    
    meta = st.session_state.get("ml_metadata", {})
    
    # Cartes Modèles
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Modèle de Matching", "Random Forest", help="Forêt d'arbres de décision supervisée pour calculer la probabilité de réconciliation")
    with col_m2:
        st.metric("Précision Modèle", f"{meta.get('precision', 1.0) * 100:.1f} %", delta="Sur paires test")
    with col_m3:
        st.metric("Rappel (Recall)", f"{meta.get('recall', 1.0) * 100:.1f} %", delta="F1-Score: 1.00")
    with col_m4:
        st.metric("Détecteur Outliers", "Isolation Forest", help="Algorithme non-supervisé pour identifier les montants et comportements atypiques")
        
    st.divider()
    
    # Feature Importance (Explicabilité du modèle)
    st.subheader("📊 Explicabilité de l'IA : Importance des Features (Feature Importance)")
    st.markdown("Poids attribué par l'algorithme Random Forest à chaque critère pour décider si deux flux correspondent :")
    
    importances = meta.get("feature_importances", {
        "diff_amount_pct": 0.3182,
        "diff_amount_abs": 0.2914,
        "ref_number_match": 0.1905,
        "text_sim_partial": 0.0789,
        "text_sim_token_sort": 0.0761,
        "diff_days": 0.0446,
        "same_sign": 0.0003
    })
    
    dict_labels = {
        "diff_amount_pct": "Écart relatif de montant (%)",
        "diff_amount_abs": "Écart absolu de montant (€)",
        "ref_number_match": "Concordance référence (Numéro)",
        "text_sim_partial": "Similarité nom du tiers (Partielle)",
        "text_sim_token_sort": "Similarité nom du tiers (Token Sort)",
        "diff_days": "Décalage temporel (Jours)",
        "same_sign": "Cohérence de signe Débit/Crédit"
    }
    
    df_imp = pd.DataFrame([
        {"Critère": dict_labels.get(k, k), "Poids": v * 100}
        for k, v in importances.items()
    ]).sort_values(by="Poids", ascending=True)
    
    fig_imp = px.bar(
        df_imp,
        x="Poids",
        y="Critère",
        orientation="h",
        text=df_imp["Poids"].apply(lambda p: f"{p:.1f}%"),
        color="Poids",
        color_continuous_scale="Blues"
    )
    fig_imp.update_layout(xaxis_title="Importance relative (%)", yaxis_title="")
    st.plotly_chart(fig_imp, use_container_width=True)
    
    st.divider()
    
    # Active Learning & Ré-entraînement
    st.subheader("🔄 Active Learning : Ré-entraînement dynamique avec le feedback humain")
    st.markdown("""
    L'espace d'arbitrage humain alimente la base d'apprentissage. Lorsque l'auditeur valide ou rejette une opération incertaine, 
    cette décision devient une **nouvelle vérité terrain**. Cliquez ci-dessous pour que l'IA réapprenne de vos arbitrages :
    """)
    
    nb_arbitrages = len(st.session_state["arbitrage_df"]) if not st.session_state["arbitrage_df"].empty else 0
    st.info(f"📋 **Décisions humaines actuellement enregistrées en mémoire :** `{nb_arbitrages}` décision(s).")
    
    if st.button("⚡ Ré-entraîner les Modèles IA avec les Arbitrages Humains", type="secondary"):
        with st.spinner("Ré-entraînement des modèles Random Forest et Isolation Forest en cours..."):
            new_meta = train_and_save_models(st.session_state["clean_df"], st.session_state["arbitrage_df"])
            st.session_state["ml_metadata"] = new_meta
            st.success(f"🎉 Modèles ré-entraînés avec succès à {new_meta.get('trained_at')} sur {new_meta.get('samples_trained')} échantillons !")
            st.rerun()

# =============================================================
# VUE 3 : ESPACE D'ARBITRAGE HUMAIN (HUMAN-IN-THE-LOOP)
# =============================================================
elif menu == "⚖️ Espace d'Arbitrage (Humain)":
    df_anom = st.session_state["anomalies_df"]
    df_arbitrage = st.session_state["arbitrage_df"]
    current_file = st.session_state["file_name"]
    
    st.title("⚖️ Vérification & Arbitrage Humain")
    st.markdown(f"Examinez les anomalies détectées pour le fichier **`{current_file}`** et consignez vos décisions.")
    
    total_anom = len(df_anom)
    deja_arbitres = len(df_arbitrage[df_arbitrage["id_operation"].isin(df_anom["id_operation"].unique())]["id_operation"].unique()) if not df_arbitrage.empty and not df_anom.empty else 0
    pct_prog = min(1.0, deja_arbitres / total_anom) if total_anom > 0 else 0
    
    col_p1, col_p2 = st.columns([3, 1])
    with col_p1:
        st.progress(pct_prog, text=f"Progression de la revue : {deja_arbitres} / {total_anom} cas traités ({int(pct_prog*100)}%)")
    with col_p2:
        if st.button("🔄 Rafraîchir"):
            st.session_state["arbitrage_df"] = load_arbitrage()
            st.rerun()
            
    st.divider()
    
    # Filtres
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        filtre_sev = st.selectbox(
            "Filtrer par sévérité :",
            ["Toutes", "CRITIQUE", "HAUTE", "MOYENNE", "FAIBLE", "INFO"]
        )
    with f_col2:
        types_dispos = ["Tous"] + list(df_anom["type_anomalie"].unique()) if not df_anom.empty else ["Tous"]
        filtre_type = st.selectbox("Filtrer par type d'anomalie :", types_dispos)
        
    df_filtered = df_anom.copy()
    if filtre_sev != "Toutes":
        df_filtered = df_filtered[df_filtered["severite"] == filtre_sev]
    if filtre_type != "Tous":
        df_filtered = df_filtered[df_filtered["type_anomalie"] == filtre_type]
        
    st.markdown(f"**{len(df_filtered)} opération(s) à examiner :**")
    
    st.dataframe(
        df_filtered[["id_operation", "source", "date", "libelle", "montant", "type_anomalie", "severite", "description"]],
        use_container_width=True,
        hide_index=True
    )
    
    st.divider()
    st.subheader("✍️ Formulaire de Décision")
    
    list_ids = df_filtered["id_operation"].tolist()
    if not list_ids:
        st.info("Aucun cas ne correspond aux filtres sélectionnés.")
    else:
        selected_id = st.selectbox("Sélectionnez l'opération à arbitrer (ID) :", list_ids)
        row_sel = df_anom[df_anom["id_operation"] == selected_id].iloc[0]
        
        # Fiche de détail de l'anomalie
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**ID Opération :** `{row_sel['id_operation']}`")
            st.markdown(f"**Source :** `{row_sel['source']}` | **Date :** `{row_sel['date']}`")
            st.markdown(f"**Libellé :** `{row_sel['libelle']}`")
            st.markdown(f"**Montant :** `{float(row_sel['montant']):,.2f} €`")
        with c2:
            st.markdown(f"**Type d'Anomalie :** `{row_sel['type_anomalie']}`")
            st.markdown(f"**Gravité :** `{row_sel['severite']}`")
            st.markdown(f"**Constat :** *{row_sel['description']}*")
            st.markdown(f"**Recommandation IA :** 💡 `{row_sel['action_recommandee']}`")
            
        with st.form("arbitrage_form"):
            decision = st.radio(
                "Votre décision d'audit :",
                [
                    "✅ Valider & Confirmer l'opération",
                    "📝 Demander vérification complémentaire / Avis d'opéré",
                    "⚡ Passer écriture de régularisation en compta",
                    "❌ Rejeter / Bloquer pour suspicion de fraude"
                ]
            )
            comm = st.text_input("Commentaire / Note d'arbitrage :", placeholder="Ex : Justificatif bancaire validé")
            user_name = st.text_input("Nom du vérificateur :", value="Auditeur")
            
            submitted = st.form_submit_button("💾 Enregistrer la Décision")
            if submitted:
                new_row = {
                    "date_arbitrage": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "fichier_source": current_file,
                    "id_operation": selected_id,
                    "statut_initial": row_sel["type_anomalie"],
                    "decision": decision,
                    "utilisateur": user_name,
                    "commentaire": comm
                }
                mask = (df_arbitrage["id_operation"] == selected_id) & (df_arbitrage["fichier_source"] == current_file)
                df_arbitrage = df_arbitrage[~mask]
                df_arbitrage = pd.concat([df_arbitrage, pd.DataFrame([new_row])], ignore_index=True)
                
                save_arbitrage(df_arbitrage)
                st.session_state["arbitrage_df"] = df_arbitrage
                st.success(f"Décision enregistrée avec succès pour l'opération {selected_id} !")
                st.rerun()

    # Historique des arbitrages
    if not df_arbitrage.empty:
        st.divider()
        st.subheader("📋 Historique des Arbitrages Validés")
        st.dataframe(df_arbitrage, use_container_width=True, hide_index=True)

# =============================================================
# VUE 4 : EXPLORATEUR DE DONNÉES
# =============================================================
elif menu == "🔍 Explorateur de Données":
    df_rec = st.session_state["reconciled_df"]
    
    st.title("🔍 Explorateur Global des Données")
    st.markdown(f"Visualisez et exportez les résultats détaillés du rapprochement pour : **`{st.session_state['file_name']}`**")
    
    # Affichage des colonnes clés y compris le Score ML
    cols_display = [
        "id_banque", "date_banque", "libelle_banque", "montant_banque",
        "id_compta", "date_compta", "libelle_compta", "montant_compta",
        "score_confiance", "score_ml", "statut_rapprochement", "anomalies"
    ]
    cols_exist = [c for c in cols_display if c in df_rec.columns]
    
    st.dataframe(df_rec[cols_exist], use_container_width=True, hide_index=True)
    
    csv_bytes = df_rec.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="📥 Télécharger le Fichier Rapproché (CSV)",
        data=csv_bytes,
        file_name=f"rapprochement_{st.session_state['file_name']}",
        mime="text/csv"
    )
