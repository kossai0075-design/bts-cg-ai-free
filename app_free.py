import streamlit as st
import pandas as pd
import io
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from database import (
    init_db, charger_donnees_demo,
    lire_grand_livre, vider_base
)
from ai_models import prevoir_tresorerie, detecter_anomalies

# ==============================================================================
# CONFIGURATION DE LA VERSION GRATUITE (DÉCOUVERTE SANS LICENCE)
# ==============================================================================
st.set_page_config(
    page_title="AI Financial Suite - Version Gratuite (BTS CG)",
    page_icon="🎁",
    layout="wide",
    initial_sidebar_state="auto"
)

st.markdown("""
    <style>
    .stButton > button, .stLinkButton > a {
        min-height: 46px;
        font-weight: 600;
        border-radius: 8px;
    }
    .pro-banner {
        background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 100%);
        color: white;
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    .locked-box {
        background-color: #f8fafc;
        border: 2px dashed #94a3b8;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        margin: 15px 0;
    }
    </style>
""", unsafe_allow_html=True)

init_db()

# Lien vers votre page de vente Gumroad ou votre Version Complète
DEFAULT_GUMROAD_URL = "https://gumroad.com"
try:
    GUMROAD_PRODUCT_URL = st.secrets.get("GUMROAD_PRODUCT_URL", DEFAULT_GUMROAD_URL)
except Exception:
    GUMROAD_PRODUCT_URL = DEFAULT_GUMROAD_URL

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def afficher_appel_action_pro(raison: str):
    """Affiche une carte attractive dirigeant directement vers l'achat de la Version Complète."""
    st.markdown(f"""
        <div class="locked-box">
            <h4>🔒 Fonctionnalité Réservée à la Version Complète (PRO)</h4>
            <p style="color: #475569;">{raison}</p>
        </div>
    """, unsafe_allow_html=True)
    st.link_button(
        "🚀 Obtenir la Version Complète (Activation à vie sur Gumroad)",
        GUMROAD_PRODUCT_URL,
        use_container_width=True,
        type="primary"
    )


# ==============================================================================
# EN-TÊTE & BARRE LATÉRALE (VERSION GRATUITE)
# ==============================================================================
st.title("📊 AI Financial Suite - BTS CG (Version Gratuite)")

st.markdown("""
    <div class="pro-banner">
        <strong>🎁 BIENVENUE DANS LA VERSION D'ESSAI GRATUITE</strong> — Testez librement nos graphiques et analyses IA sur les données de démonstration. 
        Pour importer vos propres fichiers Excel/CSV, débloquer tous les modules et imprimer vos rapports PDF/Word, passez à la <strong>Version Complète</strong> !
    </div>
""", unsafe_allow_html=True)

st.link_button(
    "🛒 Passer à la Version Complète sur Gumroad (Accès Direct)",
    GUMROAD_PRODUCT_URL,
    use_container_width=True,
    type="primary"
)

with st.sidebar:
    st.header("🎁 Version Gratuite")
    st.info("Aucune clé requise ici. Testez l'outil librement avec les données de démonstration.")
    st.link_button("🚀 Acheter la Version Complète", GUMROAD_PRODUCT_URL, use_container_width=True, type="primary")

    st.divider()
    st.header("⚙️ Données de Démonstration")
    if st.button("⚡ Charger les données démo (Gratuit)", use_container_width=True):
        charger_donnees_demo()
        st.success("153 écritures démo chargées !")
        st.rerun()

    st.caption("🔒 *L'importation de vos propres fichiers Excel/CSV et le modèle vierge PCGM sont disponibles dans la Version Complète.*")

    st.divider()
    df_gl = lire_grand_livre()
    st.metric("Écritures en base", len(df_gl))
    if not df_gl.empty:
        if st.button("🗑️ Vider la base", use_container_width=True):
            vider_base()
            st.rerun()


# ==============================================================================
# ONGLETS DE DÉCOUVERTE
# ==============================================================================
if df_gl.empty:
    st.info("👋 Cliquez sur **'⚡ Charger les données démo (Gratuit)'** dans le menu à gauche (`>` sur téléphone) pour démarrer la démonstration.")
else:
    tab1, tab2, tab3 = st.tabs([
        "1️⃣ Trésorerie (Gratuit)",
        "2️⃣ Audit & TVA (Aperçu)",
        "3️⃣ Scoring Clients (PRO 🔒)"
    ])

    with tab1:
        st.subheader("📈 Prévision des Flux de Trésorerie (Aperçu Gratuit)")
        st.caption("🎁 Horizon limité à 2 mois en version gratuite (jusqu'à 6 mois + Rapport IA complet en Version Pro).")
        horizon = st.slider("Horizon de prévision (en mois) :", min_value=1, max_value=2, value=2)
        df_prev, kpis = prevoir_tresorerie(df_gl, horizon_mois=horizon)

        c1, c2 = st.columns(2)
        c1.metric("Trésorerie Actuelle", f"{kpis.get('tresorerie_actuelle', 0):,.2f} MAD")
        c2.metric(f"Trésorerie Prévue (+{horizon}m)", f"{kpis.get('tresorerie_prevue_fin', 0):,.2f} MAD")

        if not df_prev.empty:
            df_hist_part = df_prev[df_prev["Type"] == "Historique Réel"]
            df_pred_part = df_prev[df_prev["Type"] != "Historique Réel"]

            fig_combo = make_subplots(specs=[[{"secondary_y": True}]])
            couleurs_flux = ["#10b981" if val >= 0 else "#ef4444" for val in df_prev["flux_net"]]
            fig_combo.add_trace(go.Bar(x=df_prev["mois"], y=df_prev["flux_net"], name="Flux Net (MAD)", marker_color=couleurs_flux, opacity=0.65), secondary_y=False)
            fig_combo.add_trace(go.Scatter(x=df_hist_part["mois"], y=df_hist_part["tresorerie_cumulee"], name="Trésorerie Réelle", mode="lines+markers", line=dict(color="#1d4ed8", width=3)), secondary_y=True)

            if not df_pred_part.empty and not df_hist_part.empty:
                df_lien_pred = pd.concat([df_hist_part.tail(1), df_pred_part], ignore_index=True)
                fig_combo.add_trace(go.Scatter(x=df_lien_pred["mois"], y=df_lien_pred["tresorerie_cumulee"], name=f"Prévision IA ({horizon}m)", mode="lines+markers", line=dict(color="#f59e0b", width=3, dash="dash")), secondary_y=True)

            fig_combo.update_layout(
                title=f"Flux Nets & Trajectoire de Trésorerie ({horizon} mois)",
                template="plotly_white",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                margin=dict(l=10, r=10, t=50, b=80),
                height=420
            )
            st.plotly_chart(fig_combo, use_container_width=True, config=PLOTLY_CONFIG)

            afficher_appel_action_pro("Débloquez la prévision sur 6 mois, le Plan d'Action complet rédigé par Google Gemini et l'exportation en PDF, Word et Excel.")

    with tab2:
        st.subheader("🔍 Audit Comptable Automatisé (Aperçu Gratuit)")
        df_anom = detecter_anomalies(df_gl, contamination=0.05)
        st.metric("Anomalies détectées dans le Grand Livre", len(df_anom))

        if not df_anom.empty:
            st.warning(f"⚠️ Aperçu limité aux **3 premières anomalies** sur {len(df_anom)} détectées.")
            st.dataframe(df_anom[["date_operation", "compte_pcgm", "libelle", "Motif_Alerte", "Score_Anomalie"]].head(3), use_container_width=True)
            afficher_appel_action_pro(f"Accédez à la liste complète des {len(df_anom)} anomalies, à la cartographie interactive et au rapport d'audit prêt à imprimer.")

    with tab3:
        st.subheader("👥 Segmentation et Scoring Prédictif du Risque Client")
        afficher_appel_action_pro(
            "Le module **Scoring Clients (K-Means & Random Forest)** identifie vos clients à risque d'impayés et génère un plan de recouvrement sur mesure dans la Version Complète."
        )
