import sqlite3
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

DB_PATH = "financial_suite_pro.db"


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """Initialise la base SQLite avec indexation pour des performances rapides."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS grand_livre (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_operation TEXT NOT NULL,
            compte_pcgm TEXT NOT NULL,
            libelle TEXT,
            debit REAL DEFAULT 0.0,
            credit REAL DEFAULT 0.0,
            tva REAL DEFAULT 0.0,
            client_fournisseur TEXT,
            echeance TEXT,
            statut_paiement TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS historique_rapports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_creation TEXT NOT NULL,
            type_rapport TEXT NOT NULL,
            contenu_json TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_date_op ON grand_livre(date_operation)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_compte ON grand_livre(compte_pcgm)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tiers ON grand_livre(client_fournisseur)")
    conn.commit()
    conn.close()


def nettoyer_et_normaliser_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie, valide et harmonise automatiquement les colonnes importées depuis Excel ou CSV
    (compatible PCGM Maroc, SOCPA/ZATCA Arabie Saoudite, IFRS International).
    """
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Mapping flexible des noms de colonnes possibles (FR / EN)
    aliases = {
        "date_operation": ["date_operation", "date", "date_ecriture", "posting_date", "transaction_date"],
        "compte_pcgm": ["compte_pcgm", "compte", "account", "account_code", "gl_account"],
        "libelle": ["libelle", "description", "label", "narration", "memo"],
        "debit": ["debit", "montant_debit", "dr"],
        "credit": ["credit", "montant_credit", "cr"],
        "tva": ["tva", "vat", "tax", "montant_tva", "vat_amount"],
        "client_fournisseur": ["client_fournisseur", "tiers", "customer_supplier", "counterparty", "client", "customer"],
        "echeance": ["echeance", "due_date", "date_echeance"],
        "statut_paiement": ["statut_paiement", "statut", "status", "payment_status"]
    }

    colonnes_finales = pd.DataFrame()
    for cible, liste_noms in aliases.items():
        trouve = next((col for col in liste_noms if col in df.columns), None)
        if trouve:
            colonnes_finales[cible] = df[trouve]
        else:
            colonnes_finales[cible] = 0.0 if cible in ["debit", "credit", "tva"] else ""

    # Nettoyage des dates
    colonnes_finales["date_operation"] = pd.to_datetime(
        colonnes_finales["date_operation"], errors="coerce"
    ).fillna(pd.Timestamp.today()).dt.strftime("%Y-%m-%d")

    colonnes_finales["echeance"] = pd.to_datetime(
        colonnes_finales["echeance"], errors="coerce"
    ).fillna(pd.to_datetime(colonnes_finales["date_operation"]) + pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d")

    # Nettoyage numérique strict
    for col_num in ["debit", "credit", "tva"]:
        colonnes_finales[col_num] = (
            pd.to_numeric(
                colonnes_finales[col_num].astype(str).str.replace(",", ".").str.replace(" ", ""),
                errors="coerce"
            )
            .fillna(0.0)
            .abs()
        )

    # Nettoyage texte
    colonnes_finales["compte_pcgm"] = colonnes_finales["compte_pcgm"].astype(str).replace(["", "nan", "None"], "7111")
    colonnes_finales["libelle"] = colonnes_finales["libelle"].astype(str).replace(["", "nan", "None"], "Opération comptable")
    colonnes_finales["client_fournisseur"] = colonnes_finales["client_fournisseur"].astype(str).replace(["", "nan", "None"], "Divers Tiers")
    colonnes_finales["statut_paiement"] = colonnes_finales["statut_paiement"].astype(str).replace(["", "nan", "None"], "Payé")

    return colonnes_finales


def inserer_dataframe(df: pd.DataFrame) -> int:
    """Valide et insère un DataFrame dans SQLite."""
    df_clean = nettoyer_et_normaliser_df(df)
    conn = get_connection()
    df_clean.to_sql("grand_livre", conn, if_exists="append", index=False)
    conn.close()
    return len(df_clean)


def lire_grand_livre() -> pd.DataFrame:
    """Lit toutes les écritures comptables triées par date."""
    conn = get_connection()
    try:
        df = pd.read_sql("SELECT * FROM grand_livre ORDER BY date_operation ASC", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


def vider_base():
    """Réinitialise complètement la base de données."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM grand_livre")
    cursor.execute("DELETE FROM historique_rapports")
    conn.commit()
    conn.close()


def sauvegarder_rapport_json(type_rapport: str, data_dict: dict):
    """Archive un rapport analytique en JSON dans SQLite."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO historique_rapports (date_creation, type_rapport, contenu_json) VALUES (?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), type_rapport, json.dumps(data_dict, default=str, ensure_ascii=False))
    )
    conn.commit()
    conn.close()


def lire_historique() -> pd.DataFrame:
    conn = get_connection()
    try:
        df = pd.read_sql("SELECT * FROM historique_rapports ORDER BY id DESC", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


def charger_donnees_demo():
    """Génère un jeu de données comptables réaliste sur 12 mois avec saisonnalité et anomalies ciblées."""
    vider_base()
    np.random.seed(2026)

    clients = [
        ("Al-Rajhi Trading Co.", 0.05),
        ("Riyadh Tech Solutions", 0.10),
        ("Jeddah Logistics Group", 0.35),
        ("Gulf Retail Partners", 0.08),
        ("Eastern Construction Corp", 0.55),
        ("Oasis Food Industries", 0.12),
        ("Horizon Consulting Ltd", 0.04)
    ]
    fournisseurs = [
        "Cloud Infrastructure Corp",
        "National Power & Utilities",
        "Prime Office Supplies",
        "Express Freight Services",
        "Global Software Licensing"
    ]

    rows = []
    date_debut = datetime(2026, 1, 1)

    for i in range(150):
        jour_offset = int(i * 2.4)
        dt_op = date_debut + timedelta(days=jour_offset)
        # Éviter les week-ends pour les écritures normales
        if dt_op.weekday() >= 5:
            dt_op += timedelta(days=(7 - dt_op.weekday()))

        mois = dt_op.month
        # Effet saisonnier réaliste (pic T2 et T4)
        facteur_saison = 1.25 if mois in [5, 6, 11, 12] else (0.90 if mois in [7, 8] else 1.0)

        is_vente = np.random.choice([True, False], p=[0.62, 0.38])
        if is_vente:
            client_nom, proba_retard = clients[np.random.randint(0, len(clients))]
            montant_ht = round(np.random.uniform(12000, 75000) * facteur_saison, 2)
            tva = round(montant_ht * 0.15, 2)  # Taux standard 15% (ZATCA / SOCPA)
            ttc = round(montant_ht + tva, 2)

            est_en_retard = np.random.rand() < proba_retard
            if est_en_retard:
                delai = int(np.random.uniform(45, 95))
                statut = "En retard"
            else:
                delai = int(np.random.uniform(10, 32))
                statut = "Payé"

            dt_ech = dt_op + timedelta(days=delai)
            rows.append({
                "date_operation": dt_op.strftime("%Y-%m-%d"),
                "compte_pcgm": "7111",
                "libelle": f"Invoice INV-2026-{1000 + i} ({client_nom})",
                "debit": 0.0,
                "credit": ttc,
                "tva": tva,
                "client_fournisseur": client_nom,
                "echeance": dt_ech.strftime("%Y-%m-%d"),
                "statut_paiement": statut
            })
        else:
            fourn_nom = np.random.choice(fournisseurs)
            montant_ht = round(np.random.uniform(5000, 38000) * facteur_saison, 2)
            tva = round(montant_ht * 0.15, 2)
            ttc = round(montant_ht + tva, 2)
            dt_ech = dt_op + timedelta(days=30)
            rows.append({
                "date_operation": dt_op.strftime("%Y-%m-%d"),
                "compte_pcgm": np.random.choice(["6111", "6125", "6131", "6145"]),
                "libelle": f"Supplier Bill BILL-2026-{500 + i} ({fourn_nom})",
                "debit": ttc,
                "credit": 0.0,
                "tva": tva,
                "client_fournisseur": fourn_nom,
                "echeance": dt_ech.strftime("%Y-%m-%d"),
                "statut_paiement": "Payé"
            })

    # Ajout de 3 anomalies comptables/fiscales précises pour démonstration d'audit
    rows.extend([
        {
            "date_operation": "2026-04-18",  # Samedi (week-end)
            "compte_pcgm": "6180",
            "libelle": "Manual Weekend Adjustment Entry",
            "debit": 145000.00,
            "credit": 0.0,
            "tva": 0.0,
            "client_fournisseur": "Unverified Vendor",
            "echeance": "2026-04-18",
            "statut_paiement": "Payé"
        },
        {
            "date_operation": "2026-07-14",
            "compte_pcgm": "7111",
            "libelle": "VAT Calculation Mismatch Invoice",
            "debit": 0.0,
            "credit": 80000.00,
            "tva": 1200.00,  # TVA erronée (1.5% au lieu de 15%)
            "client_fournisseur": "Jeddah Logistics Group",
            "echeance": "2026-08-14",
            "statut_paiement": "En retard"
        },
        {
            "date_operation": "2026-10-08",
            "compte_pcgm": "6111",
            "libelle": "Exceptional Unbudgeted Equipment Purchase",
            "debit": 395000.00,
            "credit": 0.0,
            "tva": 59250.00,
            "client_fournisseur": "Eastern Construction Corp",
            "echeance": "2026-11-08",
            "statut_paiement": "Payé"
        }
    ])

    df_demo = pd.DataFrame(rows)
    inserer_dataframe(df_demo)
