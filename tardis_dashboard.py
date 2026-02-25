import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="TARDIS - Train Delay Predictor",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .prediction-box {
        background-color: #e8f4f8;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #0066cc;
    }
    .header-title {
        color: #0066cc;
        text-align: center;
        margin-bottom: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COLS_TO_SHOW = [
    "date",
    "gare_de_depart",
    "gare_darrivee",
    "service",
    "duree_moyenne_du_trajet",
    "retard_moyen_de_tous_les_trains_a_larrivee",
    "retard_moyen_de_tous_les_trains_au_depart",
    "taux_ponctualite",
    "saison",
    "annee",
]


@st.cache_data
def load_data():
    try:
        return pd.read_csv("cleaned_dataset.csv")
    except FileNotFoundError:
        st.error("❌ Dataset not found. Please ensure cleaned_dataset.csv exists.")
        return None


@st.cache_resource
def load_model_and_encoder():
    try:
        model = joblib.load("model.pkl")
        encoder = joblib.load("encoder.pkl")
        features = joblib.load("features.pkl")
        return model, encoder, features
    except FileNotFoundError as e:
        st.warning(f"⚠️ Model files not found: {e}")
        return None, None, None


def calculate_summary_statistics(df):
    total_trains = df["nombre_de_circulations_prevues"].sum()
    delayed_trains = df["nombre_de_trains_en_retard_a_larrivee"].sum()
    punctuality_rate = (
        (total_trains - delayed_trains) / total_trains * 100
        if total_trains > 0
        else 0
    )
    return {
        "total_trips": len(df),
        "avg_delay_departure": df["retard_moyen_de_tous_les_trains_au_depart"].mean(),
        "avg_delay_arrival": df["retard_moyen_de_tous_les_trains_a_larrivee"].mean(),
        "punctuality_rate": punctuality_rate,
    }


def plot_delay_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        df["retard_moyen_de_tous_les_trains_au_depart"].dropna(),
        bins=30, color="#0066cc", alpha=0.7, edgecolor="black",
    )
    axes[0].set_xlabel("Average Delay (minutes)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Average Departure Delays", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].hist(
        df["retard_moyen_de_tous_les_trains_a_larrivee"].dropna(),
        bins=30, color="#ff6b35", alpha=0.7, edgecolor="black",
    )
    axes[1].set_xlabel("Average Delay (minutes)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Average Arrival Delays", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return fig


def plot_delays_by_station(df, top_n=8):
    fig, ax = plt.subplots(figsize=(12, 6))

    station_delays = (
        df.groupby("gare_de_depart")["retard_moyen_de_tous_les_trains_au_depart"]
        .mean()
        .sort_values(ascending=True)
        .tail(top_n)
    )

    station_delays.plot(kind="barh", color="#4CAF50", ax=ax, edgecolor="black")
    ax.set_xlabel("Average Delay (minutes)")
    ax.set_ylabel("Station")
    ax.set_title(f"Top {top_n} Stations with Highest Average Delays", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    return fig


def plot_delays_by_season(df):
    fig, ax = plt.subplots(figsize=(12, 6))

    season_delays = (
        df.groupby("saison")["retard_moyen_de_tous_les_trains_a_larrivee"]
        .agg(["mean", "std"])
        .reset_index()
    )

    x_pos = np.arange(len(season_delays))
    ax.bar(
        x_pos,
        season_delays["mean"],
        yerr=season_delays["std"],
        color="#9C27B0", alpha=0.7, edgecolor="black", capsize=5,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(season_delays["saison"])
    ax.set_xlabel("Season")
    ax.set_ylabel("Average Delay (minutes)")
    ax.set_title("Average Arrival Delays by Season", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return fig


def plot_cancellations_vs_delays(df):
    fig, ax = plt.subplots(figsize=(12, 6))

    monthly_data = (
        df.groupby("date")
        .agg({
            "nombre_de_trains_annules": "sum",
            "retard_moyen_de_tous_les_trains_au_depart": "mean",
        })
        .reset_index()
    )

    ax2 = ax.twinx()

    ax.bar(
        monthly_data.index,
        monthly_data["nombre_de_trains_annules"],
        color="#ff6b35", alpha=0.7, label="Cancelled Trains", edgecolor="black",
    )
    ax2.plot(
        monthly_data.index,
        monthly_data["retard_moyen_de_tous_les_trains_au_depart"],
        color="#0066cc", marker="o", linewidth=2.5, markersize=6,
        label="Avg Delay (Departure)",
    )

    ax.set_xlabel("Time Period")
    ax.set_ylabel("Number of Cancelled Trains", color="#ff6b35")
    ax2.set_ylabel("Average Delay (minutes)", color="#0066cc")
    ax.set_title("Cancelled Trains vs Average Delays Over Time", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    return fig


def create_prediction_interface(model, encoder, features):
    st.markdown("### 🔮 Predict Train Delay")

    if model is None or encoder is None:
        st.error("❌ Model not loaded. Please ensure model files exist.")
        return

    df_data = load_data()

    CAT_COLS = ["gare_de_depart", "gare_darrivee", "service", "saison"]

    col1, col2 = st.columns(2)
    with col1:
        stations = sorted([s for s in df_data["gare_de_depart"].unique() if pd.notna(s)])
        departure_station = st.selectbox("Departure Station", options=stations)
        mois = st.slider("Month", min_value=1, max_value=12, value=6)
    with col2:
        arrival_station = st.selectbox("Arrival Station", options=stations)
        saison = st.selectbox("Season", options=["Winter", "Spring", "Summer", "Autumn"])

    col3, col4 = st.columns(2)
    with col3:
        duree_moy_trajet = st.number_input(
            "Average Journey Duration (minutes)",
            min_value=0.0, max_value=600.0, value=120.0, step=5.0,
        )
    with col4:
        service_options = sorted(df_data["service"].dropna().astype(str).unique())
        service = st.selectbox("Service Type", options=service_options)

    col5, col6 = st.columns(2)
    with col5:
        nb_circulations = st.number_input(
            "Number of Planned Circulations", min_value=1, max_value=1000, value=300
        )
    with col6:
        annee = st.slider("Year", min_value=2018, max_value=2024, value=2023)

    st.markdown("#### Contributing Causes (%)")
    col7, col8, col9 = st.columns(3)
    with col7:
        prct_causes_externes = st.slider("External Causes", 0.0, 100.0, 25.0, 1.0)
    with col8:
        prct_infrastructure = st.slider("Infrastructure Issues", 0.0, 100.0, 25.0, 1.0)
    with col9:
        prct_gestion_trafic = st.slider("Traffic Management", 0.0, 100.0, 25.0, 1.0)

    col10, col11 = st.columns(2)
    with col10:
        prct_materiel_roulant = st.slider("Rolling Stock Issues", 0.0, 100.0, 15.0, 1.0)
    with col11:
        prct_gestion_gare = st.slider("Station Management", 0.0, 100.0, 10.0, 1.0)

    prct_voyageurs = st.slider("Passenger-Related Issues", 0.0, 100.0, 5.0, 1.0)

    if st.button("🚄 Predict Delay", use_container_width=True):
        try:
            input_data = pd.DataFrame([{
                "gare_de_depart": departure_station,
                "gare_darrivee": arrival_station,
                "service": service,
                "mois": mois,
                "annee": annee,
                "saison": saison,
                "duree_moyenne_du_trajet": duree_moy_trajet,
                "nombre_de_circulations_prevues": nb_circulations,
                "prct_retard_pour_causes_externes": prct_causes_externes,
                "prct_retard_pour_cause_infrastructure": prct_infrastructure,
                "prct_retard_pour_cause_gestion_trafic": prct_gestion_trafic,
                "prct_retard_pour_cause_materiel_roulant": prct_materiel_roulant,
                "prct_retard_pour_cause_gestion_en_gare_et_reutilisation_de_materiel": prct_gestion_gare,
                "prct_retard_pour_cause_prise_en_compte_voyageurs_affluence_gestions_psh_correspondances": prct_voyageurs,
            }])

            # Encoder les colonnes catégorielles avec l'OrdinalEncoder
            input_data[CAT_COLS] = encoder.transform(input_data[CAT_COLS].astype(str))
            # S'assurer que les colonnes sont dans le bon ordre
            predicted_delay = model.predict(input_data[features])[0]

            col_pred1, col_pred2 = st.columns(2)
            with col_pred1:
                st.metric(label="🕐 Predicted Delay", value=f"{predicted_delay:.1f} min")
            with col_pred2:
                if predicted_delay < 5:
                    status = "🟢 On Time"
                elif predicted_delay < 15:
                    status = "🟡 Slight Delay"
                elif predicted_delay < 30:
                    status = "🟠 Moderate Delay"
                else:
                    status = "🔴 Major Delay"
                st.metric(label="Status", value=status)

        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")


def main():
    st.markdown(
        "<h1 class='header-title'>🚆 TARDIS - Train Delay Predictor</h1>",
        unsafe_allow_html=True,
    )

    df = load_data()
    model, encoder, features = load_model_and_encoder()

    if df is None:
        st.stop()

    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Select a section:",
        ["📈 Dashboard", "🔮 Prediction", "📋 Data Explorer"],
    )

    if page == "📈 Dashboard":
        st.markdown("## Overview & Analytics")

        st.markdown("### 📊 Summary Statistics")
        stats = calculate_summary_statistics(df)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📍 Total Train Journeys", f"{stats['total_trips']:,}")
        with col2:
            st.metric("⏱️ Avg Departure Delay", f"{stats['avg_delay_departure']:.2f} min")
        with col3:
            st.metric("⏱️ Avg Arrival Delay", f"{stats['avg_delay_arrival']:.2f} min")
        with col4:
            st.metric("✅ Punctuality Rate", f"{stats['punctuality_rate']:.1f}%")

        st.markdown("---")

        col_viz1, col_viz2 = st.columns(2)
        with col_viz1:
            st.markdown("### Delay Distributions")
            st.pyplot(plot_delay_distribution(df))
        with col_viz2:
            st.markdown("### Delays by Season")
            st.pyplot(plot_delays_by_season(df))

        col_viz3, col_viz4 = st.columns(2)
        with col_viz3:
            st.markdown("### Delays by Station")
            st.pyplot(plot_delays_by_station(df))
        with col_viz4:
            st.markdown("### Trend Analysis")
            st.pyplot(plot_cancellations_vs_delays(df))

    elif page == "🔮 Prediction":
        st.markdown("## Predict Train Delays")
        create_prediction_interface(model, encoder, features)

    elif page == "📋 Data Explorer":
        st.markdown("## Dataset Explorer")

        col_filter1, col_filter2 = st.columns(2)
        with col_filter1:
            station_options = ["All"] + sorted(df["gare_de_depart"].dropna().unique().tolist())
            station_filter = st.selectbox("Filter by Departure Station", options=station_options)
        with col_filter2:
            season_options = ["All"] + sorted(df["saison"].dropna().unique().tolist())
            season_filter = st.selectbox("Filter by Season", options=season_options)

        df_filtered = df.copy()
        if station_filter != "All":
            df_filtered = df_filtered[df_filtered["gare_de_depart"] == station_filter]
        if season_filter != "All":
            df_filtered = df_filtered[df_filtered["saison"] == season_filter]

        max_rows = len(df_filtered)
        rows_to_show = st.slider(
            "Number of rows to display",
            min_value=10,
            max_value=max(max_rows, 11),
            value=min(100, max_rows),
            step=10,
        )
        st.dataframe(
            df_filtered[COLS_TO_SHOW].head(rows_to_show),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()