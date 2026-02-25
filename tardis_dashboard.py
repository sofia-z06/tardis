import os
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
        df = pd.read_csv("cleaned_dataset.csv")

        numeric_cols = [
            "duree_moyenne_du_trajet",
            "nombre_de_circulations_prevues",
            "nombre_de_trains_en_retard_a_larrivee",
            "nombre_de_trains_annules",
            "retard_moyen_de_tous_les_trains_a_larrivee",
            "retard_moyen_de_tous_les_trains_au_depart",
            "taux_ponctualite",
            "prct_retard_pour_causes_externes",
            "prct_retard_pour_cause_infrastructure",
            "prct_retard_pour_cause_gestion_trafic",
            "prct_retard_pour_cause_materiel_roulant",
            "prct_retard_pour_cause_gestion_en_gare_et_reutilisation_de_materiel",
            "prct_retard_pour_cause_prise_en_compte_voyageurs_affluence_gestions_psh_correspondances",
        ]

        for col in numeric_cols:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.replace(",", ".", regex=False)
                    .str.replace("%", "", regex=False)
                )
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except FileNotFoundError:
        st.error("Dataset not found. Please ensure cleaned_dataset.csv exists.")
        return None


@st.cache_resource
def load_model_and_encoder():
    try:
        model = joblib.load("model.pkl")
        encoder = joblib.load("encoder.pkl")
        features = joblib.load("features.pkl")
        return model, encoder, features
    except FileNotFoundError as e:
        st.warning(f"Model files not found: {e}")
        return None, None, None


def calculate_summary_statistics(df):
    total_trains = df["nombre_de_circulations_prevues"].sum()
    delayed_trains = df["nombre_de_trains_en_retard_a_larrivee"].sum()
    punctuality_rate = (
        (total_trains - delayed_trains) / total_trains * 100 if total_trains > 0 else 0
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
        bins=30,
        color="#0066cc",
        alpha=0.7,
        edgecolor="black",
    )
    axes[0].set_xlabel("Average Delay (minutes)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Average Departure Delays", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].hist(
        df["retard_moyen_de_tous_les_trains_a_larrivee"].dropna(),
        bins=30,
        color="#ff6b35",
        alpha=0.7,
        edgecolor="black",
    )
    axes[1].set_xlabel("Average Delay (minutes)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Average Arrival Delays", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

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
        color="#9C27B0",
        alpha=0.7,
        edgecolor="black",
        capsize=5,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(season_delays["saison"])
    ax.set_xlabel("Season")
    ax.set_ylabel("Average Delay (minutes)")
    ax.set_title("Average Arrival Delays by Season", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return fig


def create_prediction_interface(model, encoder, features):
    st.markdown("### 🔮 Predict Train Delay")

    if model is None or encoder is None:
        st.error("Model not loaded. Please ensure model files exist.")
        return

    df_data = load_data()

    departure_stations = sorted(
        [s for s in df_data["gare_de_depart"].unique() if s != "0" and pd.notna(s)]
    )
    arrival_stations = sorted(
        [s for s in df_data["gare_darrivee"].unique() if s != "0" and pd.notna(s)]
    )

    col1, col2 = st.columns(2)
    with col1:
        departure_station = st.selectbox(
            "📍 Departure Station",
            options=departure_stations,
            help="Select your departure station",
        )
    with col2:
        arrival_station = st.selectbox(
            "🚪 Arrival Station",
            options=arrival_stations,
            help="Select your arrival station",
        )

    col3, col4 = st.columns(2)
    with col3:
        travel_date = st.date_input("📅 Travel Date", help="When are you traveling?")
    with col4:
        travel_hour = st.slider(
            "🕐 Approximate Time",
            min_value=0,
            max_value=23,
            value=12,
            help="Around what time?",
        )

    month = travel_date.month
    year = travel_date.year
    season_map = {
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
        12: "Winter",
    }
    season = season_map[month]

    if st.button("🚄 Predict Delay", use_container_width=True):
        try:
            route_data = df_data[
                (df_data["gare_de_depart"] == departure_station)
                & (df_data["gare_darrivee"] == arrival_station)
            ]

            if len(route_data) == 0:
                st.warning("⚠️ No data available for this route. Try another one.")
                return

            avg_duration = (
                float(route_data["duree_moyenne_du_trajet"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_circulations = (
                float(route_data["nombre_de_circulations_prevues"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_infrastructure = (
                float(route_data["prct_retard_pour_cause_infrastructure"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_traffic = (
                float(route_data["prct_retard_pour_cause_gestion_trafic"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_external = (
                float(route_data["prct_retard_pour_causes_externes"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_rolling_stock = (
                float(route_data["prct_retard_pour_cause_materiel_roulant"].mean())
                if len(route_data) > 0
                else 0.0
            )
            avg_station_mgmt = (
                float(
                    route_data[
                        "prct_retard_pour_cause_gestion_en_gare_et_reutilisation_de_materiel"
                    ].mean()
                )
                if len(route_data) > 0
                else 0.0
            )
            avg_passengers = (
                float(
                    route_data[
                        "prct_retard_pour_cause_prise_en_compte_voyageurs_affluence_gestions_psh_correspondances"
                    ].mean()
                )
                if len(route_data) > 0
                else 0.0
            )

            service = (
                route_data["service"].mode()[0] if len(route_data) > 0 else "National"
            )

            input_data = pd.DataFrame(
                [
                    {
                        "gare_de_depart": departure_station,
                        "gare_darrivee": arrival_station,
                        "service": service,
                        "mois": month,
                        "annee": year,
                        "saison": season,
                        "duree_moyenne_du_trajet": avg_duration,
                        "nombre_de_circulations_prevues": avg_circulations,
                        "prct_retard_pour_causes_externes": avg_external,
                        "prct_retard_pour_cause_infrastructure": avg_infrastructure,
                        "prct_retard_pour_cause_gestion_trafic": avg_traffic,
                        "prct_retard_pour_cause_materiel_roulant": avg_rolling_stock,
                        "prct_retard_pour_cause_gestion_en_gare_et_reutilisation_de_materiel": avg_station_mgmt,
                        "prct_retard_pour_cause_prise_en_compte_voyageurs_affluence_gestions_psh_correspondances": avg_passengers,
                    }
                ]
            )

            CAT_COLS = ["gare_de_depart", "gare_darrivee", "service", "saison"]
            cat_data = input_data[CAT_COLS].copy()

            try:
                encoded_values = encoder.transform(cat_data)
                for i, col in enumerate(CAT_COLS):
                    input_data[col] = encoded_values[0][i]
            except Exception as e:
                st.error(f"Error encoding: {str(e)}")
                return

            input_data = input_data[features]

            predicted_delay = model.predict(input_data)[0]
            predicted_delay = float(predicted_delay)
            predicted_delay = max(0, predicted_delay)

            st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)

            col_pred1, col_pred2 = st.columns(2)

            with col_pred1:
                st.metric(label="⏱️ Predicted Delay", value=f"{predicted_delay:.1f} min")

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

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")
            if predicted_delay > 10:
                st.info(
                    f"💡 **Tip**: Arrive {int(predicted_delay + 5)} minutes before departure time"
                )
            else:
                st.success(f"You should arrive on time!")

        except Exception as e:
            import traceback

            st.error(traceback.format_exc())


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
            st.metric(
                "⏱️ Avg Departure Delay", f"{stats['avg_delay_departure']:.2f} min"
            )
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
            st.markdown("### Feature Importance")
            if os.path.exists("viz_feature_importance.png"):
                st.image("viz_feature_importance.png")
            else:
                st.warning(
                    "⚠️ viz_feature_importance.png not found — run tardis_eda.ipynb first."
                )
        with col_viz4:
            st.markdown("### Trends Over Time")
            if os.path.exists("viz_trends_over_time.png"):
                st.image("viz_trends_over_time.png")
            else:
                st.warning(
                    "⚠️ viz_trends_over_time.png not found — run tardis_eda.ipynb first."
                )

    elif page == "🔮 Prediction":
        st.markdown("## Predict Train Delays")
        create_prediction_interface(model, encoder, features)

    elif page == "📋 Data Explorer":
        st.markdown("## Dataset Explorer")

        col_filter1, col_filter2 = st.columns(2)
        with col_filter1:
            all_stations = sorted(
                [s for s in df["gare_de_depart"].unique() if s != "0" and pd.notna(s)]
            )
            station_options = ["All"] + all_stations
            station_filter = st.selectbox(
                "Filter by Departure Station", options=station_options
            )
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
