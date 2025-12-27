import streamlit as st
import pandas as pd
import numpy as np
from src.utils import COLORS, load_data, load_models
from src.visualizations import (plot_class_balance, plot_roc_curves, 
                              plot_confusion_matrix_heatmap, plot_feature_importance,
                              plot_gauge_chart)
import plotly.express as px

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="WC Claims AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown(f"""
<style>
    .main .block-container {{ padding-top: 2rem; }}
    h1, h2, h3 {{ color: {COLORS['primary']}; font-family: 'Helvetica Neue', sans-serif; }}
    .stMetric {{ background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
    div[data-testid="stSidebarSpec"] {{ background-color: #f8f9fa; }}
    .stButton>button {{ background-color: {COLORS['primary']}; color: white; border-radius: 5px; }}
</style>
""", unsafe_allow_html=True)

# --- LOAD ASSETS ---
try:
    df = load_data('data/workers_comp_claims.csv')
    artifacts = load_models('models/trained_models.pkl')
    models = artifacts['models']
    best_model_name = artifacts['best_model_name']
    metrics = artifacts['metrics']
    X_test = artifacts['X_test']
    y_test = artifacts['y_test']
except Exception as e:
    st.error(f"Error loading system: {e}")
    st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2666/2666505.png", width=60)
    st.title("Claims AI")
    st.info(f"🏆 Best Model: **{best_model_name}**")
    
    page = st.radio("Navigation", 
                    ["Dashboard Overview", "Model Performance", "Interactive Prediction", "Data Insights", "Dataset View", "Advanced Reports"])
    
    st.markdown("---")
    st.caption("v1.1.0 | Enhanced Analytics")

# --- PAGES ---

if page == "Dashboard Overview":
    st.title("Executive Dashboard")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    total_claims = len(df)
    indemnity_rate = (df['severity'] == "Indemnity").mean()
    high_risk_claims = df[df['severity'] == 'Indemnity'].shape[0]
    
    with col1: st.metric("Total Claims Processed", f"{total_claims:,}")
    with col2: st.metric("Indemnity Rate", f"{indemnity_rate:.1%}", delta_color="inverse")
    with col3: st.metric("High Risk Claims", f"{high_risk_claims}", delta_color="off")
    with col4: st.metric("Model Accuracy", f"{metrics.loc[best_model_name, 'Accuracy']:.1%}")
    
    st.markdown("### Model Leaderboard")
    st.dataframe(metrics.style.highlight_max(axis=0, color=COLORS['success']), use_container_width=True)
    
    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(plot_class_balance(df), use_container_width=True)
    with cols[1]:
        st.markdown("### Key Insights")
        st.info("""
        - **Surgery** cases have a 95% Indemnity probability.
        - **Attorney Involvement** increases risk by 3x.
        - **Fractures** are the most severe injury type.
        """)

elif page == "Model Performance":
    st.title("Model Diagnostics")
    
    tab1, tab2, tab3 = st.tabs(["ROC Curves", "Confusion Matrices", "Feature Importance"])
    
    with tab1:
        st.plotly_chart(plot_roc_curves(models, X_test, y_test), use_container_width=True)
        
    with tab2:
        model_choice = st.selectbox("Select Model", list(models.keys()))
        col_cm1, col_cm2 = st.columns([1, 2])
        with col_cm1:
            fig_cm = plot_confusion_matrix_heatmap(models[model_choice], X_test, y_test, model_choice)
            st.pyplot(fig_cm)
        with col_cm2:
            st.write("The Confusion Matrix helps visualize the performance of the classification model.")
            
    with tab3:
        if best_model_name in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
            # get the actual classifier from pipeline
            clf = models[best_model_name].named_steps['classifier']
            # Feature extraction logic for pipeline
            preprocessor = models[best_model_name].named_steps['preprocessor']
            try:
                # Attempt to get feature names
                if hasattr(preprocessor, "get_feature_names_out"):
                    feature_names = preprocessor.get_feature_names_out()
                else:
                    feature_names = np.array([f"Feature {i}" for i in range(len(clf.feature_importances_))])
                
                st.plotly_chart(plot_feature_importance(clf, feature_names), use_container_width=True)
            except:
                st.warning("Feature importance unavailable for this pipeline configuration.")
        else:
            st.info("Feature importance is best viewed for Tree-based models.")

elif page == "Interactive Prediction":
    st.title("Claims Severity Predictor")
    
    with st.expander("📝 Claim Details", expanded=True):
        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age", 18, 90, 40)
                gender = st.selectbox("Gender", ["M", "F"])
                occupation = st.selectbox("Occupation", sorted(df['occupation'].unique()))
                injury = st.selectbox("Injury Type", sorted(df['injury_type'].unique()))
            with c2:
                body_part = st.selectbox("Body Part", sorted(df['body_part'].unique()))
                state = st.selectbox("State", sorted(df['state'].unique()))
                prior = st.slider("Prior Claims", 0, 10, 0)
                wage = st.number_input("Weekly Wage", 200, 5000, 900)
            with c3:
                treatment = st.selectbox("Treatment", sorted(df['medical_treatment_type'].unique()))
                attorney = st.selectbox("Attorney Involved?", ["No", "Yes"])
                days_report = st.number_input("Days to Report", 0, 100, 2)
            
            submit = st.form_submit_button("Analyze Severity")
            
    if submit:
        # Prepare Input
        input_data = pd.DataFrame([{
            'age': age, 'gender': gender, 'occupation': occupation, 'injury_type': injury,
            'body_part': body_part, 'state': state, 'days_to_report': days_report,
            'prior_claims': prior, 'weekly_wage': wage, 'medical_treatment_type': treatment,
            'attorney_involved': attorney
        }])
        
        # Predict
        model = models[best_model_name]
        prob = model.predict_proba(input_data)[0][1]
        
        # Display Result
        st.divider()
        col_res1, col_res2 = st.columns([1, 1])
        
        with col_res1:
            st.markdown("### Prediction Result")
            if prob > 0.5:
                st.error(f"⚠️ **INDEMNITY** (High Severity)")
            else:
                st.success(f"✅ **MEDICAL ONLY** (Low Severity)")
            st.caption(f"Based on {best_model_name} analysis")
            
        with col_res2:
            st.plotly_chart(plot_gauge_chart(prob), use_container_width=True)

elif page == "Data Insights":
    st.title("Dataset Explorer")
    
    st.subheader("Feature Distributions")
    feat = st.selectbox("Choose Feature", ['age', 'weekly_wage', 'days_to_report'])
    fig = px.histogram(df, x=feat, color='severity', barmode='overlay',
                       color_discrete_map={'Medical Only': COLORS['medical'], 'Indemnity': COLORS['indemnity']},
                       title=f"Distribution of {feat} by Severity")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Correlation Analysis")
    # Simple encoded correlation
    df_enc = df.copy()
    df_enc['severity'] = df_enc['severity'].apply(lambda x: 1 if x=='Indemnity' else 0)
    corr = df_enc.select_dtypes(include=np.number).corr()
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r')
    st.plotly_chart(fig_corr, use_container_width=True)

elif page == "Dataset View":
    st.title("Claim Records Database")
    
    st.markdown("### Filter & Export Data")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        sev_filter = st.multiselect("Filter by Severity", options=df['severity'].unique(), default=df['severity'].unique())
    with col_f2:
        state_filter = st.multiselect("Filter by State", options=df['state'].unique(), default=df['state'].unique())
        
    df_filtered = df[df['severity'].isin(sev_filter) & df['state'].isin(state_filter)]
    
    st.dataframe(df_filtered, use_container_width=True)
    st.caption(f"Showing {len(df_filtered)} of {len(df)} records")
    
    csv = df_filtered.to_csv(index=False).encode('utf-8')
    st.download_button("Download filtered data as CSV", data=csv, file_name="claims_data.csv", mime="text/csv")

elif page == "Advanced Reports":
    st.title("Strategic Analytics")
    
    tab_geo, tab_lag, tab_legal = st.tabs(["🌍 Geographic Analysis", "⏱️ Lag Time Impact", "⚖️ Attorney Influence"])
    
    with tab_geo:
        st.subheader("State-wise Indemnity Rates")
        state_stats = df.groupby('state').agg(
            Total_Claims=('claim_id', 'count'),
            Indemnity_Count=('severity', lambda x: (x=='Indemnity').sum())
        ).reset_index()
        state_stats['Indemnity_Rate'] = state_stats['Indemnity_Count'] / state_stats['Total_Claims']
        
        col_geo1, col_geo2 = st.columns(2)
        
        with col_geo1:
            # New: Choropleth Map
            fig_geo = px.choropleth(state_stats, locations='state', locationmode="USA-states", color='Indemnity_Rate',
                                    scope="usa", color_continuous_scale='Reds', title="Indemnity Rate Intensity Map")
            st.plotly_chart(fig_geo, use_container_width=True)

        with col_geo2:
            fig_map = px.bar(state_stats, x='state', y='Indemnity_Rate', color='Indemnity_Rate',
                             title="Indemnity Rate by State (Bar Chart)", color_continuous_scale='Reds')
            st.plotly_chart(fig_map, use_container_width=True)
        
    with tab_lag:
        st.subheader("Reporting Delay Analysis")
        # Bin days
        df['lag_bin'] = pd.cut(df['days_to_report'], bins=[-1, 2, 7, 14, 30, 100], labels=['0-2 Days', '3-7 Days', '8-14 Days', '15-30 Days', '>30 Days'])
        lag_stats = df.groupby(['lag_bin', 'severity']).size().reset_index(name='count')
        
        fig_lag = px.bar(lag_stats, x='lag_bin', y='count', color='severity', barmode='group',
                         color_discrete_map={'Medical Only': COLORS['medical'], 'Indemnity': COLORS['indemnity']},
                         title="Claim Severity vs Reporting Lag")
        st.plotly_chart(fig_lag, use_container_width=True)
        
    with tab_legal:
        st.subheader("Attorney Involvement Impact")
        
        col_l1, col_l2 = st.columns(2)
        
        with col_l1:
            # Gauge for Attorney Impact
            attorney_indemnity = df[df['attorney_involved']=='Yes']['severity'].value_counts(normalize=True).get('Indemnity', 0)
            no_attorney_indemnity = df[df['attorney_involved']=='No']['severity'].value_counts(normalize=True).get('Indemnity', 0)
            
            st.metric("Indemnity Prob (With Attorney)", f"{attorney_indemnity:.1%}")
            st.metric("Indemnity Prob (No Attorney)", f"{no_attorney_indemnity:.1%}")
            st.metric("Risk factor", f"{attorney_indemnity/no_attorney_indemnity:.2f}x")
            
        with col_l2:
            fig_sun = px.sunburst(df, path=['attorney_involved', 'severity'], 
                                  color='severity', color_discrete_map={'Medical Only': COLORS['medical'], 'Indemnity': COLORS['indemnity']})
            st.plotly_chart(fig_sun, use_container_width=True)
