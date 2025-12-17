import streamlit as st
import pandas as pd
import xgboost as xgb
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os

# Page Config
st.set_page_config(page_title="Fraud Command Center", layout="wide", page_icon="📊", initial_sidebar_state="collapsed")

# Inject Custom CSS for "Dashboard" Feel
st.markdown("""
<style>
    /* Compact main container */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    
    /* Card Styling */
    .metric-card {
        background-color: #1E1E1E;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #FFFFFF;
    }
    .metric-label {
        font-size: 14px;
        color: #AAAAAA;
    }
    
    /* Remove default Streamlit padding around charts */
    .stPlotlyChart {
        width: 100%;
    }
    
    /* Custom divider */
    hr {
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        border: 0;
        border-top: 1px solid #333;
    }
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
""", unsafe_allow_html=True)

# Helper for icons
def icon(name):
    return f'<i class="fa-solid fa-{name}"></i>'

# Helper for Metric Cards
def metric_card(label, value, icon_name, color="white"):
    st.markdown(f"""
    <div class="metric-card">
        <div style="color: {color}; font-size: 20px; margin-bottom: 5px;">{icon(icon_name)}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

# Paths
DATA_DIR = 'data'
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_data.pkl')
MODEL_FILE = os.path.join(DATA_DIR, 'model.pkl')

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def load_data():
    if os.path.exists(PROCESSED_FILE):
        return pd.read_pickle(PROCESSED_FILE).sample(20000, random_state=42)
    return None

# Load Resources
model = load_model()
df = load_data()

# Header
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.markdown(f"### {icon('shield-halved')} Fraud Detection Command Center", unsafe_allow_html=True)
with col_head2:
    st.markdown(f"<div style='text-align: right; color: #888;'>{icon('clock')} System Online</div>", unsafe_allow_html=True)

if model is None or df is None:
    st.error("Model or Data not found. Please run the pipeline first.")
    st.stop()

# --- Top Metrics Row ---
col1, col2, col3, col4 = st.columns(4)
total_tx = len(df)
fraud_tx = df[df['isFraud'] == 1]
fraud_rate = (len(fraud_tx) / total_tx * 100) if total_tx > 0 else 0
avg_fraud_amt = fraud_tx['TransactionAmt'].mean() if not fraud_tx.empty else 0

with col1:
    metric_card("Total Transactions", f"{total_tx:,}", "list", "#4CAF50")
with col2:
    metric_card("Fraud Cases", f"{len(fraud_tx):,}", "triangle-exclamation", "#FF5252")
with col3:
    metric_card("Fraud Rate", f"{fraud_rate:.2f}%", "chart-pie", "#FFC107")
with col4:
    metric_card("Avg Fraud Amount", f"${avg_fraud_amt:.2f}", "money-bill-wave", "#2196F3")

st.markdown("<hr>", unsafe_allow_html=True)

# --- Main Dashboard Grid ---
# Layout: 
# Row 1: Time Series (Wide) + Amount Dist (Narrow)
# Row 2: Product (Half) + Features (Half)

# Row 1
c1, c2 = st.columns([2, 1])

with c1:
    st.markdown(f"**{icon('chart-line')} Transaction Volume**", unsafe_allow_html=True)
    df['Hour'] = (df['TransactionDT'] // 3600) % 24
    hourly_counts = df.groupby('Hour')['isFraud'].agg(['count', 'sum']).reset_index()
    hourly_counts.columns = ['Hour', 'Total', 'Fraud']
    
    fig_time = go.Figure()
    fig_time.add_trace(go.Scatter(x=hourly_counts['Hour'], y=hourly_counts['Total'], name='Total', fill='tozeroy', line=dict(color='#4CAF50', width=1)))
    fig_time.add_trace(go.Scatter(x=hourly_counts['Hour'], y=hourly_counts['Fraud'], name='Fraud', line=dict(color='#FF5252', width=2)))
    fig_time.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=250,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='#333'),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_time, use_container_width=True)

with c2:
    st.markdown(f"**{icon('money-bill-wave')} Amount Dist**", unsafe_allow_html=True)
    fig_amt = px.histogram(df, x="TransactionAmt", color="isFraud", log_y=True, nbins=30,
                           color_discrete_map={0: '#4CAF50', 1: '#FF5252'},
                           labels={'isFraud': 'Fraud'})
    fig_amt.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=250,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    st.plotly_chart(fig_amt, use_container_width=True)

# Row 2
c3, c4 = st.columns(2)

with c3:
    st.markdown(f"**{icon('credit-card')} Risk by Product**", unsafe_allow_html=True)
    fraud_by_product = df.groupby('ProductCD')['isFraud'].mean().reset_index()
    
    # Donut Chart
    fig_prod = px.pie(fraud_by_product, values='isFraud', names='ProductCD', 
                      color='ProductCD', color_discrete_sequence=px.colors.sequential.Reds_r,
                      hole=0.5)
    
    fig_prod.update_traces(textposition='inside', textinfo='percent+label')
    fig_prod.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=250,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    st.plotly_chart(fig_prod, use_container_width=True)

with c4:
    st.markdown(f"**{icon('brain')} Top Risk Factors**", unsafe_allow_html=True)
    importance = model.feature_importances_
    feature_names = df.drop(columns=['isFraud', 'TransactionID', 'TransactionDT', 'Hour'], errors='ignore').columns
    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
    feat_df = feat_df.sort_values('Importance', ascending=False).head(7)
    
    fig_feat = px.bar(feat_df, x='Importance', y='Feature', orientation='h')
    fig_feat.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=250,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis={'categoryorder':'total ascending'},
        xaxis_title=None,
        yaxis_title=None
    )
    st.plotly_chart(fig_feat, use_container_width=True)

st.markdown("<hr>", unsafe_allow_html=True)

# --- Simulator Section (Compact) ---
with st.expander(f"{icon('bolt')} Simulator & Alerts", expanded=True):
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        st.markdown("**Test Transaction**")
        if st.button("Simulate New Event", use_container_width=True):
            st.session_state['sample_tx'] = df.sample(1)
        
        if 'sample_tx' in st.session_state:
            sample_tx = st.session_state['sample_tx']
            X_input = sample_tx.drop(columns=['isFraud', 'TransactionID', 'TransactionDT', 'Hour'], errors='ignore')
            model_cols = model.get_booster().feature_names
            X_input = X_input[model_cols]
            prob = model.predict_proba(X_input)[:, 1][0]
            
            if prob > 0.5:
                st.error(f"🚨 FRAUD DETECTED ({prob:.2%})")
            else:
                st.success(f"✅ APPROVED ({prob:.2%})")
                
    with sc2:
        st.markdown("**Recent High-Risk Events**")
        high_risk = df[df['isFraud'] == 1].head(5)[['TransactionID', 'TransactionAmt', 'ProductCD', 'card4']]
        st.dataframe(high_risk, hide_index=True, use_container_width=True)



