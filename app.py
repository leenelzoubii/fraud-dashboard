import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="Fraud Transactions Dashboard", layout="wide")
st.title("💳 Fraud Transactions Interactive Dashboard")

# -------------------------
# Load processed data
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_parquet("fraud_processed.parquet")
    return df

df = load_data()

# -------------------------
# Sidebar filters
# -------------------------
st.sidebar.header("Filters")

# Gender filter
genders = df['gender'].unique().tolist()
selected_genders = st.sidebar.multiselect("Select Gender", genders, default=genders)

# Day of week filter
days = df['trans_dayofweek'].unique().tolist()
selected_days = st.sidebar.multiselect("Select Day of Week", days, default=days)

# Hour of day filter
hours = df['trans_hour'].unique().tolist()
selected_hours = st.sidebar.multiselect("Select Hour", hours, default=hours)

# Apply filters
df_filtered = df[
    (df['gender'].isin(selected_genders)) &
    (df['trans_dayofweek'].isin(selected_days)) &
    (df['trans_hour'].isin(selected_hours))
]
# -------------------------
# Metrics
# -------------------------
st.subheader("📊 Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", df_filtered.shape[0])
col2.metric("Fraud Transactions", df_filtered['is_fraud'].sum())
col3.metric("Fraud Rate", f"{df_filtered['is_fraud'].mean()*100:.3f}%")

# -------------------------
# Customizable Plot at the Top
# -------------------------
st.subheader("🎨 Create Your Own Plot")

all_features = df.columns.tolist()
x_feature = st.selectbox("X-axis feature", all_features, index=0)
y_feature = st.selectbox("Y-axis feature", all_features, index=1)

# Optional color selection
color_feature = st.selectbox("Color by (optional)", ["None"] + all_features, index=0)
color_arg = None if color_feature == "None" else color_feature

plot_type = st.selectbox("Select Plot Type", ["Scatter", "Histogram", "Box", "Violin", "Bar"])

# Add a button
generate_plot = st.button("Generate Custom Plot")

if generate_plot:
    # Color map for binary features
    color_discrete_map = {'0':'blue', '1':'red'}
    
    fig_custom = None
    if plot_type == "Scatter":
        fig_custom = px.scatter(df_filtered, x=x_feature, y=y_feature,
                                color=color_arg,
                                color_discrete_map=color_discrete_map if color_arg else None,
                                hover_data=['amt','num_of_previous_trans'])
    elif plot_type == "Histogram":
        fig_custom = px.histogram(df_filtered, x=x_feature,
                                 color=color_arg,
                                 nbins=50,
                                 color_discrete_map=color_discrete_map if color_arg else None)
    elif plot_type == "Box":
        fig_custom = px.box(df_filtered, x=x_feature, y=y_feature,
                            color=color_arg,
                            color_discrete_map=color_discrete_map if color_arg else None)
    elif plot_type == "Violin":
        fig_custom = px.violin(df_filtered, x=x_feature, y=y_feature,
                               color=color_arg,
                               box=True, points="all",
                               color_discrete_map=color_discrete_map if color_arg else None)
    elif plot_type == "Bar":
        fig_custom = px.bar(df_filtered, x=x_feature, y=y_feature,
                            color=color_arg,
                            barmode='group',
                            color_discrete_map=color_discrete_map if color_arg else None)

    st.plotly_chart(fig_custom, use_container_width=True)
else:
    st.info("Select features and click 'Generate Custom Plot' to display the plot.")

# -------------------------
# Time-based Analysis (Scaled Fractions)
# -------------------------
st.subheader("⏰ Fraud Fraction by Hour and Day")

fraud_hour = df_filtered.groupby('trans_hour')['is_fraud'].mean().reset_index()
fraud_day  = df_filtered.groupby('trans_dayofweek')['is_fraud'].mean().reset_index()

col1, col2 = st.columns(2)

with col1:
    fig_hour = px.bar(fraud_hour, x='trans_hour', y='is_fraud',
                      labels={'is_fraud':'Fraud Fraction','trans_hour':'Hour'},
                      title="Fraction of Fraud by Hour",
                      color_discrete_sequence=['red'])
    st.plotly_chart(fig_hour, use_container_width=True)

with col2:
    fig_day = px.bar(fraud_day, x='trans_dayofweek', y='is_fraud',
                     labels={'is_fraud':'Fraud Fraction','trans_dayofweek':'Day of Week'},
                     title="Fraction of Fraud by Day of Week",
                     color_discrete_sequence=['red'])
    st.plotly_chart(fig_day, use_container_width=True)

# -------------------------
# Custom Distribution Plot
# -------------------------
st.subheader("📊 Explore Numeric Feature Distributions")

numeric_cols = ['amt','city_pop','num_of_previous_trans','distance_km',
                'merchant_freq','city_freq','state_freq','job_freq','category_freq']

selected_numeric = st.multiselect(
    "Select numeric feature(s) to plot", numeric_cols, default=['amt','num_of_previous_trans']
)

dist_plot_type = st.selectbox("Select Distribution Plot Type", ["Histogram", "Box", "Violin"], index=0)

# Button to generate numeric distribution plots
generate_dist = st.button("Generate Distribution Plots")

if generate_dist:
    for col in selected_numeric:
        if dist_plot_type == "Histogram":
            fig = px.histogram(df_filtered, x=col, nbins=50, color_discrete_sequence=['blue'])
        elif dist_plot_type == "Box":
            fig = px.box(df_filtered, y=col, color_discrete_sequence=['blue'])
        elif dist_plot_type == "Violin":
            fig = px.violin(df_filtered, y=col, box=True, points="all", color_discrete_sequence=['blue'])
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Select numeric feature(s) and click 'Generate Distribution Plots' to display the plots.")

# -------------------------
# Correlation Heatmap (All numeric features)
# -------------------------
st.subheader("🔗 Numeric Feature Correlation (All Numeric Features)")

all_numeric_cols = ['amt','city_pop','num_of_previous_trans','distance_km',
                    'merchant_freq','city_freq','state_freq','job_freq','category_freq']

# Sample for speed
df_corr = df_filtered[all_numeric_cols].sample(min(5000, len(df_filtered)), random_state=42)

corr = df_corr.corr()
fig_corr = go.Figure(data=go.Heatmap(
    z=corr.values,
    x=corr.columns,
    y=corr.columns,
    colorscale='Viridis',
    colorbar=dict(title="Correlation")
))
fig_corr.update_layout(title="Correlation Heatmap of All Numeric Features")
st.plotly_chart(fig_corr, use_container_width=True)

# -------------------------
# Optional: show filtered dataset
st.subheader("📁 Sample of Filtered Data")
st.dataframe(df_filtered.sample(min(500, len(df_filtered)), random_state=42))
