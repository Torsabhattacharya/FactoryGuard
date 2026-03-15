import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import time
import plotly.express as px
import plotly.graph_objects as go
from database import DatabaseManager
from visualization import AdvancedVisualizer, display_advanced_visualizations, extract_features_from_df
from hyperparameter_tuning import ModelTuner
from sklearn.model_selection import train_test_split

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="FactoryGuard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Initialize Database --------------------
@st.cache_resource
def init_database():
    return DatabaseManager()

db = init_database()

# -------------------- Initialize Visualizer --------------------
viz = AdvancedVisualizer()

# -------------------- Fixed Data Path --------------------
DATA_PATH = "./data/ssfd_raw/"

# -------------------- Local Advice Function --------------------
def get_maintenance_advice(predicted_class, risk, machine_name="Rolling Mill Motor", stats=None):
    """লোকাল ফেইলিওর এক্সপ্ল্যানেশন জেনারেটর"""
    
    if stats is None:
        stats = {'x_mean': 0, 'x_std': 0, 'y_mean': 0, 'y_std': 0, 'z_mean': 0, 'z_std': 0}
    
    if predicted_class == 'E':
        return f"""**Machine:** {machine_name}
**Failure Risk:** {risk}%

**Possible Causes:**
- ✅ Normal operating conditions
- ✅ No significant anomalies detected

**Recommended Action:**
- Continue routine monitoring
- Schedule next inspection in 7 days"""
    
    elif predicted_class == 'B':
        return f"""**Machine:** {machine_name}
**Failure Risk:** {risk}%

**Possible Causes:**
- ⚠️ Early stage bearing wear (variance: {stats['x_std']:.2f})
- ⚠️ Slight misalignment detected

**Recommended Action:**
- Check lubrication within 48 hours
- Schedule vibration analysis next week"""
    
    else:  # S - Alert
        return f"""**Machine:** {machine_name}
**Failure Risk:** {risk}% 🔴

**Possible Causes:**
- 🔴 Critical bearing wear (peak: {max(stats['x_mean'], stats['y_mean'], stats['z_mean']):.2f})
- 🔴 Severe vibration levels
- 🔴 Potential misalignment

**Recommended Action:**
- ⚠️ **IMMEDIATE inspection required**
- ⚠️ Replace bearing within 24 hours
- ⚠️ Perform laser alignment check"""

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("⚙️ Controls")
    
    st.subheader("📊 Filter Machines")
    show_normal = st.checkbox("Show Normal (E)", value=True)
    show_warning = st.checkbox("Show Warning (B)", value=True)
    show_alert = st.checkbox("Show Alert (S)", value=True)
    
    st.divider()
    
    
    st.caption(f"© 2026 FactoryGuard AI • v2.0")

# -------------------- Main Content --------------------
st.title("🏭 FactoryGuard: AI-Powered Predictive Maintenance")
st.markdown("---")

# Statistics Row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Machines", "48", "All active")
with col2:
    st.metric("Healthy (E)", "16", "33%")
with col3:
    st.metric("Warning (B)", "16", "33%")
with col4:
    st.metric("Alert (S)", "16", "33%", delta_color="inverse")

st.markdown("---")

# -------------------- Tabs for different views --------------------
tab_main, tab_history, tab_analytics, tab_tuning = st.tabs([
    "🔧 Machine Status", 
    "📊 History & Database", 
    "📈 Advanced Analytics",
    "⚙️ Model Tuning"
])

# ==================== TAB 1: Machine Status ====================
with tab_main:
    st.subheader("🔧 Machine Status Dashboard")

    if os.path.exists(DATA_PATH):
        csv_files = glob.glob(os.path.join(DATA_PATH, "*.csv"))
        
        if not csv_files:
            st.warning("⚠️ No CSV files found in the specified path.")
        else:
            # Filter files based on checkbox
            filtered_files = []
            for file in csv_files:
                filename = os.path.basename(file)
                if filename.startswith('E-') and show_normal:
                    filtered_files.append(file)
                elif filename.startswith('B-') and show_warning:
                    filtered_files.append(file)
                elif filename.startswith('S-') and show_alert:
                    filtered_files.append(file)
            
            # Machine Grid
            if filtered_files:
                if 'inspect_messages' not in st.session_state:
                    st.session_state.inspect_messages = {}
                
                cols = st.columns(3)
                
                for idx, file in enumerate(sorted(filtered_files)):
                    filename = os.path.basename(file)
                    
                    # Determine status and risk
                    if filename.startswith('E-'):
                        status = "🟢 Normal"
                        risk = 15
                        status_class = "E"
                    elif filename.startswith('B-'):
                        status = "🟡 Warning"
                        risk = 55
                        status_class = "B"
                    else:
                        status = "🔴 Alert"
                        risk = 90
                        status_class = "S"
                    
                    with cols[idx % 3]:
                        with st.container(border=True):
                            st.write(f"**Machine #{idx+1}**")
                            st.write(f"📄 `{filename}`")
                            
                            # Status with color
                            if status_class == "E":
                                st.success(status)
                            elif status_class == "B":
                                st.warning(status)
                            else:
                                st.error(status)
                            
                            # Progress bar
                            st.progress(risk/100, text=f"Risk: {risk}%")
                            
                            # Sample vibration stats
                            stats = {
                                'x_mean': 2.5 + (idx * 0.1),
                                'x_std': 1.2 + (idx * 0.05),
                                'y_mean': 2.8 + (idx * 0.1),
                                'y_std': 1.5 + (idx * 0.05),
                                'z_mean': 3.1 + (idx * 0.1),
                                'z_std': 1.8 + (idx * 0.05)
                            }
                            
                            # Action buttons
                            col_btn1, col_btn2 = st.columns(2)
                            
                            with col_btn1:
                                if st.button("🔍 Details", key=f"detail_{idx}", use_container_width=True):
                                    st.session_state[f"show_detail_{idx}"] = not st.session_state.get(f"show_detail_{idx}", False)
                            
                            with col_btn2:
                                button_key = f"inspect_{idx}"
                                if st.button("🔧 Inspect", key=button_key, type="primary" if risk > 70 else "secondary", use_container_width=True):
                                    st.session_state.inspect_messages[button_key] = f"✅ Inspection scheduled for {filename}"
                                    # Save to database
                                    db.log_maintenance_action(f"Machine #{idx+1}", "Inspection", f"Scheduled inspection for {filename}")
                                    if risk > 70:
                                        db.log_alert(f"Machine #{idx+1}", "RED", risk)
                            
                            # Show inspection message
                            if button_key in st.session_state.inspect_messages:
                                st.success(st.session_state.inspect_messages[button_key])
                            
                            # Show details
                            if st.session_state.get(f"show_detail_{idx}", False):
                                with st.expander(f"📋 Maintenance Advice", expanded=True):
                                    advice = get_maintenance_advice(status_class, risk, f"Machine #{idx+1}", stats)
                                    st.markdown(advice)
                                    
                                    # Gauge chart
                                    gauge_fig = viz.create_gauge_chart(risk)
                                    st.plotly_chart(gauge_fig, use_container_width=True)
                                    
                                    # Save prediction to database
                                    db.save_prediction(f"Machine #{idx+1}", filename, status_class, risk, stats)
            else:
                st.info("No machines match the selected filters.")
    else:
        st.error(f"❌ Data path not found: {DATA_PATH}")
        st.info("Please ensure the data folder exists at: ./data/ssfd_raw/")

# ==================== TAB 2: History & Database ====================
with tab_history:
    st.subheader("📊 Prediction History")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Predictions", len(db.get_prediction_history(1000)))
    
    with col2:
        st.metric("Total Alerts", len(db.get_alert_history(1000)))
    
    # History tabs
    hist_tab1, hist_tab2, hist_tab3 = st.tabs(["Predictions", "Alerts", "Maintenance"])
    
    with hist_tab1:
        predictions = db.get_prediction_history(100)
        if not predictions.empty:
            st.dataframe(predictions, use_container_width=True)
            
            # Download button
            csv = predictions.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name="predictions_history.csv",
                mime="text/csv"
            )
        else:
            st.info("No prediction history yet")
    
    with hist_tab2:
        alerts = db.get_alert_history(100)
        if not alerts.empty:
            st.dataframe(alerts, use_container_width=True)
        else:
            st.info("No alerts yet")
    
    with hist_tab3:
        maintenance = db.get_maintenance_history(100)
        if not maintenance.empty:
            st.dataframe(maintenance, use_container_width=True)
        else:
            st.info("No maintenance history yet")
    
    # Risk trend
    st.subheader("📈 Risk Trend")
    risk_trend = db.get_risk_trend(7)
    if not risk_trend.empty:
        fig = px.line(risk_trend, x='date', y='avg_risk', 
                     title='Average Risk Trend (Last 7 Days)',
                     labels={'avg_risk': 'Risk %', 'date': 'Date'})
        st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 3: Advanced Analytics ====================
with tab_analytics:
    st.subheader("📈 Advanced Vibration Analysis")
    
    if os.path.exists(DATA_PATH):
        csv_files = glob.glob(os.path.join(DATA_PATH, "*.csv"))
        
        if csv_files:
            # Load sample data for each condition
            e_files = [f for f in csv_files if 'E-' in os.path.basename(f)]
            b_files = [f for f in csv_files if 'B-' in os.path.basename(f)]
            s_files = [f for f in csv_files if 'S-' in os.path.basename(f)]
            
            if e_files and b_files and s_files:
                df_e = pd.read_csv(e_files[0], nrows=2000)
                df_b = pd.read_csv(b_files[0], nrows=2000)
                df_s = pd.read_csv(s_files[0], nrows=2000)
                
                # Get history for timeline
                history_df = db.get_prediction_history(50)
                
                # Display advanced visualizations
                display_advanced_visualizations(df_e, df_b, df_s, history_df)
            else:
                st.warning("Not enough data files for all conditions")
        else:
            st.info("No CSV files found in data path")
    else:
        st.info("Data path not found. Please check the data folder.")

# ==================== TAB 4: Model Tuning ====================
with tab_tuning:
    st.subheader("⚙️ Hyperparameter Tuning")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 What is Hyperparameter Tuning?
        Hyperparameter tuning is the process of finding the **best combination of parameters** for your machine learning model to maximize performance.
        
        **Common parameters:**
        - `units`: Number of LSTM neurons
        - `dropout`: Regularization rate
        - `batch_size`: Samples per gradient update
        - `learning_rate`: Step size during training
        """)
    
    with col2:
        st.markdown("""
        ### 🔧 How to use:
        1. Click "Run Demo with Random Data"
        2. View results
        3. Download CSV
        
        **For real data:** Use the `ModelTuner` class in your Python script.
        """)
    
    st.divider()
    
    # Simple tuning demo
    st.subheader("🚀 Quick Tuning Demo")
    
    if st.button("🎲 Run Demo with Random Data", type="primary"):
        with st.status("🔄 Running hyperparameter tuning...", expanded=True) as status:
            
            # Step 1: Generate sample data
            st.write("📊 Generating sample data...")
            X_sample = np.random.randn(100, 500, 3)
            y_sample = np.random.randint(0, 3, 100)
            
            # Step 2: Split data
            st.write("✂️ Splitting data into train/test sets...")
            X_train, X_test, y_train, y_test = train_test_split(
                X_sample, y_sample, test_size=0.2, random_state=42
            )
            
            # Step 3: Define parameter grid
            st.write("🔍 Defining parameter grid...")
            param_grid = {
                'units': [16, 32],
                'dropout': [0.2, 0.3],
                'batch_size': [4, 8]
            }
            
            st.write(f"📋 Testing {len(param_grid['units']) * len(param_grid['dropout']) * len(param_grid['batch_size'])} combinations")
            
            # Step 4: Run tuning
            st.write("⚙️ Running grid search...")
            
            results = []
            best_acc = 0
            best_params = {}
            
            progress_bar = st.progress(0)
            
            total_combinations = len(param_grid['units']) * len(param_grid['dropout']) * len(param_grid['batch_size'])
            current = 0
            
            for units in param_grid['units']:
                for dropout in param_grid['dropout']:
                    for batch_size in param_grid['batch_size']:
                        current += 1
                        progress_bar.progress(current / total_combinations)
                        
                        # Create and train a simple model
                        from tensorflow import keras
                        from tensorflow.keras import layers
                        
                        model = keras.Sequential([
                            layers.Input(shape=(500, 3)),
                            layers.LSTM(units, return_sequences=True),
                            layers.Dropout(dropout),
                            layers.LSTM(units//2, return_sequences=False),
                            layers.Dropout(dropout),
                            layers.Dense(3, activation='softmax')
                        ])
                        
                        model.compile(
                            optimizer='adam',
                            loss='sparse_categorical_crossentropy',
                            metrics=['accuracy']
                        )
                        
                        # Train for few epochs
                        history = model.fit(
                            X_train, y_train,
                            epochs=5,
                            batch_size=batch_size,
                            validation_data=(X_test, y_test),
                            verbose=0
                        )
                        
                        val_acc = max(history.history['val_accuracy'])
                        
                        results.append({
                            'units': units,
                            'dropout': dropout,
                            'batch_size': batch_size,
                            'val_accuracy': val_acc
                        })
                        
                        if val_acc > best_acc:
                            best_acc = val_acc
                            best_params = {'units': units, 'dropout': dropout, 'batch_size': batch_size}
                        
                        st.write(f"   Tested: units={units}, dropout={dropout}, batch_size={batch_size} → acc={val_acc:.3f}")
            
            progress_bar.empty()
            
            # Step 5: Show results
            status.update(label="✅ Tuning complete!", state="complete")
            
            st.success(f"### 🏆 Best Parameters Found!")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Units", best_params['units'])
            with col2:
                st.metric("Dropout", best_params['dropout'])
            with col3:
                st.metric("Batch Size", best_params['batch_size'])
            
            st.metric("Best Validation Accuracy", f"{best_acc:.2%}")
            
            # Show results table
            st.subheader("📊 All Results")
            results_df = pd.DataFrame(results)
            st.dataframe(results_df.sort_values('val_accuracy', ascending=False), use_container_width=True)
            
            # Plot results
            fig, ax = plt.subplots(figsize=(10, 5))
            for units in param_grid['units']:
                subset = results_df[results_df['units'] == units]
                ax.plot(subset['dropout'], subset['val_accuracy'], 'o-', label=f'Units={units}')
            
            ax.set_xlabel('Dropout')
            ax.set_ylabel('Validation Accuracy')
            ax.set_title('Hyperparameter Tuning Results')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Save results
            st.download_button(
                label="📥 Download Results CSV",
                data=results_df.to_csv(index=False),
                file_name="tuning_results.csv",
                mime="text/csv"
            )

# -------------------- Footer --------------------
st.markdown("---")
st.caption(f"🔄 Real-time monitoring active • Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")