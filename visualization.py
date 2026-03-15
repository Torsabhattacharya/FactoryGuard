# visualization.py
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

class AdvancedVisualizer:
    def __init__(self):
        """এডভান্সড ভিজুয়ালাইজেশন ক্লাস"""
        pass
    
    def create_3d_vibration_plot(self, df, sample_limit=1000):
        """3D ভাইব্রেশন প্লট তৈরি"""
        df_sample = df.head(sample_limit)
        
        fig = go.Figure(data=[go.Scatter3d(
            x=df_sample['x'],
            y=df_sample['y'],
            z=df_sample['z'],
            mode='lines',
            line=dict(
                color=df_sample.index,
                colorscale='Viridis',
                width=2
            ),
            marker=dict(size=1)
        )])
        
        fig.update_layout(
            title='3D Vibration Trajectory',
            scene=dict(
                xaxis_title='X-axis',
                yaxis_title='Y-axis',
                zaxis_title='Z-axis'
            ),
            width=800,
            height=600
        )
        
        return fig
    
    def create_spectrogram(self, data, fs=6400, title="Spectrogram"):
        """স্পেকট্রোগ্রাম তৈরি (ফ্রিকোয়েন্সি vs সময়)"""
        from scipy import signal
        
        f, t, Sxx = signal.spectrogram(data, fs, nperseg=256)
        
        fig = go.Figure(data=go.Heatmap(
            x=t,
            y=f,
            z=10*np.log10(Sxx + 1e-10),
            colorscale='Viridis'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time (s)',
            yaxis_title='Frequency (Hz)',
            height=400
        )
        
        return fig
    
    def create_gauge_chart(self, risk, title="Failure Risk"):
        """গেজ চার্ট তৈরি"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': title},
            delta={'reference': 70},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1},
                'bar': {'color': "darkred" if risk > 70 else "orange" if risk > 30 else "green"},
                'steps': [
                    {'range': [0, 30], 'color': 'lightgreen'},
                    {'range': [30, 70], 'color': 'yellow'},
                    {'range': [70, 100], 'color': 'salmon'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=300)
        return fig
    
    def create_parallel_coordinates(self, df_features):
        """সমান্তরাল কোঅর্ডিনেট প্লট (মাল্টি-ডাইমেনশনাল ডেটা দেখার জন্য)"""
        # শুধু numeric কলাম নির্বাচন
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        
        fig = px.parallel_coordinates(
            df_features,
            dimensions=numeric_cols[:6],  # প্রথম ৬টি ফিচার
            color='label_encoded' if 'label_encoded' in df_features.columns else None,
            color_continuous_scale=px.colors.diverging.Tealrose,
            title='Parallel Coordinates Plot of Features'
        )
        
        return fig
    
    def create_correlation_heatmap(self, df_features):
        """কোরিলেশন হিটম্যাপ তৈরি"""
        # numeric কলাম নির্বাচন
        numeric_df = df_features.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return None
            
        corr = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu',
            zmin=-1, zmax=1,
            text=corr.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 8}
        ))
        
        fig.update_layout(
            title='Feature Correlation Matrix',
            height=700,
            width=700
        )
        
        return fig
    
    def create_multi_axis_comparison(self, df_e, df_b, df_s, sample_limit=1000):
        """তিনটি কন্ডিশনের তুলনামূলক প্লট"""
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Normal (E)', 'Warning (B)', 'Alert (S)'),
            shared_xaxes=True
        )
        
        colors = {'x': 'blue', 'y': 'green', 'z': 'red'}
        
        for idx, (df, condition) in enumerate([(df_e, 'E'), (df_b, 'B'), (df_s, 'S')]):
            df_sample = df.head(sample_limit) if len(df) > sample_limit else df
            
            for axis, color in colors.items():
                if axis in df_sample.columns:
                    fig.add_trace(
                        go.Scatter(
                            y=df_sample[axis],
                            mode='lines',
                            name=f'{axis}-axis',
                            line=dict(color=color, width=1),
                            showlegend=(idx == 0)  # শুধু প্রথম সাবপ্লটে legend দেখাবে
                        ),
                        row=idx+1, col=1
                    )
        
        fig.update_layout(
            height=800,
            title_text="Vibration Patterns Comparison"
        )
        
        fig.update_xaxes(title_text="Sample", row=3, col=1)
        fig.update_yaxes(title_text="Amplitude", row=2, col=1)
        
        return fig
    
    def create_animated_time_series(self, df, title="Vibration Animation"):
        """অ্যানিমেটেড টাইম সিরিজ"""
        if len(df) < 200:
            return None
            
        frames = []
        
        # প্রতি 100 স্যাম্পল পর পর ফ্রেম তৈরি
        for i in range(0, len(df), 100):
            frame_data = df.iloc[:i+100]
            
            frames.append(go.Frame(
                data=[
                    go.Scatter(y=frame_data['x'], mode='lines', name='X-axis'),
                    go.Scatter(y=frame_data['y'], mode='lines', name='Y-axis'),
                    go.Scatter(y=frame_data['z'], mode='lines', name='Z-axis')
                ],
                name=f'frame{i}'
            ))
        
        fig = go.Figure(
            data=[
                go.Scatter(y=df['x'][:100], mode='lines', name='X-axis'),
                go.Scatter(y=df['y'][:100], mode='lines', name='Y-axis'),
                go.Scatter(y=df['z'][:100], mode='lines', name='Z-axis')
            ],
            layout=go.Layout(
                title=title,
                updatemenus=[dict(
                    type="buttons",
                    buttons=[dict(label="Play",
                                 method="animate",
                                 args=[None])]
                )]
            ),
            frames=frames
        )
        
        return fig
    
    def create_fft_comparison(self, df_e, df_b, df_s, fs=6400):
        """FFT কম্পারিজন"""
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Normal (E) - Frequency Domain', 
                          'Warning (B) - Frequency Domain', 
                          'Alert (S) - Frequency Domain')
        )
        
        for idx, (df, condition) in enumerate([(df_e, 'E'), (df_b, 'B'), (df_s, 'S')]):
            if len(df) == 0:
                continue
                
            # FFT ক্যালকুলেশন
            data = df['x'].values
            fft_vals = np.fft.fft(data)
            fft_mag = np.abs(fft_vals[:len(data)//2])
            freqs = np.fft.fftfreq(len(data), d=1/fs)[:len(data)//2]
            
            fig.add_trace(
                go.Scatter(
                    x=freqs[:500],
                    y=fft_mag[:500],
                    mode='lines',
                    line=dict(color='blue', width=1),
                    name=f'{condition}-axis'
                ),
                row=idx+1, col=1
            )
        
        fig.update_layout(height=800, showlegend=False)
        fig.update_xaxes(title_text="Frequency (Hz)", row=3, col=1)
        
        return fig
    
    def create_risk_timeline(self, history_df):
        """রিস্ক টাইমলাইন"""
        if history_df.empty:
            return None
            
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=history_df['timestamp'] if 'timestamp' in history_df.columns else history_df.index,
            y=history_df['risk_percentage'] if 'risk_percentage' in history_df.columns else history_df['risk'],
            mode='lines+markers',
            name='Risk %',
            line=dict(color='red', width=2),
            marker=dict(
                size=10,
                color=history_df['risk_percentage'] if 'risk_percentage' in history_df.columns else history_df['risk'],
                colorscale='RdYlGn_r',
                showscale=True
            )
        ))
        
        fig.add_hline(y=70, line_dash="dash", line_color="red", 
                     annotation_text="Alert Threshold")
        fig.add_hline(y=30, line_dash="dash", line_color="orange", 
                     annotation_text="Warning Threshold")
        
        fig.update_layout(
            title='Risk Timeline with Alerts',
            xaxis_title='Time',
            yaxis_title='Risk %',
            height=500
        )
        
        return fig

# ফিচার এক্সট্রাকশন ফাংশন (এখন visualization.py-র ভিতরেই)
def extract_features_from_df(df):
    """DataFrame থেকে ফিচার এক্সট্র্যাক্ট"""
    features = {}
    
    for axis in ['x', 'y', 'z']:
        if axis in df.columns:
            data = df[axis].values
            features[f'{axis}_mean'] = np.mean(data)
            features[f'{axis}_std'] = np.std(data)
            features[f'{axis}_max'] = np.max(data)
            features[f'{axis}_min'] = np.min(data)
            features[f'{axis}_rms'] = np.sqrt(np.mean(data**2))
        else:
            features[f'{axis}_mean'] = 0
            features[f'{axis}_std'] = 0
            features[f'{axis}_max'] = 0
            features[f'{axis}_min'] = 0
            features[f'{axis}_rms'] = 0
    
    return features

# Streamlit-এ ব্যবহারের জন্য ফাংশন
def display_advanced_visualizations(df_e, df_b, df_s, history_df=None):
    """Streamlit-এ সব ভিজুয়ালাইজেশন দেখান"""
    viz = AdvancedVisualizer()
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "3D Visualization", "Spectrograms", "Comparisons", 
        "Correlation", "Risk Timeline"
    ])
    
    with tab1:
        st.subheader("🎯 3D Vibration Pattern")
        
        if len(df_e) > 0 and len(df_b) > 0 and len(df_s) > 0:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write("**Normal (E)**")
                fig1 = viz.create_3d_vibration_plot(df_e)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                st.write("**Warning (B)**")
                fig2 = viz.create_3d_vibration_plot(df_b)
                st.plotly_chart(fig2, use_container_width=True)
            
            with col3:
                st.write("**Alert (S)**")
                fig3 = viz.create_3d_vibration_plot(df_s)
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Load data to see 3D visualizations")
    
    with tab2:
        st.subheader("📊 Frequency Spectrograms")
        
        try:
            from scipy import signal
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Normal (E)**")
                if len(df_e) > 0:
                    fig_e = viz.create_spectrogram(df_e['x'].values, title="E - Spectrogram")
                    st.plotly_chart(fig_e, use_container_width=True)
                else:
                    st.info("No data for Normal condition")
            
            with col2:
                st.write("**Alert (S)**")
                if len(df_s) > 0:
                    fig_s = viz.create_spectrogram(df_s['x'].values, title="S - Spectrogram")
                    st.plotly_chart(fig_s, use_container_width=True)
                else:
                    st.info("No data for Alert condition")
        except:
            st.info("Install scipy for spectrograms: pip install scipy")
    
    with tab3:
        st.subheader("📈 Multi-Axis Comparison")
        
        if len(df_e) > 0 and len(df_b) > 0 and len(df_s) > 0:
            fig_comp = viz.create_multi_axis_comparison(df_e, df_b, df_s)
            st.plotly_chart(fig_comp, use_container_width=True)
            
            st.subheader("📉 FFT Comparison")
            fig_fft = viz.create_fft_comparison(df_e, df_b, df_s)
            st.plotly_chart(fig_fft, use_container_width=True)
        else:
            st.info("Load data to see comparisons")
    
    with tab4:
        st.subheader("🔗 Feature Correlation")
        
        if len(df_e) > 0 and len(df_b) > 0 and len(df_s) > 0:
            # ফিচার এক্সট্র্যাক্ট
            features_e = extract_features_from_df(df_e)
            features_b = extract_features_from_df(df_b)
            features_s = extract_features_from_df(df_s)
            
            df_features = pd.DataFrame([features_e, features_b, features_s])
            df_features['label'] = ['E', 'B', 'S']
            
            # Label encode for color
            df_features['label_encoded'] = df_features['label'].map({'E': 0, 'B': 1, 'S': 2})
            
            fig_corr = viz.create_correlation_heatmap(df_features)
            if fig_corr:
                st.plotly_chart(fig_corr, use_container_width=True)
            else:
                st.info("Not enough features for correlation heatmap")
        else:
            st.info("Load data to see correlation")
    
    with tab5:
        st.subheader("⏱️ Risk Timeline")
        
        if history_df is not None and not history_df.empty:
            fig_timeline = viz.create_risk_timeline(history_df)
            if fig_timeline:
                st.plotly_chart(fig_timeline, use_container_width=True)
        else:
            st.info("No historical data available for timeline")

if __name__ == "__main__":
    print("✅ Advanced Visualization Module Loaded Successfully!")
    print("\n📊 Available functions:")
    print("  - create_3d_vibration_plot()")
    print("  - create_spectrogram()")
    print("  - create_gauge_chart()")
    print("  - create_multi_axis_comparison()")
    print("  - create_fft_comparison()")
    print("  - create_risk_timeline()")