#!/usr/bin/env python3
"""
AI Surveillance System Dashboard
Real-time web interface for monitoring alerts and system status
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime, timedelta
import os
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import SurveillanceSystem
from utils.alert_manager import AlertManager

class SurveillanceDashboard:
    def __init__(self):
        """Initialize the dashboard"""
        st.set_page_config(
            page_title="AI Surveillance System",
            page_icon="🚨",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Initialize session state
        if 'surveillance_system' not in st.session_state:
            st.session_state.surveillance_system = None
        if 'alert_manager' not in st.session_state:
            st.session_state.alert_manager = AlertManager()
        
        self.setup_sidebar()
    
    def setup_sidebar(self):
        """Setup the sidebar with controls"""
        st.sidebar.title("🚨 Surveillance Controls")
        
        # System status
        st.sidebar.subheader("System Status")
        if st.session_state.surveillance_system:
            st.sidebar.success("🟢 System Active")
        else:
            st.sidebar.error("🔴 System Inactive")
        
        # Control buttons
        st.sidebar.subheader("System Control")
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            if st.button("🚀 Start System", type="primary"):
                self.start_surveillance_system()
        
        with col2:
            if st.button("⏹️ Stop System"):
                self.stop_surveillance_system()
        
        # Video source selection
        st.sidebar.subheader("Video Source")
        video_source = st.sidebar.selectbox(
            "Select Video Source",
            ["Camera", "Video File", "Sample Video"]
        )
        
        if video_source == "Video File":
            uploaded_file = st.sidebar.file_uploader(
                "Upload Video File",
                type=['mp4', 'avi', 'mov', 'mkv']
            )
            if uploaded_file:
                # Save uploaded file temporarily
                with open(f"temp_{uploaded_file.name}", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state.video_path = f"temp_{uploaded_file.name}"
        
        # Configuration
        st.sidebar.subheader("Configuration")
        anomaly_threshold = st.sidebar.slider(
            "Anomaly Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.7,
            step=0.1
        )
        
        detection_interval = st.sidebar.slider(
            "Detection Interval (frames)",
            min_value=1,
            max_value=10,
            value=1
        )
        
        # Export options
        st.sidebar.subheader("Export")
        if st.sidebar.button("📊 Export Statistics"):
            self.export_statistics()
        
        if st.sidebar.button("🚨 Export Alerts"):
            self.export_alerts()
    
    def start_surveillance_system(self):
        """Start the surveillance system"""
        try:
            if not st.session_state.surveillance_system:
                st.session_state.surveillance_system = SurveillanceSystem()
                st.success("🚀 Surveillance system started successfully!")
            else:
                st.warning("⚠️ System is already running!")
        except Exception as e:
            st.error(f"❌ Failed to start system: {e}")
    
    def stop_surveillance_system(self):
        """Stop the surveillance system"""
        if st.session_state.surveillance_system:
            try:
                st.session_state.surveillance_system.export_results()
                st.session_state.surveillance_system = None
                st.success("⏹️ Surveillance system stopped successfully!")
            except Exception as e:
                st.error(f"❌ Error stopping system: {e}")
        else:
            st.warning("⚠️ No system running to stop!")
    
    def export_statistics(self):
        """Export system statistics"""
        if st.session_state.surveillance_system:
            try:
                stats = st.session_state.surveillance_system.get_statistics()
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"statistics_{timestamp}.json"
                
                with open(filename, 'w') as f:
                    json.dump(stats, f, indent=2)
                
                st.success(f"📊 Statistics exported to {filename}")
            except Exception as e:
                st.error(f"❌ Failed to export statistics: {e}")
        else:
            st.warning("⚠️ Start the system first to export statistics")
    
    def export_alerts(self):
        """Export alerts"""
        try:
            export_path = st.session_state.alert_manager.export_alerts()
            st.success(f"🚨 Alerts exported to {export_path}")
        except Exception as e:
            st.error(f"❌ Failed to export alerts: {e}")
    
    def render_dashboard(self):
        """Render the main dashboard"""
        st.title("🚨 AI-Powered Surveillance System Dashboard")
        st.markdown("---")
        
        # Create columns for layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self.render_system_overview()
        
        with col2:
            self.render_quick_stats()
        
        # Alert section
        st.markdown("---")
        self.render_alerts_section()
        
        # Analytics section
        st.markdown("---")
        self.render_analytics_section()
        
        # Real-time monitoring
        st.markdown("---")
        self.render_realtime_section()
    
    def render_system_overview(self):
        """Render system overview"""
        st.subheader("📊 System Overview")
        
        if st.session_state.surveillance_system:
            try:
                stats = st.session_state.surveillance_system.get_statistics()
                
                # Create metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        label="Total Frames",
                        value=stats.get('total_frames', 0),
                        delta=None
                    )
                
                with col2:
                    st.metric(
                        label="Total Detections",
                        value=stats.get('total_detections', 0),
                        delta=None
                    )
                
                with col3:
                    st.metric(
                        label="Total Anomalies",
                        value=stats.get('total_anomalies', 0),
                        delta=None
                    )
                
                with col4:
                    st.metric(
                        label="Anomaly Rate",
                        value=f"{stats.get('anomaly_rate', 0):.2%}",
                        delta=None
                    )
                
            except Exception as e:
                st.error(f"Error getting system statistics: {e}")
        else:
            st.info("🚀 Start the surveillance system to see live statistics")
    
    def render_quick_stats(self):
        """Render quick statistics"""
        st.subheader("⚡ Quick Stats")
        
        # Alert statistics
        alert_stats = st.session_state.alert_manager.get_alert_statistics()
        
        st.metric("Active Alerts", alert_stats.get('active_alerts', 0))
        st.metric("Total Alerts", alert_stats.get('total_alerts', 0))
        st.metric("Alert Rate", f"{alert_stats.get('alert_rate', 0):.1f}/min")
        
        # System status indicator
        if st.session_state.surveillance_system:
            st.success("🟢 System Running")
        else:
            st.error("🔴 System Stopped")
    
    def render_alerts_section(self):
        """Render alerts section"""
        st.subheader("🚨 Security Alerts")
        
        # Filter options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            status_filter = st.selectbox(
                "Status Filter",
                ["All", "Active", "Acknowledged", "Resolved"]
            )
        
        with col2:
            type_filter = st.selectbox(
                "Type Filter",
                ["All"] + list(st.session_state.alert_manager.alert_types.keys())
            )
        
        with col3:
            severity_filter = st.selectbox(
                "Severity Filter",
                ["All", "Low", "Medium", "High", "Critical"]
            )
        
        # Get filtered alerts
        status = None if status_filter == "All" else status_filter.lower()
        alert_type = None if type_filter == "All" else type_filter
        severity = None if severity_filter == "All" else severity_filter.lower()
        
        alerts = st.session_state.alert_manager.get_alerts(
            status=status,
            alert_type=alert_type,
            severity=severity,
            limit=50
        )
        
        if alerts:
            # Convert to DataFrame for display
            alert_data = []
            for alert in alerts:
                alert_data.append({
                    'ID': alert['id'],
                    'Type': alert['type'].upper(),
                    'Severity': alert['severity'].upper(),
                    'Description': alert['description'],
                    'Time': alert['datetime'],
                    'Status': alert['status'].upper(),
                    'Frame': alert['frame_number']
                })
            
            df = pd.DataFrame(alert_data)
            
            # Display alerts table
            st.dataframe(df, use_container_width=True)
            
            # Alert actions
            st.subheader("Alert Actions")
            col1, col2 = st.columns(2)
            
            with col1:
                alert_id = st.text_input("Enter Alert ID to acknowledge:")
                if st.button("✅ Acknowledge"):
                    if alert_id:
                        if st.session_state.alert_manager.acknowledge_alert(alert_id):
                            st.success(f"Alert {alert_id} acknowledged!")
                            st.rerun()
                        else:
                            st.error("Failed to acknowledge alert")
            
            with col2:
                alert_id_resolve = st.text_input("Enter Alert ID to resolve:")
                if st.button("🔒 Resolve"):
                    if alert_id_resolve:
                        if st.session_state.alert_manager.resolve_alert(alert_id_resolve):
                            st.success(f"Alert {alert_id_resolve} resolved!")
                            st.rerun()
                        else:
                            st.error("Failed to resolve alert")
        else:
            st.info("📭 No alerts found with current filters")
    
    def render_analytics_section(self):
        """Render analytics section"""
        st.subheader("📈 Analytics & Insights")
        
        # Create tabs for different analytics
        tab1, tab2, tab3 = st.tabs(["Alert Trends", "Anomaly Types", "Performance Metrics"])
        
        with tab1:
            self.render_alert_trends()
        
        with tab2:
            self.render_anomaly_types()
        
        with tab3:
            self.render_performance_metrics()
    
    def render_alert_trends(self):
        """Render alert trends chart"""
        alert_stats = st.session_state.alert_manager.get_alert_statistics()
        
        if alert_stats.get('alerts_by_type'):
            # Create pie chart for alert types
            fig = px.pie(
                values=list(alert_stats['alerts_by_type'].values()),
                names=list(alert_stats['alerts_by_type'].keys()),
                title="Alert Distribution by Type"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Time series chart (simplified)
        st.info("📊 Time series charts will be available with more data")
    
    def render_anomaly_types(self):
        """Render anomaly types analysis"""
        alert_stats = st.session_state.alert_manager.get_alert_statistics()
        
        if alert_stats.get('alerts_by_severity'):
            # Create bar chart for severity distribution
            fig = px.bar(
                x=list(alert_stats['alerts_by_severity'].keys()),
                y=list(alert_stats['alerts_by_severity'].values()),
                title="Alert Distribution by Severity",
                color=list(alert_stats['alerts_by_severity'].values()),
                color_continuous_scale='RdYlGn_r'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def render_performance_metrics(self):
        """Render performance metrics"""
        st.subheader("System Performance")
        
        if st.session_state.surveillance_system:
            try:
                # Object detection stats
                obj_stats = st.session_state.surveillance_system.object_detector.get_detection_statistics()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Detection FPS", f"{obj_stats.get('fps', 0):.1f}")
                    st.metric("Avg Detection Time", f"{obj_stats.get('average_detection_time', 0)*1000:.1f}ms")
                
                with col2:
                    st.metric("Total Detections", obj_stats.get('total_detections', 0))
                    st.metric("Frames Processed", obj_stats.get('total_frames_processed', 0))
                
            except Exception as e:
                st.error(f"Error getting performance metrics: {e}")
        else:
            st.info("Start the system to see performance metrics")
    
    def render_realtime_section(self):
        """Render real-time monitoring section"""
        st.subheader("📹 Real-time Monitoring")
        
        # Placeholder for video feed
        st.info("🎥 Video feed will be displayed here when system is running")
        
        # Real-time alerts
        if st.button("🔄 Refresh Alerts"):
            st.rerun()
        
        # Show recent alerts
        recent_alerts = st.session_state.alert_manager.get_recent_alerts(minutes=5)
        
        if recent_alerts:
            st.subheader("Recent Alerts (Last 5 minutes)")
            for alert in recent_alerts[:5]:
                severity_color = {
                    'low': '🟢',
                    'medium': '🟡',
                    'high': '🟠',
                    'critical': '🔴'
                }
                
                st.write(f"{severity_color.get(alert['severity'], '⚪')} "
                        f"**{alert['type'].upper()}** - {alert['description']}")
        else:
            st.info("📭 No recent alerts")
    
    def run(self):
        """Run the dashboard"""
        self.render_dashboard()

def main():
    """Main function to run the dashboard"""
    dashboard = SurveillanceDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
