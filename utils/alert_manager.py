#!/usr/bin/env python3
"""
Alert Manager Module
Handles security alerts, notifications, and alert history
"""

import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from collections import deque
import os

class AlertManager:
    def __init__(self, config=None):
        """
        Initialize alert manager
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Alert storage
        self.alerts = deque(maxlen=1000)  # Keep last 1000 alerts
        self.active_alerts = {}  # Currently active alerts
        self.alert_history = []  # All alerts for export
        
        # Configuration
        self.alert_cooldown = self.config.get('alert_cooldown', 30)  # seconds
        self.max_active_alerts = self.config.get('max_active_alerts', 50)
        self.auto_archive_delay = self.config.get('auto_archive_delay', 3600)  # 1 hour
        
        # Alert types and severity levels
        self.alert_types = {
            'loitering': 'medium',
            'sudden_movement': 'high',
            'erratic_movement': 'medium',
            'object_abandonment': 'high',
            'crowd_formation': 'medium',
            'suspicious_object': 'medium'
        }
        
        self.severity_levels = {
            'low': 1,
            'medium': 2,
            'high': 3,
            'critical': 4
        }
        
        # Performance tracking
        self.alert_count = 0
        self.last_alert_time = 0
        
        print("🚨 Alert Manager Initialized!")
        print(f"Alert cooldown: {self.alert_cooldown}s")
        print(f"Max active alerts: {self.max_active_alerts}")
    
    def add_alert(self, anomaly: Dict, frame_number: int) -> Optional[str]:
        """
        Add a new alert
        
        Args:
            anomaly: Anomaly detection result
            frame_number: Frame number where anomaly was detected
            
        Returns:
            Alert ID if created, None if duplicate/cooldown
        """
        current_time = time.time()
        
        # Check cooldown for this type of alert
        alert_type = anomaly.get('type', 'unknown')
        if self._is_in_cooldown(alert_type, current_time):
            return None
        
        # Check if this is a duplicate alert
        if self._is_duplicate_alert(anomaly):
            return None
        
        # Create alert
        alert_id = self._generate_alert_id()
        alert = {
            'id': alert_id,
            'type': alert_type,
            'severity': anomaly.get('severity', 'medium'),
            'description': anomaly.get('description', 'Anomaly detected'),
            'frame_number': frame_number,
            'timestamp': current_time,
            'datetime': datetime.fromtimestamp(current_time).isoformat(),
            'anomaly_data': anomaly,
            'status': 'active',
            'acknowledged': False,
            'resolved': False
        }
        
        # Add to storage
        self.alerts.append(alert)
        self.active_alerts[alert_id] = alert
        self.alert_history.append(alert)
        
        # Update tracking
        self.alert_count += 1
        self.last_alert_time = current_time
        
        # Cleanup old alerts if needed
        self._cleanup_old_alerts()
        
        # Log alert
        self._log_alert(alert)
        
        print(f"🚨 New Alert: {alert_type.upper()} - {alert['description']}")
        
        return alert_id
    
    def get_alert(self, alert_id: str) -> Optional[Dict]:
        """Get alert by ID"""
        return self.active_alerts.get(alert_id)
    
    def get_alerts(self, status: str = None, alert_type: str = None, 
                   severity: str = None, limit: int = None) -> List[Dict]:
        """
        Get filtered alerts
        
        Args:
            status: Filter by status ('active', 'acknowledged', 'resolved')
            alert_type: Filter by alert type
            severity: Filter by severity level
            limit: Maximum number of alerts to return
            
        Returns:
            List of filtered alerts
        """
        filtered_alerts = []
        
        for alert in self.alerts:
            # Apply filters
            if status and alert['status'] != status:
                continue
            if alert_type and alert['type'] != alert_type:
                continue
            if severity and alert['severity'] != severity:
                continue
            
            filtered_alerts.append(alert)
        
        # Sort by timestamp (newest first)
        filtered_alerts.sort(key=lambda x: x['timestamp'], reverse=True)
        
        # Apply limit
        if limit:
            filtered_alerts = filtered_alerts[:limit]
        
        return filtered_alerts
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """
        Acknowledge an alert
        
        Args:
            alert_id: Alert ID to acknowledge
            
        Returns:
            True if successful, False otherwise
        """
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id]['acknowledged'] = True
            self.active_alerts[alert_id]['status'] = 'acknowledged'
            print(f"✅ Alert {alert_id} acknowledged")
            return True
        
        return False
    
    def resolve_alert(self, alert_id: str) -> bool:
        """
        Resolve an alert
        
        Args:
            alert_id: Alert ID to resolve
            
        Returns:
            True if successful, False otherwise
        """
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id]['resolved'] = True
            self.active_alerts[alert_id]['status'] = 'resolved'
            
            # Move to history
            alert = self.active_alerts.pop(alert_id)
            print(f"✅ Alert {alert_id} resolved")
            return True
        
        return False
    
    def get_alert_statistics(self) -> Dict:
        """Get alert statistics"""
        total_alerts = len(self.alert_history)
        active_alerts = len([a for a in self.alerts if a['status'] == 'active'])
        acknowledged_alerts = len([a for a in self.alerts if a['status'] == 'acknowledged'])
        resolved_alerts = len([a for a in self.alerts if a['status'] == 'resolved'])
        
        # Count by type
        type_counts = {}
        for alert in self.alerts:
            alert_type = alert['type']
            type_counts[alert_type] = type_counts.get(alert_type, 0) + 1
        
        # Count by severity
        severity_counts = {}
        for alert in self.alerts:
            severity = alert['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        return {
            'total_alerts': total_alerts,
            'active_alerts': active_alerts,
            'acknowledged_alerts': acknowledged_alerts,
            'resolved_alerts': resolved_alerts,
            'alerts_by_type': type_counts,
            'alerts_by_severity': severity_counts,
            'alert_rate': self._calculate_alert_rate()
        }
    
    def export_alerts(self, output_path: str = None) -> str:
        """
        Export alerts to JSON file
        
        Args:
            output_path: Output file path
            
        Returns:
            Path to exported file
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"alerts_export_{timestamp}.json"
        
        export_data = {
            'export_timestamp': datetime.now().isoformat(),
            'total_alerts': len(self.alert_history),
            'alerts': self.alert_history,
            'statistics': self.get_alert_statistics()
        }
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"📄 Alerts exported to: {output_path}")
        return output_path
    
    def clear_alerts(self, status: str = None):
        """
        Clear alerts
        
        Args:
            status: Clear alerts with specific status (None = all)
        """
        if status is None:
            # Clear all
            self.alerts.clear()
            self.active_alerts.clear()
            self.alert_history.clear()
            print("🧹 All alerts cleared")
        else:
            # Clear by status
            alerts_to_remove = [a for a in self.alerts if a['status'] == status]
            for alert in alerts_to_remove:
                self.alerts.remove(alert)
                if alert['id'] in self.active_alerts:
                    del self.active_alerts[alert['id']]
            
            print(f"🧹 Cleared {len(alerts_to_remove)} {status} alerts")
    
    def _is_in_cooldown(self, alert_type: str, current_time: float) -> bool:
        """Check if alert type is in cooldown period"""
        # Simple cooldown check - can be enhanced with per-type cooldowns
        return (current_time - self.last_alert_time) < self.alert_cooldown
    
    def _is_duplicate_alert(self, anomaly: Dict) -> bool:
        """Check if this is a duplicate alert"""
        # Simple duplicate detection - can be enhanced
        recent_alerts = list(self.alerts)[-10:]  # Check last 10 alerts
        
        for alert in recent_alerts:
            if (alert['type'] == anomaly.get('type') and 
                alert['anomaly_data'].get('person_id') == anomaly.get('person_id')):
                return True
        
        return False
    
    def _generate_alert_id(self) -> str:
        """Generate unique alert ID"""
        timestamp = int(time.time() * 1000)
        return f"alert_{timestamp}_{self.alert_count}"
    
    def _cleanup_old_alerts(self):
        """Clean up old alerts"""
        current_time = time.time()
        
        # Remove old active alerts
        alerts_to_remove = []
        for alert_id, alert in self.active_alerts.items():
            if (current_time - alert['timestamp']) > self.auto_archive_delay:
                alerts_to_remove.append(alert_id)
        
        for alert_id in alerts_to_remove:
            alert = self.active_alerts.pop(alert_id)
            alert['status'] = 'archived'
            print(f"📦 Alert {alert_id} auto-archived")
        
        # Limit active alerts
        if len(self.active_alerts) > self.max_active_alerts:
            # Remove oldest alerts
            sorted_alerts = sorted(self.active_alerts.items(), 
                                 key=lambda x: x[1]['timestamp'])
            
            for alert_id, _ in sorted_alerts[:-self.max_active_alerts]:
                alert = self.active_alerts.pop(alert_id)
                alert['status'] = 'archived'
                print(f"📦 Alert {alert_id} archived due to limit")
    
    def _calculate_alert_rate(self) -> float:
        """Calculate alerts per minute"""
        if not self.alert_history:
            return 0.0
        
        if len(self.alert_history) < 2:
            return 0.0
        
        time_span = self.alert_history[-1]['timestamp'] - self.alert_history[0]['timestamp']
        if time_span <= 0:
            return 0.0
        
        return len(self.alert_history) / (time_span / 60.0)  # alerts per minute
    
    def _log_alert(self, alert: Dict):
        """Log alert to console/file"""
        # This can be enhanced to log to file or external system
        log_entry = f"[{alert['datetime']}] {alert['type'].upper()}: {alert['description']}"
        # print(log_entry)  # Already printed in add_alert
    
    def get_recent_alerts(self, minutes: int = 60) -> List[Dict]:
        """
        Get alerts from the last N minutes
        
        Args:
            minutes: Number of minutes to look back
            
        Returns:
            List of recent alerts
        """
        cutoff_time = time.time() - (minutes * 60)
        
        recent_alerts = []
        for alert in self.alerts:
            if alert['timestamp'] >= cutoff_time:
                recent_alerts.append(alert)
        
        return recent_alerts
    
    def get_critical_alerts(self) -> List[Dict]:
        """Get all critical and high severity alerts"""
        return [a for a in self.alerts if a['severity'] in ['high', 'critical']]
    
    def cleanup(self):
        """Clean up resources"""
        self.alerts.clear()
        self.active_alerts.clear()
        self.alert_history.clear()
        print("🧹 Alert manager cleaned up")

# Example usage
if __name__ == "__main__":
    # Test the alert manager
    manager = AlertManager()
    
    # Create test anomaly
    test_anomaly = {
        'type': 'loitering',
        'severity': 'medium',
        'description': 'Person loitering for 10 seconds',
        'person_id': 'person_1'
    }
    
    # Add alert
    alert_id = manager.add_alert(test_anomaly, 100)
    print(f"Created alert: {alert_id}")
    
    # Get statistics
    stats = manager.get_alert_statistics()
    print(f"Alert stats: {stats}")
    
    # Export alerts
    export_path = manager.export_alerts()
    print(f"Exported to: {export_path}")
    
    # Cleanup
    manager.cleanup()
