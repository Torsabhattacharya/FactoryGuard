# database.py
import sqlite3
import pandas as pd
import datetime
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

class DatabaseManager:
    def __init__(self, db_path='factoryguard.db'):
        """ডেটাবেস ম্যানেজার ইনিশিয়ালাইজ"""
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """ডেটাবেস এবং টেবিল তৈরি"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        # প্রেডিকশন হিস্টোরি টেবিল
        c.execute('''CREATE TABLE IF NOT EXISTS predictions
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      timestamp TEXT,
                      machine_name TEXT,
                      filename TEXT,
                      predicted_class TEXT,
                      risk_percentage REAL,
                      x_mean REAL,
                      x_std REAL,
                      y_mean REAL,
                      y_std REAL,
                      z_mean REAL,
                      z_std REAL,
                      action_taken TEXT)''')
        
        # মেইনটেন্যান্স অ্যাকশন টেবিল
        c.execute('''CREATE TABLE IF NOT EXISTS maintenance_actions
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      timestamp TEXT,
                      machine_name TEXT,
                      action_type TEXT,
                      description TEXT,
                      performed_by TEXT,
                      status TEXT)''')
        
        # অ্যালার্ট লগ টেবিল
        c.execute('''CREATE TABLE IF NOT EXISTS alerts
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      timestamp TEXT,
                      machine_name TEXT,
                      alert_level TEXT,
                      risk_percentage REAL,
                      acknowledged BOOLEAN,
                      resolved BOOLEAN)''')
        
        conn.commit()
        conn.close()
        print("✅ Database initialized successfully!")
    
    def save_prediction(self, machine_name, filename, predicted_class, risk, stats):
        """প্রেডিকশন সেভ করুন"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        c.execute('''INSERT INTO predictions 
                     (timestamp, machine_name, filename, predicted_class, risk_percentage,
                      x_mean, x_std, y_mean, y_std, z_mean, z_std, action_taken)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (timestamp, machine_name, filename, predicted_class, risk,
                   stats['x_mean'], stats['x_std'], stats['y_mean'], stats['y_std'],
                   stats['z_mean'], stats['z_std'], 'pending'))
        
        conn.commit()
        conn.close()
        return c.lastrowid
    
    def log_maintenance_action(self, machine_name, action_type, description, performed_by='system'):
        """মেইনটেন্যান্স অ্যাকশন লগ করুন"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        c.execute('''INSERT INTO maintenance_actions 
                     (timestamp, machine_name, action_type, description, performed_by, status)
                     VALUES (?, ?, ?, ?, ?, ?)''',
                  (timestamp, machine_name, action_type, description, performed_by, 'completed'))
        
        conn.commit()
        conn.close()
    
    def log_alert(self, machine_name, alert_level, risk):
        """অ্যালার্ট লগ করুন"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        c.execute('''INSERT INTO alerts 
                     (timestamp, machine_name, alert_level, risk_percentage, acknowledged, resolved)
                     VALUES (?, ?, ?, ?, ?, ?)''',
                  (timestamp, machine_name, alert_level, risk, False, False))
        
        conn.commit()
        conn.close()
    
    def get_prediction_history(self, limit=100):
        """সাম্প্রতিক প্রেডিকশন হিস্টোরি দেখুন"""
        conn = sqlite3.connect(self.db_path)
        query = f"SELECT * FROM predictions ORDER BY timestamp DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    
    def get_alert_history(self, limit=50):
        """অ্যালার্ট হিস্টোরি দেখুন"""
        conn = sqlite3.connect(self.db_path)
        query = f"SELECT * FROM alerts ORDER BY timestamp DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    
    def get_maintenance_history(self, limit=50):
        """মেইনটেন্যান্স হিস্টোরি দেখুন"""
        conn = sqlite3.connect(self.db_path)
        query = f"SELECT * FROM maintenance_actions ORDER BY timestamp DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    
    def get_risk_trend(self, days=7):
        """ঝুঁকির ট্রেন্ড দেখুন"""
        conn = sqlite3.connect(self.db_path)
        query = f"""
        SELECT date(timestamp) as date, 
               AVG(risk_percentage) as avg_risk,
               COUNT(*) as predictions
        FROM predictions 
        WHERE timestamp >= date('now', '-{days} days')
        GROUP BY date(timestamp)
        ORDER BY date DESC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    
    def get_machine_stats(self, machine_name=None):
        """মেশিনের পরিসংখ্যান দেখুন"""
        conn = sqlite3.connect(self.db_path)
        
        if machine_name:
            query = f"""
            SELECT predicted_class, COUNT(*) as count
            FROM predictions 
            WHERE machine_name = '{machine_name}'
            GROUP BY predicted_class
            """
        else:
            query = """
            SELECT predicted_class, COUNT(*) as count
            FROM predictions 
            GROUP BY predicted_class
            """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    
    def create_dashboard_plots(self):
        """ড্যাশবোর্ডের জন্য প্লট তৈরি করুন"""
        plots = {}
        
        # 1. রিস্ক ট্রেন্ড
        risk_trend = self.get_risk_trend(7)
        if not risk_trend.empty:
            fig1 = px.line(risk_trend, x='date', y='avg_risk', 
                          title='📈 Average Risk Trend (Last 7 Days)',
                          labels={'avg_risk': 'Risk %', 'date': 'Date'})
            fig1.update_traces(line_color='red', line_width=3)
            plots['risk_trend'] = fig1
        
        # 2. ক্লাস ডিস্ট্রিবিউশন
        class_stats = self.get_machine_stats()
        if not class_stats.empty:
            colors = {'E': 'green', 'B': 'orange', 'S': 'red'}
            fig2 = px.pie(class_stats, values='count', names='predicted_class',
                         title='📊 Overall Class Distribution',
                         color='predicted_class',
                         color_discrete_map=colors)
            plots['class_dist'] = fig2
        
        # 3. অ্যালার্ট টাইমলাইন
        alerts = self.get_alert_history(20)
        if not alerts.empty:
            fig3 = px.scatter(alerts, x='timestamp', y='risk_percentage',
                            color='alert_level', size='risk_percentage',
                            title='🚨 Recent Alerts Timeline',
                            labels={'risk_percentage': 'Risk %', 'timestamp': 'Time'})
            plots['alerts'] = fig3
        
        # 4. মেইনটেন্যান্স অ্যাক্টিভিটি
        maintenance = self.get_maintenance_history(20)
        if not maintenance.empty:
            fig4 = px.bar(maintenance, x='timestamp', y='action_type',
                         color='status', title='🔧 Maintenance Activities',
                         orientation='h')
            plots['maintenance'] = fig4
        
        return plots

# টেস্ট ফাংশন
if __name__ == "__main__":
    db = DatabaseManager()
    
    # টেস্ট ডেটা সেভ
    test_stats = {'x_mean': 2.5, 'x_std': 1.2, 'y_mean': 2.8, 'y_std': 1.5, 'z_mean': 3.1, 'z_std': 1.8}
    
    db.save_prediction("Machine #1", "E-1.csv", "E", 15, test_stats)
    db.save_prediction("Machine #2", "B-1.csv", "B", 55, test_stats)
    db.save_prediction("Machine #3", "S-1.csv", "S", 90, test_stats)
    
    db.log_alert("Machine #3", "RED", 90)
    db.log_maintenance_action("Machine #3", "Inspection", "Checked bearing condition")
    
    # হিস্টোরি দেখুন
    print("\n📊 Recent Predictions:")
    print(db.get_prediction_history(5))
    
    print("\n✅ Database test complete!")