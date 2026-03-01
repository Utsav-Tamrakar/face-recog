import streamlit as st
import os
import sys
import pandas as pd
import numpy as np
import cv2
import face_recognition
from datetime import datetime, date, timedelta
import time
import pickle

# Add path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Page configuration
st.set_page_config(
    page_title="Face Recognition Attendance System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== FACE RECOGNITION CORE CLASS ====================

class SimpleFaceRecognition:
    """Simplified face recognition core"""
    
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_ids = []
        self.known_face_data = []
        self.tolerance = 0.5
        self.load_data()
    
    def load_data(self):
        """Load registered faces from pickle file"""
        try:
            if os.path.exists('registered_faces.pkl'):
                with open('registered_faces.pkl', 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data.get('encodings', [])
                    self.known_face_names = data.get('names', [])
                    self.known_face_ids = data.get('ids', [])
                    self.known_face_data = data.get('data', [])
                print(f"Loaded {len(self.known_face_encodings)} registered faces")
            else:
                print("No registered faces file found")
        except Exception as e:
            print(f"Error loading faces: {e}")
    
    def save_data(self):
        """Save registered faces to pickle file"""
        data = {
            'encodings': self.known_face_encodings,
            'names': self.known_face_names,
            'ids': self.known_face_ids,
            'data': self.known_face_data
        }
        with open('registered_faces.pkl', 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved {len(self.known_face_encodings)} registered faces")
    
    def register_face(self, image, name, user_id, department=""):
        """Register a new face"""
        try:
            # Convert to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            # Find faces
            face_locations = face_recognition.face_locations(rgb_image)
            
            if len(face_locations) == 0:
                return False, "No face detected in the image"
            elif len(face_locations) > 1:
                return False, "Multiple faces detected"
            
            # Get face encoding
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            if len(face_encodings) == 0:
                return False, "Could not encode face"
            
            face_encoding = face_encodings[0]
            
            # Check if face already exists
            if len(self.known_face_encodings) > 0:
                distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                if len(distances) > 0 and min(distances) < 0.4:
                    best_match = np.argmin(distances)
                    return False, f"Face already registered as {self.known_face_names[best_match]}"
            
            # Save to lists
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(name)
            self.known_face_ids.append(user_id)
            self.known_face_data.append({
                'id': user_id,
                'name': name,
                'department': department,
                'registered_on': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            # Save to file
            self.save_data()
            
            return True, f"Successfully registered {name}"
            
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def recognize_faces(self, image):
        """Recognize faces in an image"""
        results = []
        
        if len(self.known_face_encodings) == 0:
            return results
        
        try:
            # Convert to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            # Find faces
            face_locations = face_recognition.face_locations(rgb_image)
            
            if len(face_locations) == 0:
                return results
            
            # Get face encodings
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            for face_location, face_encoding in zip(face_locations, face_encodings):
                result = {
                    'location': face_location,
                    'name': 'Unknown',
                    'user_id': None,
                    'confidence': 0,
                    'matched': False
                }
                
                # Compare with known faces
                if len(self.known_face_encodings) > 0:
                    distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                    
                    if len(distances) > 0:
                        best_match_index = np.argmin(distances)
                        best_distance = distances[best_match_index]
                        
                        if best_distance < self.tolerance:
                            result['name'] = self.known_face_names[best_match_index]
                            result['user_id'] = self.known_face_ids[best_match_index]
                            result['confidence'] = 1 - best_distance
                            result['matched'] = True
                
                results.append(result)
                
        except Exception as e:
            print(f"Recognition error: {e}")
        
        return results
    
    def mark_attendance(self, image, attendance_file=None):
        """Mark attendance for recognized faces"""
        results = self.recognize_faces(image)
        marked = []
        
        if attendance_file is None:
            attendance_file = f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
        
        for result in results:
            if result['matched']:
                # Check if already marked today
                if not self.is_attendance_marked(result['user_id'], attendance_file):
                    # Mark attendance
                    self.save_attendance_record(
                        result['user_id'],
                        result['name'],
                        attendance_file
                    )
                    marked.append(result)
                    result['attendance_marked'] = True
                else:
                    result['attendance_marked'] = False
                    result['message'] = 'Already marked'
            else:
                result['attendance_marked'] = False
        
        return results, marked
    
    def save_attendance_record(self, user_id, name, filename):
        """Save attendance record to CSV"""
        file_exists = os.path.exists(filename)
        now = datetime.now()
        
        with open(filename, 'a', newline='') as f:
            import csv
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['ID', 'Name', 'Date', 'Time'])
            writer.writerow([user_id, name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    
    def is_attendance_marked(self, user_id, filename):
        """Check if user already marked attendance today"""
        if not os.path.exists(filename):
            return False
        
        try:
            import csv
            with open(filename, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                for row in reader:
                    if len(row) >= 4 and row[0] == user_id:
                        return True
        except:
            pass
        
        return False
    
    def get_stats(self):
        """Get system statistics"""
        return {
            'total_users': len(self.known_face_encodings),
            'today_present': 0,
            'today_late': 0,
            'today_absent': 0,
            'today_total': 0
        }

# ==================== INITIALIZATION ====================

def init_session_state():
    """Initialize all session state variables"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.authenticated = False
        st.session_state.current_admin = None
        st.session_state.page = "login"
        st.session_state.face_recognizer = SimpleFaceRecognition()
        st.session_state.recognition_results = []
        st.session_state.notifications = []
        st.session_state.registration_step = "form"
        st.session_state.attendance_marked_today = set()

init_session_state()

# ==================== UTILITY FUNCTIONS ====================

def add_notification(message, type="info"):
    """Add notification"""
    st.session_state.notifications.append({
        'message': message,
        'type': type,
        'time': datetime.now().strftime("%H:%M:%S")
    })

def draw_face_boxes(image, results):
    """Draw boxes and names on image"""
    img_copy = image.copy()
    
    for result in results:
        top, right, bottom, left = result['location']
        
        # Choose color based on match
        if result['matched']:
            if result.get('attendance_marked', False):
                color = (0, 255, 0)  # Green for just marked
            else:
                color = (255, 165, 0)  # Orange for already marked
        else:
            color = (0, 0, 255)  # Red for unknown
        
        # Draw rectangle
        cv2.rectangle(img_copy, (left, top), (right, bottom), color, 2)
        
        # Draw label background
        label = f"{result['name']} ({result.get('confidence', 0)*100:.1f}%)"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        
        cv2.rectangle(img_copy, 
                     (left, bottom - 25), 
                     (left + label_size[0] + 10, bottom), 
                     color, 
                     cv2.FILLED)
        
        # Draw label text
        cv2.putText(img_copy, 
                   label, 
                   (left + 5, bottom - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, 
                   (255, 255, 255), 
                   1)
    
    return img_copy

# ==================== LOGIN PAGE ====================

def render_login_page():
    """Render login page"""
    st.markdown("""
    <style>
    .login-container {
        max-width: 400px;
        margin: 100px auto;
        padding: 40px;
        background: white;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
    }
    .login-title {
        text-align: center;
        color: #1E3A8A;
        margin-bottom: 30px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.markdown('<h2 class="login-title">🔐 Admin Login</h2>', unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin")
            password = st.text_input("Password", type="password", placeholder="admin123")
            
            if st.form_submit_button("Login", type="primary", use_container_width=True):
                if username == "admin" and password == "admin123":
                    st.session_state.authenticated = True
                    st.session_state.current_admin = {
                        'username': 'admin',
                        'full_name': 'Administrator'
                    }
                    st.session_state.page = "dashboard"
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")
        
        st.markdown('<p style="text-align: center; margin-top: 20px;">Demo: admin / admin123</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ==================== DASHBOARD PAGE ====================

def render_dashboard():
    """Render dashboard"""
    st.markdown("## 📊 Dashboard")
    
    stats = st.session_state.face_recognizer.get_stats()
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", stats['total_users'])
    
    with col2:
        st.metric("Registered Today", 0)
    
    with col3:
        st.metric("Attendance Today", 0)
    
    with col4:
        st.metric("System Status", "Active")
    
    st.markdown("---")
    
    # Quick actions
    st.markdown("### Quick Actions")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📝 Register New User", use_container_width=True):
            st.session_state.page = "registration"
            st.rerun()
    
    with col2:
        if st.button("✅ Mark Attendance", use_container_width=True):
            st.session_state.page = "attendance"
            st.rerun()
    
    with col3:
        if st.button("📋 View Users", use_container_width=True):
            st.session_state.page = "users"
            st.rerun()
    
    with col4:
        if st.button("📊 Reports", use_container_width=True):
            st.session_state.page = "reports"
            st.rerun()
    
    # Recent registrations
    st.markdown("---")
    st.markdown("### 📋 Registered Users")
    
    if st.session_state.face_recognizer.known_face_data:
        df = pd.DataFrame(st.session_state.face_recognizer.known_face_data)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No users registered yet")

# ==================== REGISTRATION PAGE ====================

def render_registration():
    """Render registration page"""
    st.markdown("## 📝 Register New User")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### User Information")
        
        with st.form("registration_form"):
            name = st.text_input("Full Name *")
            user_id = st.text_input("User ID *", help="Unique identifier")
            department = st.text_input("Department")
            
            col_a, col_b = st.columns(2)
            with col_a:
                email = st.text_input("Email")
            with col_b:
                phone = st.text_input("Phone")
            
            submitted = st.form_submit_button("Next: Capture Face", type="primary", use_container_width=True)
            
            if submitted:
                if name and user_id:
                    st.session_state.reg_name = name
                    st.session_state.reg_id = user_id
                    st.session_state.reg_dept = department
                    st.session_state.reg_email = email
                    st.session_state.reg_phone = phone
                    st.session_state.registration_step = "capture"
                    st.rerun()
                else:
                    st.warning("Name and User ID are required")
    
    with col2:
        if st.session_state.registration_step == "capture":
            st.markdown("### Face Capture")
            st.markdown("Look at the camera and take a clear photo")
            
            img_file = st.camera_input("Take photo")
            
            if img_file is not None:
                # Convert to numpy array
                bytes_data = img_file.getvalue()
                nparr = np.frombuffer(bytes_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Show preview
                st.image(img, channels="BGR", caption="Captured Image", use_column_width=True)
                
                if st.button("✅ Register Face", type="primary", use_container_width=True):
                    with st.spinner("Processing..."):
                        success, message = st.session_state.face_recognizer.register_face(
                            img, 
                            st.session_state.reg_name,
                            st.session_state.reg_id,
                            st.session_state.reg_dept
                        )
                        
                        if success:
                            st.success(message)
                            add_notification(f"Registered: {st.session_state.reg_name}", "success")
                            st.balloons()
                            
                            # Reset
                            st.session_state.registration_step = "form"
                            for key in ['reg_name', 'reg_id', 'reg_dept', 'reg_email', 'reg_phone']:
                                if key in st.session_state:
                                    del st.session_state[key]
                            
                            st.rerun()
                        else:
                            st.error(message)
            
            if st.button("← Back to Form"):
                st.session_state.registration_step = "form"
                st.rerun()
        else:
            st.markdown("""
            <div style="background: #f0f2f6; border-radius: 10px; padding: 40px; text-align: center;">
                <h3>📸 Face Capture</h3>
                <p>Fill the form and continue to capture face</p>
                <p style="color: #666;">Make sure:</p>
                <ul style="text-align: left;">
                    <li>Good lighting</li>
                    <li>Face clearly visible</li>
                    <li>No glasses glare</li>
                    <li>Look directly at camera</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# ==================== ATTENDANCE PAGE ====================

def render_attendance():
    """Render attendance marking page"""
    st.markdown("## ✅ Mark Attendance")
    
    if len(st.session_state.face_recognizer.known_face_encodings) == 0:
        st.warning("⚠️ No registered users. Please register first.")
        if st.button("Go to Registration"):
            st.session_state.page = "registration"
            st.rerun()
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Live Camera")
        
        # Camera input
        img_file = st.camera_input("Position face in frame")
        
        if img_file is not None:
            # Convert to numpy array
            bytes_data = img_file.getvalue()
            nparr = np.frombuffer(bytes_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Process attendance
            with st.spinner("Recognizing faces..."):
                results, marked = st.session_state.face_recognizer.mark_attendance(img)
                
                # Draw boxes on image
                img_with_boxes = draw_face_boxes(img, results)
                
                # Display image with boxes
                st.image(img_with_boxes, channels="BGR", use_column_width=True)
                
                # Store results
                st.session_state.recognition_results = results
                
                # Show success message for marked
                if marked:
                    st.success(f"✅ Marked attendance for {len(marked)} person(s)")
                    for m in marked:
                        st.info(f"✓ {m['name']} - {datetime.now().strftime('%H:%M:%S')}")
    
    with col2:
        st.markdown("### Recognition Results")
        
        if st.session_state.recognition_results:
            for result in st.session_state.recognition_results:
                if result['matched']:
                    if result.get('attendance_marked', False):
                        st.markdown(f"""
                        <div style="padding: 15px; border-left: 4px solid green; background: #f0f9f0; margin: 10px 0; border-radius: 5px;">
                            <strong>✅ {result['name']}</strong><br>
                            <small>Confidence: {result['confidence']*100:.1f}%</small><br>
                            <small style="color: green;">Attendance Marked</small>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="padding: 15px; border-left: 4px solid orange; background: #fff9f0; margin: 10px 0; border-radius: 5px;">
                            <strong>🟠 {result['name']}</strong><br>
                            <small>Confidence: {result['confidence']*100:.1f}%</small><br>
                            <small style="color: orange;">Already Marked Today</small>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="padding: 15px; border-left: 4px solid red; background: #fff0f0; margin: 10px 0; border-radius: 5px;">
                        <strong>❌ Unknown Face</strong><br>
                        <small>No match found</small>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No faces detected yet")
        
        st.markdown("---")
        st.markdown(f"**Total Registered:** {len(st.session_state.face_recognizer.known_face_encodings)}")

# ==================== USERS PAGE ====================

def render_users():
    """Render users list page"""
    st.markdown("## 👥 Registered Users")
    
    if st.session_state.face_recognizer.known_face_data:
        df = pd.DataFrame(st.session_state.face_recognizer.known_face_data)
        st.dataframe(df, use_container_width=True)
        
        # Delete user option
        st.markdown("---")
        st.markdown("### Delete User")
        
        users_to_delete = st.selectbox(
            "Select user to delete",
            options=[f"{d['id']} - {d['name']}" for d in st.session_state.face_recognizer.known_face_data]
        )
        
        if users_to_delete and st.button("🗑️ Delete User", type="primary"):
            user_id = users_to_delete.split(" - ")[0]
            
            # Find index
            for i, data in enumerate(st.session_state.face_recognizer.known_face_data):
                if data['id'] == user_id:
                    # Remove from all lists
                    st.session_state.face_recognizer.known_face_encodings.pop(i)
                    st.session_state.face_recognizer.known_face_names.pop(i)
                    st.session_state.face_recognizer.known_face_ids.pop(i)
                    st.session_state.face_recognizer.known_face_data.pop(i)
                    
                    # Save changes
                    st.session_state.face_recognizer.save_data()
                    
                    st.success(f"Deleted user: {users_to_delete}")
                    add_notification(f"User deleted: {users_to_delete}", "warning")
                    st.rerun()
                    break
    else:
        st.info("No users registered yet")

# ==================== REPORTS PAGE ====================

def render_reports():
    """Render reports page"""
    st.markdown("## 📊 Attendance Reports")
    
    # Date selection
    report_date = st.date_input("Select Date", datetime.now())
    date_str = report_date.strftime("%Y%m%d")
    filename = f"attendance_{date_str}.csv"
    
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        st.dataframe(df, use_container_width=True)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            file_name=f"attendance_{date_str}.csv",
            mime="text/csv"
        )
    else:
        st.info(f"No attendance records found for {report_date.strftime('%Y-%m-%d')}")

# ==================== SETTINGS PAGE ====================

def render_settings():
    """Render settings page"""
    st.markdown("## ⚙️ Settings")
    
    tab1, tab2, tab3 = st.tabs(["Recognition", "Camera", "System"])
    
    with tab1:
        st.markdown("### Recognition Settings")
        
        tolerance = st.slider(
            "Recognition Tolerance",
            min_value=0.3,
            max_value=0.7,
            value=st.session_state.face_recognizer.tolerance,
            step=0.05,
            help="Lower = stricter matching, Higher = looser matching"
        )
        
        st.session_state.face_recognizer.tolerance = tolerance
        
        st.info(f"Current tolerance: {tolerance} - {'Strict' if tolerance < 0.5 else 'Balanced' if tolerance == 0.5 else 'Lenient'}")
    
    with tab2:
        st.markdown("### Camera Settings")
        
        st.toggle("Show Face Guide", value=True)
        st.toggle("Auto Capture", value=True)
        st.toggle("Flip Horizontal", value=True)
    
    with tab3:
        st.markdown("### System Information")
        
        st.json({
            "Total Users": len(st.session_state.face_recognizer.known_face_encodings),
            "Data File": "registered_faces.pkl",
            "Last Updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Status": "Active"
        })

# ==================== MAIN APP ====================

def main():
    """Main application"""
    
    # Sidebar
    with st.sidebar:
        st.title("👤 FRAS")
        st.markdown("---")
        
        if st.session_state.authenticated:
            st.markdown(f"### Welcome, {st.session_state.current_admin['full_name']}")
            st.markdown("---")
            
            # Navigation
            if st.button("🏠 Dashboard", use_container_width=True):
                st.session_state.page = "dashboard"
                st.rerun()
            
            if st.button("📝 Register", use_container_width=True):
                st.session_state.page = "registration"
                st.rerun()
            
            if st.button("✅ Attendance", use_container_width=True):
                st.session_state.page = "attendance"
                st.rerun()
            
            if st.button("👥 Users", use_container_width=True):
                st.session_state.page = "users"
                st.rerun()
            
            if st.button("📊 Reports", use_container_width=True):
                st.session_state.page = "reports"
                st.rerun()
            
            if st.button("⚙️ Settings", use_container_width=True):
                st.session_state.page = "settings"
                st.rerun()
            
            st.markdown("---")
            
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.page = "login"
                st.rerun()
            
            # Show stats
            st.markdown("---")
            stats = st.session_state.face_recognizer.get_stats()
            st.metric("Registered Users", stats['total_users'])
    
    # Main content
    if not st.session_state.authenticated:
        render_login_page()
    else:
        if st.session_state.page == "dashboard":
            render_dashboard()
        elif st.session_state.page == "registration":
            render_registration()
        elif st.session_state.page == "attendance":
            render_attendance()
        elif st.session_state.page == "users":
            render_users()
        elif st.session_state.page == "reports":
            render_reports()
        elif st.session_state.page == "settings":
            render_settings()
        else:
            render_dashboard()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>Face Recognition Attendance System | Real Recognition</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()