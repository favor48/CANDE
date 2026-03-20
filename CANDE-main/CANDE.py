import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image
import shap
import matplotlib.pyplot as plt

@st.cache_resource
def load_model():
    try:
        model = joblib.load('system_model.joblib')
        return model
    except:
        return None
    
model = load_model()

st.set_page_config(
    page_title="CANDE",
    page_icon="🔎",
    layout="wide",
)
corr_password = "123ab21"
img = Image.open("image/B.jpg")
img1 = Image.open("image/L.jpg")

tab1, tab2 = st.tabs(["User1", "Admin"])
with tab1:
    st.markdown("""
                <style>
                .stImage img {
                border-radius:50%;
                width: 200px;
                height: 200px;
                object-fit: cover;
                border: 3px solid white;
                box-shadow: 0 4px 8px rgba(0,0,0,0.1);
                }
                .admin-badge {
                background-color: #ff2b2b
                color:white;
                padding:2px 8px
                border-radius: 12px
                font-size: 10px
                margin-left: 10px
                }
                </style>
                """, unsafe_allow_html=True)

    if "attempts" not in st.session_state:
        st.session_state.attempts = 0
    if "authenticated" not in st.session_state:
        st.session_state.authenticated=False

    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        st.image(img1)
        st.markdown("<h1 style='text-align:center;'>User</h1>", unsafe_allow_html=True)

    if  not st.session_state.authenticated:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            password = st.text_input("Password", type="password")
            log = st.button("Login")

            if log:
                if password == corr_password:
                    st.session_state.authenticated=True
                    st.success("Access granted")
                    st.rerun()
                else:
                    st.session_state.attempts +=1
                    st.error("incorrect password")
                    st.write(f"Attempts: {st.session_state.attempts}")

    if st.session_state.authenticated:
        st.markdown("<h1 style='text-align:center; color:purple'>Computer System</h1>", unsafe_allow_html=True)
        st.subheader("Determinig factors")

        if model is None:
            st.error("Model not found. Please make sure 'system_model.joblib' is in the correct directory.")
            st.stop()

        def get_user_inputs():
            col1, col2 = st.columns(2) 
            with col1:
                Login_Attempts_Per_Hour = st.selectbox('Login Attempts Per Hour (LAPH)', st.session_state.attempts, help="Number of login attempts per hour")
                CPU_Usage_Percent = st.slider('CPU Usage Percent (CUP)', 5.1, 100.0, 7.0, help="CPU Usage Percent")
                Data_Transfer_MB = st.slider('Data Transfer MB (DT)', 0.5, 2177.0, 100.1, help="Data Transfer MB")
            with col2:
                Access_Hour = st.slider('Access Hour (AH)', 0, 23, 12, help="Access Hour")
                Active_Sessions = st.slider('Active Sessions (AS)', 1, 50, 5, help="Active Sessions")
                Error_Count = st.slider('Error Count (EC)', 0, 14, 2, help="Error Count")

            data = {
                'Login_Attempts_Per_Hour': Login_Attempts_Per_Hour,
                'CPU_Usage_Percent': CPU_Usage_Percent,
                'Data_Transfer_MB': Data_Transfer_MB,
                'Access_Hour': Access_Hour,
                'Active_Sessions': Active_Sessions,
                'Error_Count': Error_Count
            }
            return data

        with st.form(key="prediction_form"):
            input_data = get_user_inputs()

            input_df = pd.DataFrame([input_data])
                
            st.markdown("<h2 style='text-align:center'>Current Values</h2>", unsafe_allow_html=True)
            st.dataframe(input_df, use_container_width=True)

            bot = st.form_submit_button("Predict", type="primary", use_container_width=True)

            if bot:

                x_pred = pd.DataFrame([input_data])

                try:
                    st.session_state.prediction = model.predict(x_pred)[0]
                    #predicted_label = prediction[0]
                    
                    if st.session_state.prediction == 1:
                        result, color, icon = "Normal", "green", "✔"
                    else:
                        result, color, icon = "Suspicious actions on DC0001", "#d70000", "⚠"

                    st.markdown(f"""
                    <div style='padding: 20px; border-radius: 10px; background-color: #1e1e1e; text-align: center; margin-top: 20px'>
                        <h3>Prediction Result</h3>
                        <h2 style='color: {color};'>{icon} {result}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                    st.write("---")
                    st.subheader("Feature Impact (SHAP Analysis)")
                    
                    # Create explainer
                    explainer = shap.Explainer(model)
                    shap_values = explainer(input_df)

                    # Calculate local importance as percentages
                    # We use absolute values to show magnitude of impact
                    abs_shap_values = np.abs(shap_values.values[0])
                    total_abs_impact = np.sum(abs_shap_values)
                    
                    if total_abs_impact > 0:
                        impact_percentages = (abs_shap_values / total_abs_impact) * 100
                    else:
                        impact_percentages = abs_shap_values

                    # Create Importance DataFrame
                    importance_df = pd.DataFrame({
                        'Feature': input_df.columns,
                        'Impact (%)': impact_percentages
                    }).sort_values(by='Impact (%)', ascending=False)

                    # Display Chart and Table
                    col_chart, col_table = st.columns([2, 1])
                    with col_chart:
                        st.bar_chart(importance_df.set_index('Feature'))
                    with col_table:
                        st.dataframe(importance_df.style.format({'Impact (%)': '{:.2f}%'}))

                    if st.session_state.prediction == -1:
                        st.warning("**Potential anomaly detected. Review the highest-impact features above.**")

                except Exception as e:
                    st.error(f"Prediction error: {e}")

        st.divider()
        col1,col2,col3,col4,col5 =st.columns([4,1,1,1,1])
        with col5:  
            if st.button("logout"):
                st.session_state.authenticated = False
with tab2:
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        st.image(img)
        st.markdown("<h1 style='text-align:center;'>Admin</h1>", unsafe_allow_html=True)

    col1,col2,col3 = st.columns([1, 4, 1])
    with col2:
        st.markdown("<h2 style='text-align:center; color:gray'>System users And Status</h2>", unsafe_allow_html=True)
        st.divider()
   
        if st.session_state.prediction == 1:
            st.subheader("User1") 
            st.markdown("<h3 style='color:green'>Normal</h3>", unsafe_allow_html=True)
            st.divider()
        else:
            st.subheader("User1")
            st.markdown("<h4 style='color:#d70000'>⚠ Detected suspicious actions on DC0001</h4>", unsafe_allow_html=True)
        st.subheader("User2")
        st.markdown("<h3 style='color:green'>Normal</h3>", unsafe_allow_html=True)
        st.subheader("User2")
        st.markdown("<h3 style='color:green'>Normal</h3>", unsafe_allow_html=True)
