import streamlit as st
import pickle
import pandas as pd
import os

# Page Config
st.set_page_config(page_title="BBL Win Predictor", layout="centered")

# Load Models
model_path_1 = 'f:/BIg bash league ML predicyion/pipe_inning1.pkl'
model_path_2 = 'f:/BIg bash league ML predicyion/pipe_inning2.pkl'

@st.cache_resource
def load_models():
    m1 = None
    m2 = None
    if os.path.exists(model_path_1):
        m1 = pickle.load(open(model_path_1, 'rb'))
    if os.path.exists(model_path_2):
        m2 = pickle.load(open(model_path_2, 'rb'))
    return m1, m2

pipe1, pipe2 = load_models()

# Title
st.title("BBL Win Probability Predictor")
st.caption("Built by Tarun Kaushik")

if pipe1 is None or pipe2 is None:
    st.error("Model files not found. Please run 'train_probability_model.py' first.")
    st.stop()

# --- UI Inputs ---
inning_option = st.radio("Select Innings", ["1st Innings", "2nd Innings (Chase)"], horizontal=True)

col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Batting Team', sorted([
        'Adelaide Strikers', 'Brisbane Heat', 'Hobart Hurricanes', 
        'Melbourne Renegades', 'Melbourne Stars', 'Perth Scorchers', 
        'Sydney Sixers', 'Sydney Thunder'
    ]))

with col2:
    bowling_team = st.selectbox('Bowling Team', sorted([
        'Adelaide Strikers', 'Brisbane Heat', 'Hobart Hurricanes', 
        'Melbourne Renegades', 'Melbourne Stars', 'Perth Scorchers', 
        'Sydney Sixers', 'Sydney Thunder'
    ]))

selected_city = st.selectbox('Select Venue (City)', sorted([
    'Adelaide', 'Brisbane', 'Canberra', 'Coffs Harbour', 'Geelong', 
    'Gold Coast', 'Hobart', 'Launceston', 'Melbourne', 'Perth', 
    'Sydney', 'Alice Springs'
]))

# Target Input (Only for 2nd Innings)
target = 0
if inning_option == "2nd Innings (Chase)":
    target = st.number_input('Target', min_value=0, value=160)

col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input('Current Score', min_value=0, value=80)
with col4:
    wickets = st.number_input('Wickets Out', min_value=0, max_value=10, value=2)
with col5:
    overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0, value=10.0, step=0.1)

st.markdown("### Momentum (Last 5 Overs)")
col6, col7 = st.columns(2)
with col6:
    runs_last_5 = st.number_input('Runs in last 5 overs', min_value=0, value=40)
with col7:
    wickets_last_5 = st.number_input('Wickets in last 5 overs', min_value=0, max_value=10, value=1)

# --- Prediction Logic ---
if st.button('Find Win Probability'):
    
    # Common Features
    balls_left = 120 - (overs * 6)
    wickets_left = 10 - wickets
    
    if balls_left <= 0:
        balls_left = 1 # Edge case
    
    prob = 0
    
    try:
        if inning_option == "1st Innings":
            # Model 1 Features: Batting Team, Bowling Team, City, Current Score, Wickets Left, Balls Left, Runs Last 5, Wickets Last 5
            input_df = pd.DataFrame({
                'batting_team': [batting_team],
                'bowling_team': [bowling_team],
                'city': [selected_city],
                'current_score': [score],
                'wickets_left': [wickets_left],
                'balls_left': [balls_left],
                'runs_last_5': [runs_last_5],
                'wickets_last_5': [wickets_last_5]
            })
            prob = pipe1.predict_proba(input_df)[0][1]
            
        else:
            # Model 2 Features: Batting Team, Bowling Team, City, Runs Left, Balls Left, Wickets Left, Target, CRR, RRR, Runs Last 5, Wickets Last 5
            runs_left = target - score
            crr = score / overs if overs > 0 else 0
            rrr = (runs_left * 6) / balls_left
            
            input_df = pd.DataFrame({
                'batting_team': [batting_team],
                'bowling_team': [bowling_team],
                'city': [selected_city],
                'runs_left': [runs_left],
                'balls_left': [balls_left],
                'wickets_left': [wickets_left],
                'total_runs_target': [target],
                'crr': [crr],
                'rrr': [rrr],
                'runs_last_5': [runs_last_5],
                'wickets_last_5': [wickets_last_5]
            })
            prob = pipe2.predict_proba(input_df)[0][1]

        loss_prob = 1 - prob
        
        st.header("Win Probability")
        st.write(f"**{batting_team}**: {prob*100:.1f}%")
        st.write(f"**{bowling_team}**: {loss_prob*100:.1f}%")
        
        # Simple Bar Chart
        chart_data = pd.DataFrame({
            'Team': [batting_team, bowling_team],
            'Probability': [prob, loss_prob]
        })
        
        st.bar_chart(chart_data.set_index('Team'))
        
    except Exception as e:
        st.error(f"Error in prediction: {e}")
