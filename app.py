import streamlit as st
import pickle
from PIL import Image
def main():
    page_bg_img="""<style>.stApp{background-image: linear-gradient(120deg, #d4fc79 0%, #96e6a1 100%);}<style>"""
    st.markdown(page_bg_img,unsafe_allow_html=True)
    st.markdown("""
    <style>h1{font-size: 4rem !important;
        font-family: 'Great Vibes', cursive !important;
        color: #FF6B6B !important;
        text-align: center !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1) !important;}
        button[kind="primary"] {background-color: #2196F3 !important; color: white !important;}<style>""",unsafe_allow_html=True)
    st.set_page_config(layout="wide", page_title="FARM PROFIT PREDICTION")
    st.title(":green[🌾 FARM PROFIT PREDICTION 🧑‍🌾]")
    img = Image.open("thumb-1920-605432.jpg")
    if 'reset_count' not in st.session_state:
        st.session_state.reset_count = 0
    if st.button("CLEAR", key="clear_unique"):
        st.session_state.reset_count += 1
        st.rerun()
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(img, width=900)
    encoder = pickle.load(open("encoder_.sav", "rb"))
    Farmer_Type = st.segmented_control("Farmer_Type 🧑🏻‍🌾",options=['Large', 'Small', 'Medium'],key=f'Farmer_Type_{st.session_state.reset_count}')
    Crop_Type=st.segmented_control("Crop_Type 🍌",options=['Wheat', 'Cotton', 'Rice', 'Maize', 'Potato', 'Sugarcane'],key=f'Crop_Type_{st.session_state.reset_count}')
    Season=st.segmented_control("Season ☀️🌧️",options=['Rabi', 'Zaid', 'Kharif'],key=f'Season_{st.session_state.reset_count}')
    Region = st.segmented_control("Region 🗺️", options=['North', 'East', 'West', 'Central', 'South'],key=f'Region_{st.session_state.reset_count}')
    Soil_Type = st.segmented_control("Soil_Type 🟫🌱", options=['Clay', 'Loamy', 'Sandy', 'Silt'],key=f'Soil_Type_{st.session_state.reset_count}')
    Rainfall_mm = st.text_input("Rainfall_mm 🌧️", key=f'Rainfall_mm_{st.session_state.reset_count}')
    Temperature_C = st.text_input("Temperature_C 🌡️ ", key=f'Temperature_C_{st.session_state.reset_count}')
    Area_Hectare = st.text_input("Area_Hectare 📏", key=f'Area_Hectare_{st.session_state.reset_count}')
    Yield_ton_per_hectare = st.text_input("Yield_ton_per_hectare 🍌", key=f'Yield_ton_per_hectare_{st.session_state.reset_count}')
    Total_Production_ton = st.text_input("Total_Production_ton 📊📈", key=f'Total_Production_ton_{st.session_state.reset_count}')
    Seed_Cost_INR = st.text_input("Seed_Cost_INR 💰", key=f'Seed_Cost_INR_{st.session_state.reset_count}')
    Fertilizer_Cost_INR = st.text_input("Fertilizer_Cost_INR 🧪", key=f'Fertilizer_Cost_INR_{st.session_state.reset_count}')
    Pesticide_Cost_INR = st.text_input("Pesticide_Cost_INR 🐛", key=f'Pesticide_Cost_INR_{st.session_state.reset_count}')
    Labor_Cost_INR = st.text_input("Labor_Cost_INR 👷‍♂️", key=f'Labor_Cost_INR_{st.session_state.reset_count}')
    Irrigation_Cost_INR = st.text_input("Irrigation_Cost_INR 💧", key=f'Irrigation_Cost_INR_{st.session_state.reset_count}')
    Total_Cost_INR = st.text_input("Total_Cost_INR 💰💰", key=f'Total_Cost_INR_{st.session_state.reset_count}')
    Market_Price_per_ton_INR = st.text_input("Market_Price_per_ton_INR 💰📈 ", key=f'Market_Price_per_ton_INR_{st.session_state.reset_count}')
    Total_Revenue_INR = st.text_input("Total_Revenue_INR 📈💰", key=f'Total_Revenue_INR_{st.session_state.reset_count}')
    scaler = pickle.load(open("scaler_.sav", "rb"))
    model = pickle.load(open("model_mlr.sav", "rb"))
    if st.button("PREDICT", use_container_width=True, type="primary"):
        ft = encoder[0].transform([Farmer_Type]).item()
        ct = encoder[1].transform([Crop_Type]).item()
        sn = encoder[2].transform([Season]).item()
        rn = encoder[3].transform([Region]).item()
        se = encoder[4].transform([Soil_Type]).item()
        features = [ft,ct,sn,rn,se,Rainfall_mm,Temperature_C,Area_Hectare,Yield_ton_per_hectare,Total_Production_ton,Seed_Cost_INR,
                    Fertilizer_Cost_INR,Pesticide_Cost_INR,Labor_Cost_INR,Irrigation_Cost_INR,Total_Cost_INR,Market_Price_per_ton_INR,
                    Total_Revenue_INR]
        result = model.predict(scaler.transform([features]))[0]
        if result:
            st.metric("💰 Price", f"₹{result:,.0f}")
main()