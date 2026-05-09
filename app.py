import streamlit as st

st.set_page_config(page_title="CSV Data Analying Tool")
st.title("CSV Data Analying Tool!......")
st.subheader("I can help you in performing Data Analysis on the CSV File ")

# update CSV file 
pdf = st.file_uploader("Upload CSV files here", type=["CSV"], accept_multiple_files=True)

submit=st.button("Analyze Data")

if submit:
    st.write("Response")