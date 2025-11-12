import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
import altair as alt
import plotly.express as px
import time # Added for AI summary spinner
import re # Added for AI Bot

# Set plot style
sns.set_style('whitegrid')

@st.cache_data
def load_and_preprocess(file):
    """
    Loads the uploaded CSV file, performs preprocessing, 
    and captures the df.info() output.
    """
    try:
        df = pd.read_csv(file)
        
        # --- Data Preprocessing for NEW Dataset ---
        # Drop id
        if 'id' in df.columns:
            df.drop('id', axis=1, inplace=True)
            
        # Drop duplicates
        df.drop_duplicates(inplace=True)
        
        # 'year' is already a numerical feature, no date conversion needed.
        
        # Capture df.info()
        buffer = StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()
        
        return df, info_str
    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None, None

def show_overview(df, info_str):
    """Displays the Dataset Overview page."""
    st.header("Dataset Overview")
    
    st.subheader("First 5 Rows")
    st.dataframe(df.head())
    
    st.subheader("Dataset Info")
    st.code(info_str)
    
    st.subheader("Descriptive Statistics (Numerical)")
    st.dataframe(df.describe(include=['float64', 'int64']))
    
    st.subheader("Descriptive Statistics (Categorical)")
    st.dataframe(df.describe(include=['object']))
    
    st.subheader("Missing Values")
    missing_df = df.isnull().sum().to_frame(name='Missing Count')
    st.dataframe(missing_df)

def show_eda(df_filtered, df_unfiltered):
    """
    Displays the Exploratory Data Analysis page.
    Uses df_filtered for most plots, but df_unfiltered for global plots.
    """
    st.header("Exploratory Data Analysis")
    st.write("Displaying plots for the selected filters. Treemap shows all data.")

    # --- Correlation Heatmap ---
    st.subheader("Correlation Heatmap (Numerical Features)")
    try:
        numerical_features = df_filtered.select_dtypes(include=['float64', 'int64'])
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(numerical_features.corr(), annot=True, cmap='coolwarm', ax=ax, fmt='.2f')
        st.pyplot(fig)
    except Exception as e:
        st.warning(f"Could not generate Correlation Heatmap: {e}")
        
    # --- Interactive Treemap (Uses unfiltered data) ---
    st.subheader("Interactive Treemap of Total Deposits")
    st.write("Drill down by Bank Group, Population Group, and State. (Uses all data, ignores filters)")
    try:
        treemap_data = df_unfiltered.groupby(['bank_group', 'population_group', 'state_name'])['deposits'].sum().reset_index()
        fig_tree = px.treemap(treemap_data, 
                         path=[px.Constant("All Deposits"), 'bank_group', 'population_group', 'state_name'], 
                         values='deposits', 
                         title="Deposits Breakdown by Group, Population, and State",
                         hover_data={'deposits': ':.2f'})
        fig_tree.update_layout(margin = dict(t=50, l=25, r=25, b=25))
        st.plotly_chart(fig_tree, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate Treemap: {e}")


    # --- Histograms (Uses filtered data) ---
    st.subheader("Histograms for Numerical Features")
    try:
        numerical_df = df_filtered.select_dtypes(include=['float64', 'int64'])
        for col in numerical_df.columns:
            chart = alt.Chart(df_filtered).mark_bar().encode(
                alt.X(col, bin=True),
                y='count()',
                tooltip=[alt.X(col, bin=True), 'count()']
            ).properties(
                title=f"Histogram of {col}"
            ).interactive()
            st.altair_chart(chart, use_container_width=True)
            
    except Exception as e:
        st.warning(f"Could not generate Histograms: {e}")

    # --- Average Deposits by Bank Group (Uses filtered data) ---
    st.subheader("Average Deposits by Bank Group")
    try:
        avg_deposits = df_filtered.groupby('bank_group')['deposits'].mean().reset_index()
        chart = alt.Chart(avg_deposits).mark_bar().encode(
            x=alt.X('deposits', title='Average Deposits (₹)'),
            y=alt.Y('bank_group', title='Bank Group', sort='-x'),
            tooltip=['bank_group', alt.Tooltip('deposits', format=',.2f')]
        ).properties(
            title='Average Deposits by Bank Group'
        ).interactive()
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate 'Bank Group' Bar Chart: {e}")
        
    # --- Average Deposits by Population Group (Uses filtered data) ---
    st.subheader("Average Deposits by Population Group")
    try:
        avg_pop_deposits = df_filtered.groupby('population_group')['deposits'].mean().reset_index()
        chart = alt.Chart(avg_pop_deposits).mark_bar().encode(
            x=alt.X('deposits', title='Average Deposits (₹)'),
            y=alt.Y('population_group', title='Population Group', sort='-x'),
            tooltip=['population_group', alt.Tooltip('deposits', format=',.2f')]
        ).properties(
            title='Average Deposits by Population Group'
        ).interactive()
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate 'Population Group' Bar Chart: {e}")
        
    # --- Top 10 States by Total Deposits (Uses UNFILTERED data) ---
    if len(df_filtered['state_name'].unique()) > 10:
        st.subheader("Top 10 States by Total Deposits")
        try:
            top_10_states = df_unfiltered.groupby('state_name')['deposits'].sum().nlargest(10).reset_index()
            chart = alt.Chart(top_10_states).mark_bar().encode(
                x=alt.X('deposits', title='Total Deposits (₹)'),
                y=alt.Y('state_name', title='State', sort='-x'),
                tooltip=['state_name', alt.Tooltip('deposits', format=',.2f')]
            ).properties(
                title='Top 10 States by Total Deposits (All Data)'
            ).interactive()
            st.altair_chart(chart, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate 'Top 10 States' Bar Chart: {e}")

    # --- Total Deposits Over Time (Uses filtered data) ---
    st.subheader("Total Deposits Over Time (by Year)")
    try:
        deposits_time = df_filtered.groupby('year')['deposits'].sum().reset_index()
        chart = alt.Chart(deposits_time).mark_line(point=True).encode(
            x=alt.X('year:O', title='Year'), # 'O' for Ordinal to treat year as category
            y=alt.Y('deposits', title='Total Deposits (₹)'),
            tooltip=['year', alt.Tooltip('deposits', format=',.2f')]
        ).properties(
            title='Total Deposits Over Time'
        ).interactive()
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate Line Plot: {e}")

def show_modeling(df):
    """
    Displays the Model Training & Evaluation page.
    Trains on a split of the full (unfiltered) dataset.
    """
    st.header("Machine Learning Models")
    st.info("Models are trained on an 80/20 split of the data each time this page is loaded.")
    
    # Create a copy to avoid modifying the cached dataframe
    df_model = df.copy()

    # --- 1. Classification Model ---
    st.subheader("1. Classification: Predicting Population Group")
    st.write("Predicting `population_group` based on numerical features.")
    try:
        # Prepare data
        numerical_features_cl = df_model.select_dtypes(include=['int64', 'float64']).columns.drop('deposits')
        X_cl = df_model[numerical_features_cl]
        y_cl = df_model['population_group']
        
        le = LabelEncoder()
        y_cl_encoded = le.fit_transform(y_cl)
        
        scaler_cl = StandardScaler()
        X_cl_scaled = scaler_cl.fit_transform(X_cl)
        
        X_train_cl, X_test_cl, y_train_cl, y_test_cl = train_test_split(
            X_cl_scaled, y_cl_encoded, test_size=0.2, random_state=42, stratify=y_cl_encoded
        )
        
        # Train model
        log_reg = LogisticRegression(max_iter=1000, random_state=42)
        log_reg.fit(X_train_cl, y_train_cl)
        y_pred_cl = log_reg.predict(X_test_cl)
        
        # Display metrics
        st.write(f"**Model:** Logistic Regression")
        st.write(f"**Accuracy:** {accuracy_score(y_test_cl, y_pred_cl):.4f}")
        
        st.subheader("Classification Report")
        st.code(classification_report(y_test_cl, y_pred_cl, target_names=le.classes_, zero_division=0))
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test_cl, y_pred_cl)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Error during Classification Modeling: {e}")

    st.markdown("---")

    # --- 2. Regression Models ---
    st.subheader("2. Regression: Predicting Deposits")
    st.write("Predicting `deposits` (in ₹) based on all other features. (Trains on 80/20 split)")
    try:
        # Prepare data
        # Drop state_code (redundant with state_name)
        # KEEPING district_name for modeling now
        df_reg = df_model.drop(['state_code'], axis=1)
        
        X_reg = df_reg.drop('deposits', axis=1)
        y_reg = df_reg['deposits']
        
        numerical_cols_reg = X_reg.select_dtypes(include=['int64', 'float64']).columns
        categorical_cols_reg = X_reg.select_dtypes(include=['object']).columns
        
        # Create the preprocessing pipeline
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols_reg),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols_reg)
            ],
            remainder='passthrough'
        )
        
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )
        
        # Apply preprocessing
        X_train_reg_processed = preprocessor.fit_transform(X_train_reg)
        X_test_reg_processed = preprocessor.transform(X_test_reg)
        
        # --- Model 2a: Linear Regression ---
        st.write("**Model: Linear Regression**")
        lr_model = LinearRegression()
        lr_model.fit(X_train_reg_processed, y_train_reg)
        y_pred_lr = lr_model.predict(X_test_reg_processed)
        
        st.write(f"Mean Squared Error (MSE): {mean_squared_error(y_test_reg, y_pred_lr):.4f}")
        st.write(f"R-squared (R2): {r2_score(y_test_reg, y_pred_lr):.4f}")

        # --- Model 2b: Random Forest Regressor ---
        st.write("**Model: Random Forest Regressor**")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_reg_processed, y_train_reg)
        y_pred_rf = rf_model.predict(X_test_reg_processed)
        
        st.write(f"Mean Squared Error (MSE): {mean_squared_error(y_test_reg, y_pred_rf):.4f}")
        st.write(f"R-squared (R2): {r2_score(y_test_reg, y_pred_rf):.4f}")
        
        # --- Actual vs. Predicted Plot ---
        st.subheader("Random Forest: Actual vs. Predicted Deposits (₹)")
        plot_df = pd.DataFrame({'Actual': y_test_reg, 'Predicted': y_pred_rf})
        
        chart = alt.Chart(plot_df).mark_circle(opacity=0.5).encode(
            x=alt.X('Actual', title='Actual Deposits (₹)'),
            y=alt.Y('Predicted', title='Predicted Deposits (₹)'),
            tooltip=[alt.Tooltip('Actual', format=',.2f'), alt.Tooltip('Predicted', format=',.2f')]
        ).properties(
            title='Actual vs. Predicted Deposits'
        ).interactive()
        
        line = alt.Chart(pd.DataFrame({'x': [y_test_reg.min(), y_test_reg.max()], 'y': [y_test_reg.min(), y_test_reg.max()]})).mark_line(color='red', strokeDash=[3,3]).encode(x='x', y='y')
        
        st.altair_chart(chart + line, use_container_width=True)
        
        # --- NEW: Feature Importance Plot ---
        st.subheader("Random Forest: Feature Importance")
        st.write("Which features does the model use most to make predictions?")
        
        # Get feature names from preprocessor
        try:
            ohe_categories = preprocessor.named_transformers_['cat'].categories_
            new_ohe_features = [f"{col}_{cat}" for i, col in enumerate(categorical_cols_reg) for cat in ohe_categories[i]]
            all_feature_names = numerical_cols_reg.tolist() + new_ohe_features
            
            # Create importance dataframe
            importances = rf_model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': all_feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            # Display top 20 features
            st.write("Top 20 Most Important Features:")
            top_20_features = feature_importance_df.head(20)
            
            # Plot with Altair
            chart_imp = alt.Chart(top_20_features).mark_bar().encode(
                x=alt.X('Importance', title='Importance'),
                y=alt.Y('Feature', title='Feature', sort='-x'),
                tooltip=['Feature', 'Importance']
            ).properties(
                title='Top 20 Feature Importances'
            ).interactive()
            st.altair_chart(chart_imp, use_container_width=True)
            
        except Exception as e:
            st.warning(f"Could not generate feature importance plot: {e}")

    except Exception as e:
        st.error(f"Error during Regression Modeling: {e}")

# --- Function to train and cache the prediction model ---
@st.cache_resource
def get_prediction_model(df):
    """
    Trains and caches the preprocessor and RF model on the ENTIRE dataset
    for use in the prediction page.
    """
    # This st.spinner will ONLY show inside the "Predict Deposits" page
    with st.spinner("Training prediction model... This runs once and is then cached."):
        df_model = df.copy()
        # Drop state_code (redundant with state_name)
        df_reg = df_model.drop(['state_code'], axis=1)
        
        X_reg = df_reg.drop('deposits', axis=1)
        y_reg = df_reg['deposits']
        
        numerical_cols_reg = X_reg.select_dtypes(include=['int64', 'float64']).columns
        categorical_cols_reg = X_reg.select_dtypes(include=['object']).columns
        
        # Create the preprocessing pipeline
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols_reg),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols_reg)
            ],
            remainder='passthrough'
        )
        
        # Fit the preprocessor
        X_reg_processed = preprocessor.fit_transform(X_reg)
        
        # Train RF model - OPTIMIZED for speed
        rf_model = RandomForestRegressor(
            n_estimators=50,  # Reduced from 100 for faster training
            random_state=42, 
            n_jobs=-1,
            max_depth=20 # Added max_depth to prevent overfitting and speed up
        )
        rf_model.fit(X_reg_processed, y_reg)
        
        return preprocessor, rf_model, numerical_cols_reg, categorical_cols_reg

# --- Prediction Page Function ---
def show_prediction(df, preprocessor, model, numerical_cols, categorical_cols, deposit_stats):
    st.header("Predict Deposits")
    st.write("Use the trained Random Forest model to predict deposits (in ₹) for a new scenario.")
    
    input_data = {}
    
    # Create columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Categorical Features")
        
        # --- CASCADING DROPDOWN LOGIC ---
        # 1. State Dropdown
        state_options = sorted(df['state_name'].unique().tolist())
        state_selection = st.selectbox("Select state_name", state_options, key="pred_state_name")
        input_data['state_name'] = state_selection
        
        # 2. District Dropdown (depends on state)
        district_options = sorted(df[df['state_name'] == state_selection]['district_name'].unique().tolist())
        district_selection = st.selectbox("Select district_name", district_options, key="pred_district_name")
        input_data['district_name'] = district_selection
        # --- END CASCADING LOGIC ---

        # 3. Other Categorical Dropdowns
        # Get remaining categorical columns
        other_cat_cols = [
            col for col in sorted(categorical_cols.tolist()) 
            if col not in ['state_name', 'district_name']
        ]
        
        for col in other_cat_cols:
            options = sorted(df[col].unique().tolist())
            input_data[col] = st.selectbox(f"Select {col}", options, key=f"pred_{col}")
    
    with col2:
        st.subheader("Numerical Features")
        for col in sorted(numerical_cols.tolist()):
            if col == 'year':
                default_val = int(df['year'].max())
                input_data[col] = st.number_input(f"Enter {col}", min_value=2000, max_value=2030, value=default_val, key=f"pred_{col}")
            else:
                default_val = float(df[col].mean())
                input_data[col] = st.number_input(f"Enter {col}", value=default_val, format="%.2f", key=f"pred_{col}")
    
    st.markdown("---")
    
    if st.button("Predict Deposits", type="primary", use_container_width=True):
        try:
            # Create DataFrame from input
            input_df = pd.DataFrame([input_data])
            
            # Transform the input data
            input_processed = preprocessor.transform(input_df)
            
            # Make prediction
            prediction = model.predict(input_processed)[0] # Get single value
            
            # --- UPDATED: Added Rupee Symbol ---
            st.success(f"### Predicted Deposits: **₹{prediction:,.2f}**")
            
            # --- NEW: AI/Smart Summary ---
            with st.spinner("Generating AI Summary..."):
                time.sleep(1) # Simulate thinking
                
                # Compare to mean
                if prediction > (deposit_stats['mean'] * 2):
                    relative_amount = f"**significantly higher** than the dataset average (₹{deposit_stats['mean']:,.2f})"
                elif prediction > deposit_stats['mean']:
                    relative_amount = f"**higher** than the dataset average (₹{deposit_stats['mean']:,.2f})"
                elif prediction < (deposit_stats['mean'] * 0.5):
                    relative_amount = f"**significantly lower** than the dataset average (₹{deposit_stats['mean']:,.2f})"
                else:
                    relative_amount = f"**around** the dataset average (₹{deposit_stats['mean']:,.2f})"

                # Key factor
                pop_group = input_data['population_group']
                if pop_group in ['Metropolitan', 'Urban']:
                    key_factor_text = f"This value is in line with expectations for a densely populated **'{pop_group}'** area."
                else:
                    key_factor_text = f"This is a notable prediction, especially for a **'{pop_group}'** area."
                
                summary_text = f"""
                **AI-Generated Summary:**
                
                The predicted deposit of **₹{prediction:,.2f}** is **{relative_amount}**.
                
                {key_factor_text} This prediction for **{input_data['district_name']}, {input_data['state_name']}** under the **{input_data['bank_group']}** suggests a strong banking presence.
                """
                st.info(summary_text)

        except Exception as e:
            st.error(f"Error during prediction: {e}")

# --- NEW: AI Bot Function ---
def parse_query(df, query):
    """
    A simple rule-based parser for natural language questions.
    """
    query = query.lower().strip()
    
    # Get lists of known states and bank groups for matching
    all_states = [s.lower() for s in df['state_name'].unique()]
    all_banks = [b.lower() for b in df['bank_group'].unique()]
    
    # --- Pattern 1: Total deposit for [State] ---
    match = re.search(r"total deposit for ([\w\s]+)", query)
    if match:
        entity_name = match.group(1).strip()
        if entity_name in all_states:
            total = df[df['state_name'].str.lower() == entity_name]['deposits'].sum()
            return f"The total deposits for **{entity_name.title()}** are **₹{total:,.2f}**."
        
    # --- Pattern 2: Average deposit for [Bank Group] ---
    match = re.search(r"average deposit for ([\w\s]+)", query)
    if match:
        entity_name = match.group(1).strip()
        if entity_name in all_banks:
            avg = df[df['bank_group'].str.lower() == entity_name]['deposits'].mean()
            return f"The average deposit for **{entity_name.title()}** is **₹{avg:,.2f}**."

    # --- Pattern 3: How many unique districts in [State] ---
    match = re.search(r"how many unique districts in ([\w\s]+)", query)
    if match:
        entity_name = match.group(1).strip().replace('?', '')
        if entity_name in all_states:
            count = df[df['state_name'].str.lower() == entity_name]['district_name'].nunique()
            return f"There are **{count}** unique districts recorded for **{entity_name.title()}**."
            
    # --- Pattern 4: Total deposits in [Year] ---
    match = re.search(r"total deposits in (\d{4})", query)
    if match:
        year = int(match.group(1))
        if year in df['year'].unique():
            total = df[df['year'] == year]['deposits'].sum()
            return f"The total deposits for the year **{year}** were **₹{total:,.2f}**."

    # --- Fallback ---
    return None

def show_data_bot(df):
    """
    Displays the AI Bot Q&A page.
    """
    st.header("Data Q&A (AI Bot)")
    st.info("Ask simple questions about the dataset. Try formats like:\n"
            "- *What is the total deposit for Gujarat?*\n"
            "- *Average deposit for Private Sector Banks*\n"
"            - *How many unique districts in West Bengal?*\n"
            "- *Total deposits in 2017?*")

    query = st.text_input("Ask your question:", key="data_bot_query")

    if st.button("Get Answer", key="data_bot_submit", type="primary", use_container_width=True):
        if query:
            with st.spinner("AI Bot is thinking..."):
                time.sleep(1) # Simulate thinking
                answer = parse_query(df, query)
                
                if answer:
                    st.success(answer)
                else:
                    st.warning("Sorry, I couldn't understand that question. Please try one of the suggested formats.")
        else:
            st.warning("Please ask a question.")


# --- Main App Structure ---
st.set_page_config(layout="wide")
st.title("Bank Deposits Analysis & Modeling Dashboard")
st.markdown("Analyze bank deposits across India and predict future deposit amounts.")

st.sidebar.title("Navigation")

# Use the file uploader with the correct file name
uploaded_file = st.sidebar.file_uploader("Upload 'bankgroup-wise-deposits.csv'", type=["csv"])

if uploaded_file is None:
    st.info("Please upload your `bankgroup-wise-deposits.csv` file using the sidebar.")
else:
    # This part is fast
    df, info_str = load_and_preprocess(uploaded_file)
    
    if df is not None:
        st.sidebar.success("File Uploaded Successfully!")
        
        # --- Sidebar Filters ---
        st.sidebar.header("Global Filters")
        st.sidebar.write("Filters apply to 'Overview' and 'EDA' pages.")
        
        state_list = ["All States"] + sorted(df['state_name'].unique().tolist())
        state_filter = st.sidebar.selectbox("Filter by State", state_list)

        bank_list = ["All Bank Groups"] + sorted(df['bank_group'].unique().tolist())
        bank_filter = st.sidebar.selectbox("Filter by Bank Group", bank_list)

        # Apply filters
        df_filtered = df.copy()
        if state_filter != "All States":
            df_filtered = df_filtered[df_filtered['state_name'] == state_filter]
        if bank_filter != "All Bank Groups":
            df_filtered = df_filtered[df_filtered['bank_group'] == bank_filter]
            
        # --- NEW: Calculate stats for AI Summary ---
        deposit_stats = {
            'mean': df['deposits'].mean(),
            'max': df['deposits'].max(),
            'min': df['deposits'].min()
        }
            
        # --- Page Navigation ---
        st.sidebar.header("App Pages")
        page = st.sidebar.radio(
            "Go to",
            ["Dataset Overview", "Exploratory Data Analysis", "Model Training & Evaluation", "Predict Deposits", "Data Q&A (AI Bot)"]
        )

        # --- MODEL TRAINING IS MOVED ---
        # The app no longer trains the big model here.

        if page == "Dataset Overview":
            show_overview(df_filtered, info_str) # Pass filtered data
        elif page == "Exploratory Data Analysis":
            show_eda(df_filtered, df) # Pass filtered and unfiltered
        elif page == "Model Training & Evaluation":
            show_modeling(df) # Pass full dataset for training split
        elif page == "Predict Deposits":
            # --- MODEL IS TRAINED *HERE* ---
            # It will only run ONCE when this page is first clicked.
            # The @st.cache_resource will save it after that.
            pred_preprocessor, pred_model, num_cols, cat_cols = get_prediction_model(df)
            
            # Pass the trained model and stats to the page
            show_prediction(df, pred_preprocessor, pred_model, num_cols, cat_cols, deposit_stats)
        elif page == "Data Q&A (AI Bot)":
            show_data_bot(df) # Pass the full, unfiltered dataframe

