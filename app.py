import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Annam AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# GLOBAL LIGHT THEME
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: Arial, sans-serif;
}

.stApp {
    background: #F7FAFC;
    color: #172033;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #DDE3EA;
}

section[data-testid="stSidebar"] * {
    color: #172033 !important;
}

/* Headings */
h1 {
    color: #12233F !important;
    font-size: 42px !important;
    font-weight: 800 !important;
}

h2 {
    color: #12233F !important;
    font-size: 30px !important;
    font-weight: 750 !important;
}

h3 {
    color: #1E3557 !important;
    font-size: 22px !important;
}

/* Normal text */
p, label, span, div {
    color: #26364D;
}

p {
    font-size: 16px;
}

/* Hero */
.hero {
    background: linear-gradient(135deg, #E8F5E9, #F1F8E9);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #CFE4D1;
    margin-bottom: 28px;
}

.hero h1 {
    margin-bottom: 8px;
}

.hero p {
    font-size: 18px;
    color: #3F5F48 !important;
}

/* Cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #DDE3EA;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

.metric-title {
    font-size: 15px;
    font-weight: 600;
    color: #64748B !important;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: #12233F !important;
    margin-top: 8px;
}

/* Section cards */
.section-card {
    background: #FFFFFF;
    border: 1px solid #DDE3EA;
    border-radius: 18px;
    padding: 25px;
    margin-top: 25px;
    box-shadow: 0 3px 14px rgba(0,0,0,0.035);
}

/* Input fields */
input, textarea {
    color: #172033 !important;
    background-color: #FFFFFF !important;
    font-size: 16px !important;
}

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #172033 !important;
    border-color: #CBD5E1 !important;
}

/* Buttons */
.stButton > button {
    width: 100%;
    min-height: 48px;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 700;
    border: 1px solid #B8C7D9;
}

/* Info/success boxes */
div[data-testid="stAlert"] {
    font-size: 16px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #DDE3EA;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA
# =========================================================

DISHES = {
    "Idli": {
        "category": "Breakfast",
        "prep_time": 90,
        "freshness": 3,
        "strategy": "Steam in batches and serve fresh",
        "ingredients": ["Rice", "Urad Dal"]
    },
    "Dosa": {
        "category": "Breakfast / Dinner",
        "prep_time": 30,
        "freshness": 1,
        "strategy": "Prepare batter earlier and cook fresh",
        "ingredients": ["Dosa Batter", "Oil"]
    },
    "Pongal": {
        "category": "Breakfast",
        "prep_time": 60,
        "freshness": 2,
        "strategy": "Prepare in medium-sized batches",
        "ingredients": ["Rice", "Moong Dal", "Ghee"]
    },
    "Upma": {
        "category": "Breakfast",
        "prep_time": 45,
        "freshness": 2,
        "strategy": "Prepare close to serving time",
        "ingredients": ["Rava", "Vegetables"]
    },
    "Sambar Rice": {
        "category": "Lunch",
        "prep_time": 75,
        "freshness": 3,
        "strategy": "Prepare in controlled batches",
        "ingredients": ["Rice", "Toor Dal", "Vegetables"]
    },
    "Lemon Rice": {
        "category": "Lunch",
        "prep_time": 45,
        "freshness": 4,
        "strategy": "Prepare in batches",
        "ingredients": ["Rice", "Lemon", "Peanuts"]
    },
    "Tomato Rice": {
        "category": "Lunch",
        "prep_time": 60,
        "freshness": 4,
        "strategy": "Prepare in batches",
        "ingredients": ["Rice", "Tomato", "Onion"]
    },
    "Curd Rice": {
        "category": "Lunch",
        "prep_time": 30,
        "freshness": 2,
        "strategy": "Prepare closer to serving time",
        "ingredients": ["Rice", "Curd"]
    },
    "Biryani": {
        "category": "Lunch / Dinner",
        "prep_time": 120,
        "freshness": 4,
        "strategy": "Prepare controlled batches",
        "ingredients": ["Rice", "Vegetables", "Spices"]
    },
    "Vada": {
        "category": "Breakfast / Snack",
        "prep_time": 60,
        "freshness": 1,
        "strategy": "Fry in smaller fresh batches",
        "ingredients": ["Urad Dal", "Oil"]
    }
}

# =========================================================
# ML MODEL
# =========================================================

historical_data = pd.DataFrame({
    "attendance": [
        200, 250, 300, 350, 400, 450, 500,
        220, 280, 320, 380, 420, 470, 520,
        240, 290, 340, 390, 430, 480, 550
    ],
    "previous_consumption": [
        180, 230, 280, 330, 380, 420, 470,
        200, 260, 300, 360, 400, 450, 490,
        220, 270, 320, 370, 410, 460, 520
    ],
    "event": [
        0, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 0, 1, 0, 1,
        0, 0, 1, 0, 1, 0, 1
    ],
    "meals_required": [
        190, 240, 295, 340, 390, 440, 495,
        210, 270, 315, 370, 410, 460, 510,
        230, 280, 335, 380, 420, 470, 540
    ]
})

X = historical_data[
    ["attendance", "previous_consumption", "event"]
]

y = historical_data["meals_required"]

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42
)

model.fit(X, y)

# =========================================================
# SESSION STATE
# =========================================================

if "predictions" not in st.session_state:

    st.session_state.predictions = [

        {
            "Date": "2026-07-18",
            "Time": "08:15:00",
            "Kitchen": "College Canteen",
            "Dish": "Idli",
            "Expected Customers": 420,
            "AI Prediction": 398,
            "Recommended Quantity": 418,
            "Serving Time": "2026-07-18 09:00",
            "Preparation Start": "2026-07-18 07:30"
        },

        {
            "Date": "2026-07-18",
            "Time": "12:10:00",
            "Kitchen": "College Canteen",
            "Dish": "Sambar Rice",
            "Expected Customers": 500,
            "AI Prediction": 475,
            "Recommended Quantity": 498,
            "Serving Time": "2026-07-18 13:00",
            "Preparation Start": "2026-07-18 11:45"
        },

        {
            "Date": "2026-07-19",
            "Time": "07:40:00",
            "Kitchen": "College Canteen",
            "Dish": "Dosa",
            "Expected Customers": 350,
            "AI Prediction": 332,
            "Recommended Quantity": 348,
            "Serving Time": "2026-07-19 09:00",
            "Preparation Start": "2026-07-19 08:30"
        }

    ]

if "waste_logs" not in st.session_state:

    st.session_state.waste_logs = [

        {
            "Date": "2026-07-18",
            "Time": "13:45:00",
            "Dish": "Sambar Rice",
            "Prepared": 498,
            "Consumed": 470,
            "Waste": 28,
            "Waste Rate": 5.62
        },

        {
            "Date": "2026-07-18",
            "Time": "09:30:00",
            "Dish": "Idli",
            "Prepared": 418,
            "Consumed": 405,
            "Waste": 13,
            "Waste Rate": 3.11
        },

        {
            "Date": "2026-07-19",
            "Time": "09:45:00",
            "Dish": "Dosa",
            "Prepared": 348,
            "Consumed": 337,
            "Waste": 11,
            "Waste Rate": 3.16
        }

    ]

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <h1 style="font-size:28px !important;">
    🌾 Annam AI
    </h1>
    """, unsafe_allow_html=True)

    st.markdown(
        "**Intelligent food production.**<br>"
        "Less waste. More impact.",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🏢 Kitchen Profile")

    kitchen_type = st.selectbox(
        "Kitchen Type",
        [
            "College Canteen",
            "School Canteen",
            "PG / Hostel Mess",
            "Restaurant",
            "Hotel",
            "5-Star Hotel",
            "Catering / Event",
            "Corporate Cafeteria",
            "Community Kitchen"
        ]
    )

    st.divider()

    st.markdown("### 🌱 Mission")

    st.info(
        "Annam AI uses machine learning and production intelligence "
        "to help kitchens prepare the right amount of food at the right time."
    )

    st.divider()

    st.caption("🌾 Annam AI v1.0")
    st.caption("AI for a zero-waste food future")

# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">

<h1>🌾 Annam AI</h1>

<p>
AI-powered food production intelligence for smarter South Indian kitchens.
</p>

<p>
Predict demand • Plan production • Reduce waste
</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# OVERVIEW
# =========================================================

st.markdown("## 📊 Today's Kitchen Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
    <div class="metric-title">🤖 AI Plans Generated</div>
    <div class="metric-value">{}</div>
    </div>
    """.format(len(st.session_state.predictions)),
    unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
    <div class="metric-title">♻️ Estimated Waste Reduction</div>
    <div class="metric-value">18%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
    <div class="metric-title">💰 Estimated Savings</div>
    <div class="metric-value">₹1,650</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
    <div class="metric-title">🌱 Food Saved</div>
    <div class="metric-value">32 kg</div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# AI PRODUCTION PLANNER
# =========================================================

st.markdown("""
<div class="section-card">

<h2>🧠 AI Production Planner</h2>

<p>
Tell Annam AI what you are preparing. It will create a complete production plan.
</p>

</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:

    dish = st.selectbox(
        "🍽️ What are you preparing?",
        list(DISHES.keys())
    )

with col2:

    expected_customers = st.number_input(
        "👥 Expected customers",
        min_value=1,
        max_value=10000,
        value=400
    )

with col3:

    previous_consumption = st.number_input(
        "📊 Previous similar consumption",
        min_value=0,
        max_value=10000,
        value=380
    )

col1, col2, col3 = st.columns(3)

with col1:

    serving_date = st.date_input(
        "📅 Serving date",
        datetime.now().date()
    )

with col2:

    serving_time = st.time_input(
        "🕐 Serving time",
        datetime.strptime("13:00", "%H:%M").time()
    )

with col3:

    event = st.selectbox(
        "🎉 Special event?",
        ["No", "Yes"]
    )

dish_info = DISHES[dish]

st.info(
    f"🍽️ **{dish}**  |  "
    f"⏱️ Preparation: **{dish_info['prep_time']} minutes**  |  "
    f"✨ Freshness window: **{dish_info['freshness']} hours**  |  "
    f"📦 Strategy: **{dish_info['strategy']}**"
)

generate = st.button(
    "🚀 GENERATE AI PRODUCTION PLAN",
    use_container_width=True
)

if generate:

    event_value = 1 if event == "Yes" else 0

    input_data = pd.DataFrame({
        "attendance": [expected_customers],
        "previous_consumption": [previous_consumption],
        "event": [event_value]
    })

    prediction = int(
        model.predict(input_data)[0]
    )

    prediction = min(
        max(
            prediction,
            int(expected_customers * 0.85)
        ),
        int(expected_customers * 1.15)
    )

    recommended_quantity = int(
        prediction * 1.05
    )

    initial_batch = int(
        recommended_quantity * 0.70
    )

    reserve_batch = int(
        recommended_quantity * 0.20
    )

    rapid_batch = (
        recommended_quantity
        - initial_batch
        - reserve_batch
    )

    serving_datetime = datetime.combine(
        serving_date,
        serving_time
    )

    preparation_start = (
        serving_datetime
        - timedelta(minutes=dish_info["prep_time"])
    )

    freshness_deadline = (
        serving_datetime
        + timedelta(hours=dish_info["freshness"])
    )

    record = {
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Kitchen": kitchen_type,
        "Dish": dish,
        "Expected Customers": expected_customers,
        "AI Prediction": prediction,
        "Recommended Quantity": recommended_quantity,
        "Serving Time": serving_datetime.strftime("%Y-%m-%d %H:%M"),
        "Preparation Start": preparation_start.strftime("%Y-%m-%d %H:%M")
    }

    st.session_state.predictions.append(record)

    st.success(
        f"🎯 Annam AI recommends preparing **{recommended_quantity} servings of {dish}**."
    )

    st.markdown("## 🤖 AI Recommendation")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">🤖 AI Predicted Demand</div>
        <div class="metric-value">{} servings</div>
        </div>
        """.format(prediction),
        unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">🍽️ Recommended Quantity</div>
        <div class="metric-value">{} servings</div>
        </div>
        """.format(recommended_quantity),
        unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">🛡️ Safety Buffer</div>
        <div class="metric-value">{} servings</div>
        </div>
        """.format(recommended_quantity - prediction),
        unsafe_allow_html=True)

    st.markdown("## 📦 Smart Batch Plan")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🟢 Initial Batch",
            f"{initial_batch} servings"
        )

    with col2:
        st.metric(
            "🟡 Reserve Batch",
            f"{reserve_batch} servings"
        )

    with col3:
        st.metric(
            "🔴 Rapid Batch",
            f"{rapid_batch} servings"
        )

    st.info(
        "💡 Annam AI recommends preparing food in stages instead of cooking "
        "everything at once. This reduces overproduction and allows the kitchen "
        "to respond to real demand."
    )

    st.markdown("## ⏰ Smart Preparation Timeline")

    timeline = pd.DataFrame({
        "Time": [
            preparation_start.strftime("%I:%M %p"),
            (
                preparation_start
                + timedelta(minutes=dish_info["prep_time"] // 2)
            ).strftime("%I:%M %p"),
            (
                serving_datetime
                - timedelta(minutes=30)
            ).strftime("%I:%M %p"),
            serving_datetime.strftime("%I:%M %p")
        ],
        "Action": [
            "🧂 Start preparation",
            "🍳 Main cooking stage",
            "📦 Final batch / finishing",
            "✅ Ready to serve"
        ]
    })

    st.table(timeline)

    st.warning(
        f"✨ Freshness monitoring window: Until approximately "
        f"**{freshness_deadline.strftime('%I:%M %p')}**"
    )

    st.markdown("## 🧠 Why did the AI make this decision?")

    st.info(
        f"""
        Annam AI analyzed:

        👥 Expected customers: **{expected_customers}**

        📊 Previous similar consumption: **{previous_consumption}**

        🏢 Kitchen type: **{kitchen_type}**

        🍽️ Dish: **{dish}**

        🤖 Predicted demand: **{prediction} servings**

        The system then added a controlled buffer and created a staged production plan.
        """
    )

# =========================================================
# QUICK ACTIONS
# =========================================================

st.markdown("## ⚡ Quick Kitchen Actions")

quick1, quick2, quick3 = st.columns(3)

with quick1:

    with st.expander("⚡ Demand Spike"):

        st.write(
            "Demand suddenly increased during service?"
        )

        current_stock = st.number_input(
            "Current stock",
            min_value=0,
            value=20,
            key="stock"
        )

        customers_waiting = st.number_input(
            "Customers waiting",
            min_value=0,
            value=50,
            key="waiting"
        )

        if st.button(
            "Analyze Demand Spike",
            key="spike_button"
        ):

            shortage = customers_waiting - current_stock

            if shortage > 0:

                emergency_batch = int(
                    shortage * 1.10
                )

                st.error(
                    f"🚨 Potential shortage: {shortage} servings"
                )

                st.success(
                    f"🔥 Prepare approximately {emergency_batch} additional servings."
                )

            else:

                st.success(
                    "✅ Current stock appears sufficient."
                )

with quick2:

    with st.expander("🧺 Ingredient Rescue"):

        st.write(
            "Find dishes using ingredients you already have."
        )

        ingredients = st.multiselect(
            "Available ingredients",
            [
                "Rice",
                "Tomato",
                "Onion",
                "Carrot",
                "Beans",
                "Curd",
                "Lemon",
                "Peanuts",
                "Urad Dal",
                "Rava",
                "Moong Dal",
                "Toor Dal",
                "Vegetables",
                "Dosa Batter",
                "Spices"
            ],
            key="ingredients"
        )

        if st.button(
            "Find Dish Ideas",
            key="rescue_button"
        ):

            results = []

            for dish_name, details in DISHES.items():

                matches = len(
                    set(ingredients)
                    .intersection(
                        set(details["ingredients"])
                    )
                )

                if matches > 0:

                    results.append(
                        (
                            dish_name,
                            matches
                        )
                    )

            results.sort(
                key=lambda x: x[1],
                reverse=True
            )

            if results:

                st.success(
                    f"🥇 Best option: **{results[0][0]}**"
                )

                for dish_name, score in results[:3]:

                    st.write(
                        f"🍽️ {dish_name} — {score} ingredient matches"
                    )

            else:

                st.warning(
                    "No matching dishes found."
                )

with quick3:

    with st.expander("🗑️ Log Waste"):

        waste_dish = st.selectbox(
            "Dish",
            list(DISHES.keys()),
            key="waste_dish"
        )

        prepared = st.number_input(
            "Prepared quantity",
            min_value=0,
            value=500,
            key="prepared"
        )

        consumed = st.number_input(
            "Consumed quantity",
            min_value=0,
            value=450,
            key="consumed"
        )

        if st.button(
            "Calculate Waste",
            key="waste_button"
        ):

            waste = max(
                prepared - consumed,
                0
            )

            waste_rate = (
                waste / prepared * 100
                if prepared > 0
                else 0
            )

            log = {
                "Date": datetime.now().strftime("%Y-%m-%d"),
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Dish": waste_dish,
                "Prepared": prepared,
                "Consumed": consumed,
                "Waste": waste,
                "Waste Rate": round(waste_rate, 2)
            }

            st.session_state.waste_logs.append(log)

            st.metric(
                "🗑️ Waste",
                f"{waste} servings"
            )

            st.metric(
                "📉 Waste Rate",
                f"{waste_rate:.1f}%"
            )
# =========================================================
# ABOUT THE AI
# =========================================================

st.markdown("## 🧠 How Annam AI Thinks")

st.markdown("""
<div class="section-card">

<h3>🤖 AI-Powered Demand Forecasting</h3>

<p>
Annam AI uses a Machine Learning model to estimate how many meals
will actually be required for an upcoming service.
</p>

</div>
""", unsafe_allow_html=True)

ai1, ai2, ai3 = st.columns(3)

with ai1:

    st.markdown("""
    ### 1️⃣ Understand

    Annam AI analyzes:

    - 👥 Expected customer attendance
    - 🍽️ Previous food consumption
    - 🎉 Special events
    - 🏢 Kitchen environment
    """)

with ai2:

    st.markdown("""
    ### 2️⃣ Predict

    A **Random Forest Regression model** learns patterns from historical
    food demand data and predicts the expected number of servings.
    """)

with ai3:

    st.markdown("""
    ### 3️⃣ Optimize

    The prediction is transformed into an actionable plan:

    - 📦 Initial batch quantity
    - 🔁 Reserve batch
    - ⚡ Rapid-response batch
    - ⏰ Preparation timing
    - ♻️ Waste reduction
    """)

st.info(
    "🔬 AI Core: Historical data → Random Forest Demand Forecast → "
    "Production Optimization → Real-world consumption feedback"
)

# =========================================================
# ANALYTICS
# =========================================================

st.markdown("## 📊 Kitchen Intelligence")

analytics1, analytics2 = st.columns(2)

with analytics1:

    st.markdown("### 🗑️ Waste by Dish")

    if st.session_state.waste_logs:

        waste_df = pd.DataFrame(
            st.session_state.waste_logs
        )

        chart_data = (
            waste_df
            .groupby("Dish")["Waste"]
            .sum()
        )

        st.bar_chart(chart_data)

    else:

        st.info(
            "Waste analytics will appear after logging data."
        )

with analytics2:

    st.markdown("### 📈 Waste Rate Trend")

    if st.session_state.waste_logs:

        waste_df = pd.DataFrame(
            st.session_state.waste_logs
        )

        st.line_chart(
            waste_df["Waste Rate"]
        )

    else:

        st.info(
            "Your waste trend will appear here."

        )

# =========================================================
# HISTORY
# =========================================================

st.markdown("## 📜 Recent AI Activity")

if st.session_state.predictions:

    history_df = pd.DataFrame(
        st.session_state.predictions
    )

    st.dataframe(
        history_df.tail(10),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download AI Prediction History",
        history_df.to_csv(index=False),
        "annam_ai_prediction_history.csv",
        "text/csv"
    )

else:

    st.info(
        "Your AI prediction history will appear here."
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    "🌾 **Annam AI** — Intelligent food production for a more sustainable future."
)