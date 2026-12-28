
import streamlit as st
import pandas as pd

from decision_making import analyze_student

from preprocessing import (
    MODEL_DIR,
    REPORT_DIR,
    GRAPH_DIR
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Academic Risk Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title(
    "🎓 Student Academic Performance "
    "and Risk Prediction"
)

st.caption(
    "Machine Learning Based Academic "
    "Decision Support System"
)

# ==========================================
# 2. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Student Prediction",
        "Data Analysis",
        "Model Performance",
        "About Project"
    ]
)

model_name = (
    MODEL_DIR / "best_model_name.txt"
).read_text(encoding="utf-8").strip()

st.sidebar.divider()

st.sidebar.write("Best Model:", model_name)
st.sidebar.write("Dataset: UCI Student Performance")

# ==========================================
# 3. HOME PAGE
# ==========================================

if page == "Home":

    st.header("Project Overview")

    st.write(
        "This system predicts student academic "
        "outcomes and identifies students who "
        "may benefit from additional academic support."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", 649)
    c2.metric("Passed Students", 549)
    c3.metric("Failed Students", 100)
    c4.metric("ML Algorithms", 5)

    st.subheader("Selected Machine Learning Model")

    st.success(model_name)

    comparison_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(
            comparison_path
        )

        selected = comparison[
            comparison["Model"] == model_name
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "CV Accuracy",
            f"{selected['CV Accuracy'] * 100:.2f}%"
        )

        c2.metric(
            "CV Failure Recall",
            f"{selected['CV Failure Recall'] * 100:.2f}%"
        )

        c3.metric(
            "CV Failure F1",
            f"{selected['CV Failure F1'] * 100:.2f}%"
        )

    st.subheader("System Workflow")

    st.write(
        "Data Collection → Data Cleaning → "
        "Statistical Analysis → EDA → "
        "Preprocessing → Model Training → "
        "Prediction → Risk Analysis → Decision Support"
    )

# ==========================================
# 4. STUDENT PREDICTION PAGE
# ==========================================

elif page == "Student Prediction":

    st.header("Student Information")

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:

            G1 = st.number_input(
                "First Period Marks",
                min_value=0,
                max_value=20,
                value=10,
                step=1
            )

            G2 = st.number_input(
                "Second Period Marks",
                min_value=0,
                max_value=20,
                value=10,
                step=1
            )

            studytime = st.selectbox(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Less than 2 hours",
                    2: "2 to 5 hours",
                    3: "5 to 10 hours",
                    4: "More than 10 hours"
                }[x]
            )

            failures = st.number_input(
                "Previous Academic Failures",
                min_value=0,
                max_value=3,
                value=0,
                step=1
            )

        with col2:

            traveltime = st.selectbox(
                "Travel Time to School",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Less than 15 minutes",
                    2: "15 to 30 minutes",
                    3: "30 to 60 minutes",
                    4: "More than 60 minutes"
                }[x]
            )

            schoolsup = st.selectbox(
                "Extra School Support",
                ["yes", "no"]
            )

            famsup = st.selectbox(
                "Family Educational Support",
                ["yes", "no"]
            )

            higher = st.selectbox(
                "Higher Education Intention",
                ["yes", "no"]
            )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        student = {
            "G1": G1,
            "G2": G2,
            "studytime": studytime,
            "failures": failures,
            "traveltime": traveltime,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "higher": higher
        }

        result = analyze_student(student)

        st.divider()

        st.header("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Result",
            result["prediction"]
        )

        c2.metric(
            "Estimated Pass Score",
            f"{result['pass_probability'] * 100:.2f}%"
        )

        c3.metric(
            "Estimated Failure Score",
            f"{result['fail_probability'] * 100:.2f}%"
        )

        st.subheader("Academic Risk Assessment")

        risk = result["risk_level"]

        if risk == "Low Risk":

            st.success("Low Academic Risk")

        elif risk == "Medium Risk":

            st.warning("Medium Academic Risk")

        else:

            st.error("High Academic Risk")

        st.progress(
            float(result["fail_probability"])
        )

        st.subheader("Recommended Actions")

        for recommendation in result["recommendations"]:

            st.write("•", recommendation)

        st.info(
            "This is an educational decision-support "
            "prototype. Scores are model estimates, "
            "not guaranteed outcomes. Risk thresholds "
            "are provisional. Final decisions require "
            "human review."
        )

# ==========================================
# 5. DATA ANALYSIS PAGE
# ==========================================

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    graphs = sorted(
        GRAPH_DIR.glob("*.png")
    )

    eda_graphs = [
        graph for graph in graphs
        if graph.name[:2].isdigit()
        and int(graph.name[:2]) <= 13
    ]

    if eda_graphs:

        for i in range(0, len(eda_graphs), 2):

            cols = st.columns(2)

            for col, graph in zip(
                cols,
                eda_graphs[i:i + 2]
            ):

                with col:

                    st.image(
                        str(graph),
                        use_container_width=True
                    )

    else:

        st.warning(
            "Run eda.py to generate EDA graphs."
        )

    st.subheader("Descriptive Statistics")

    report_path = (
        REPORT_DIR / "descriptive_statistics.csv"
    )

    if report_path.exists():

        statistics = pd.read_csv(
            report_path,
            index_col=0
        )

        st.dataframe(
            statistics.round(3),
            use_container_width=True
        )

# ==========================================
# 6. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.subheader("Cross-Validation Comparison")

    comparison = pd.read_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    st.dataframe(
        comparison.round(4),
        use_container_width=True
    )

    st.subheader("Final Test Set Performance")

    metrics_path = REPORT_DIR / "test_metrics.csv"

    if metrics_path.exists():

        metrics = pd.read_csv(metrics_path)

        st.dataframe(
            metrics.round(4),
            use_container_width=True
        )

    else:

        st.warning(
            "Run model_evaluation.py first."
        )

    st.subheader("Evaluation Graphs")

    evaluation_graphs = sorted([
        graph
        for graph in GRAPH_DIR.glob("*.png")
        if graph.name[:2].isdigit()
        and int(graph.name[:2]) >= 19
    ])

    for i in range(0, len(evaluation_graphs), 2):

        cols = st.columns(2)

        for col, graph in zip(
            cols,
            evaluation_graphs[i:i + 2]
        ):

            with col:

                st.image(
                    str(graph),
                    use_container_width=True
                )

# ==========================================
# 7. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.header("About This Project")

    st.markdown("""
    ### Project Title

    Student Academic Performance and Risk
    Prediction Using Machine Learning

    ### Dataset

    UCI Student Performance Dataset
    (Portuguese Language Course)

    ### Project Objectives

    - Understand student academic performance.
    - Perform data cleaning and statistical analysis.
    - Identify academic risk-related patterns.
    - Compare machine learning algorithms.
    - Predict final Pass or Fail outcomes.
    - Provide academic support recommendations.

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - SciPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Joblib
    - Streamlit

    ### Limitations

    - The dataset contains only 649 students.
    - Data comes from two Portuguese schools.
    - Predictions require first and second period marks.
    - Risk thresholds are manually defined.
    - Probability calibration requires further validation.
    - External validation is required before real deployment.
    - The system should support, not replace, teachers.
    """)

    st.markdown(
        "[Original UCI Dataset]"
        "(https://archive.ics.uci.edu/dataset/320/"
        "student-performance)"
    )

st.sidebar.divider()

st.sidebar.caption(
    "Student Academic Risk Prediction | ML Project"
)
