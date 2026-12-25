import streamlit as st
import requests
from PIL import Image
import io
import base64
import pandas as pd
from pathlib import Path
import os
from dotenv import load_dotenv
from financial_lab import FEATURES, TARGET, run_transaction_experiment

load_dotenv()

st.set_page_config(
    page_title="Adversarial AI Defense Platform",
    page_icon=":material/shield:",
    layout="wide",
)

try:
    secret_backend_url = st.secrets.get("BACKEND_URL")
except (AttributeError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
    secret_backend_url = None

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    secret_backend_url or "http://127.0.0.1:5000",
).rstrip("/")


def api_request(method, path, **kwargs):
    headers = kwargs.pop("headers", {})
    token = st.session_state.get("auth_token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.request(method, BACKEND_URL + path, headers=headers, **kwargs)
    if response.status_code == 401 and token:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("auth_username", None)
        st.rerun()
    return response

# --- Dark Theme CSS ---
st.markdown("""
<style>
    /* Main app surface */
    .stApp {
        background:
            linear-gradient(rgba(255,255,255,0.018) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,0.018) 1px, transparent 1px),
            #111315;
        background-size: 32px 32px;
        color: #f4f5f6;
    }

    /* Keep the sidebar quiet and operational */
    section[data-testid="stSidebar"] {
        border-right: 1px solid #34383d;
    }

    /* Page banner */
    .banner {
        background: #1a1d20;
        padding: 1.35rem 1.5rem;
        border-radius: 8px;
        border: 1px solid #34383d;
        border-left: 4px solid #f05a3c;
        margin-bottom: 1.25rem;
    }
    .banner h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #f4f5f6;
        letter-spacing: 0;
    }
    .banner p {
        margin: 0.35rem 0 0 0;
        color: #adb2b8;
        font-size: 0.95rem;
    }
    
    /* Result cards */
    .result-card {
        background-color: #1a1a2e;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border-left: 4px solid #444;
    }
    .result-card.neutral {
        border-left-color: #5e6ad2;
    }
    .result-card.danger {
        border-left-color: #e94560;
        background-color: #1f1a2e;
    }
    .result-card.success {
        border-left-color: #2ecc71;
        background-color: #1a2e1f;
    }
    .result-card.warning {
        border-left-color: #f39c12;
        background-color: #2e2a1a;
    }
    .result-card .card-label {
        font-size: 0.8rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }
    .result-card .card-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #fafafa;
    }
    .result-card .card-sub {
        font-size: 0.9rem;
        color: #aaa;
        margin-top: 0.1rem;
    }
    
    /* Recent results in sidebar */
    .recent-item {
        background-color: #16213e;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.82rem;
        border-left: 3px solid #5e6ad2;
    }
    .recent-item .recent-attack {
        font-weight: 600;
        color: #e94560;
    }
    .recent-item .recent-pred {
        color: #ccc;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #fafafa;
        margin: 1rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid #333;
    }

    /* Inputs and actions */
    [data-testid="stFileUploader"] {
        border: 1px dashed #4a4f55;
        border-radius: 8px;
        padding: 0.25rem;
    }
    .stButton > button[kind="primary"] {
        background: #f05a3c !important;
        border: 1px solid #f05a3c !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.75rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Login / registration ---
if not st.session_state.get("auth_token"):
    st.markdown(
        '<div class="banner" style="max-width: 720px; margin: 3rem auto 1.25rem auto;">'
        '<h1>Adversarial AI Defense Platform</h1>'
        '<p>Robustness testing for images, financial transactions and live network traffic.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="max-width: 720px; margin: 0 auto 0.5rem auto;"><h2>Sign in to continue</h2></div>', unsafe_allow_html=True)
    st.markdown('<div style="max-width: 720px; margin: 0 auto;">', unsafe_allow_html=True)
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("login_form"):
            login_username = st.text_input("Username", key="login_username")
            login_password = st.text_input("Password", type="password", key="login_password")
            login_submit = st.form_submit_button("Log in", type="primary", width="stretch")
        if login_submit:
            try:
                response = requests.post(
                    BACKEND_URL + "/auth/login",
                    json={"username": login_username, "password": login_password},
                    timeout=10,
                )
                payload = response.json()
                if response.ok:
                    st.session_state["auth_token"] = payload["token"]
                    st.session_state["auth_username"] = payload["username"]
                    st.rerun()
                else:
                    st.error(payload.get("error", "Login failed."))
            except requests.RequestException as exc:
                st.error(f"Backend unavailable: {exc}")

    with register_tab:
        with st.form("register_form"):
            register_username = st.text_input("Choose a username", key="register_username")
            register_password = st.text_input("Choose a password", type="password", key="register_password")
            register_confirm = st.text_input("Confirm password", type="password", key="register_confirm")
            register_submit = st.form_submit_button("Create account", type="primary", width="stretch")
        if register_submit:
            if register_password != register_confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    response = requests.post(
                        BACKEND_URL + "/auth/register",
                        json={"username": register_username, "password": register_password},
                        timeout=10,
                    )
                    payload = response.json()
                    if response.ok:
                        st.session_state["auth_token"] = payload["token"]
                        st.session_state["auth_username"] = payload["username"]
                        st.rerun()
                    else:
                        st.error(payload.get("error", "Account creation failed."))
                except requests.RequestException as exc:
                    st.error(f"Backend unavailable: {exc}")
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

st.sidebar.caption(f"Signed in as {st.session_state.get('auth_username', 'user')}")
if st.sidebar.button("Log out", width="stretch"):
    try:
        api_request("POST", "/auth/logout", timeout=3)
    except requests.RequestException:
        pass
    st.session_state.pop("auth_token", None)
    st.session_state.pop("auth_username", None)
    st.rerun()

# --- Banner ---
st.markdown("""
<div class="banner">
    <h1>Adversarial AI Attack &amp; Defense Platform</h1>
    <p>Upload an image, choose an attack and defense, and visualize model robustness in real time.</p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar controls ---
st.sidebar.header("Controls")

app_mode = st.sidebar.radio(
    "Monitoring mode",
    ["Adversarial AI Lab", "Financial Transaction Lab", "Real-Time Network Monitor"],
    help="Choose image robustness, transaction fraud robustness, or authorized passive network monitoring."
)

if app_mode == "Real-Time Network Monitor":
    st.sidebar.caption("Passive monitoring only — analyzes live traffic on an authorized interface.")
elif app_mode == "Financial Transaction Lab":
    st.sidebar.caption("Use synthetic labeled CSV data to test fraud evasion and adversarial retraining.")
    financial_dataset_choice = st.sidebar.selectbox(
        "Transaction dataset",
        ["Stress-test transactions", "Demo transactions", "Upload CSV"],
        key="financial_dataset_choice",
    )
    financial_upload = None
    if financial_dataset_choice == "Upload CSV":
        financial_upload = st.sidebar.file_uploader(
            "Upload labeled transaction CSV", type=["csv"], key="financial_csv_upload"
        )
    financial_attack_choice = st.sidebar.selectbox(
        "Select transaction attack",
        ["FGSM", "PGD", "Random Search"],
        key="financial_attack_choice",
    )
    financial_defense_choice = st.sidebar.selectbox(
        "Select transaction defense",
        ["None", "Adversarial Training", "Risk Guardrails"],
        key="financial_defense_choice",
    )
    financial_epsilon = st.sidebar.slider(
        "Evasion budget (fraction of feature range)", 0.0, 0.30, 0.20, 0.01,
        key="financial_epsilon",
    )
else:
    uploaded_file = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if app_mode == "Adversarial AI Lab":
    attack_choice = st.sidebar.selectbox(
        "Select attack",
        ["FGSM", "PGD", "DeepFool", "C&W", "AutoAttack"]
    )

    defense_choice = st.sidebar.selectbox(
        "Select defense",
        ["None", "Input Denoising", "Randomized Smoothing", "Adversarial Training"]
    )

    epsilon = st.sidebar.slider("Epsilon (attack budget)", 0.01, 2.0, 0.03, 0.01)

    run_button = st.sidebar.button("Run attack + defense", icon=":material/play_arrow:", type="primary", width="stretch")
# --- Sidebar: Recent Results ---
st.sidebar.header("Recent results")
try:
    recent_resp = api_request("GET", "/results/recent", timeout=3)
    if recent_resp.status_code == 200:
        recent_results = recent_resp.json()
        if recent_results:
            for entry in recent_results:
                attack_name = entry.get("attack") or entry.get("attack_used") or entry.get("defense", "—")
                clean = entry.get("clean_prediction", "?")
                adv = entry.get("adversarial_prediction") or entry.get("pgd_attack_prediction", "?")
                recovered = entry.get("defense_recovered")
                defense = entry.get("defense", "")
                
                if recovered is True:
                    icon = "✅"
                elif recovered is False:
                    icon = "❌"
                else:
                    icon = "⚠️" if entry.get("attack_successful") else "✅"
                
                defense_tag = f" › {defense}" if defense else ""
                st.sidebar.markdown(
                    f'<div class="recent-item">'
                    f'<span class="recent-attack">{attack_name}{defense_tag}</span><br>'
                    f'<span class="recent-pred">{clean} → {adv} {icon}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
        else:
            st.sidebar.caption("No results yet. Run an attack to get started!")
    else:
        st.sidebar.caption("⚠️ Could not fetch recent results.")
except Exception:
    st.sidebar.caption("⚠️ Backend unavailable — recent results will appear once the server is running.")

# --- Real-Time Network Monitor ---
if app_mode == "Financial Transaction Lab":
    st.title("Financial transaction attack and defense")
    st.write(
        "Choose an attack and defense independently, then compare fraud detection on a held-out split."
    )
    st.warning(
        "Educational simulation using synthetic data. It does not access payment systems or "
        "perform real transactions. Do not treat this demo model as a production fraud control."
    )

    data_dir = Path(__file__).resolve().parent / "data"
    dataset_files = {
        "Demo transactions": data_dir / "financial_transactions_demo.csv",
        "Stress-test transactions": data_dir / "financial_transactions_stress_test.csv",
    }
    transactions = None
    source_name = ""
    try:
        if financial_dataset_choice == "Upload CSV":
            if financial_upload is not None:
                transactions = pd.read_csv(financial_upload)
                source_name = financial_upload.name
            else:
                st.info("Upload a labeled CSV from the sidebar, or select one of the included synthetic datasets.")
        else:
            dataset_path = dataset_files[financial_dataset_choice]
            transactions = pd.read_csv(dataset_path)
            source_name = dataset_path.name
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read the selected CSV: {exc}")

    if transactions is not None:
        if TARGET in transactions.columns:
            label_counts = transactions[TARGET].value_counts().to_dict()
            legitimate_count = int(label_counts.get(0, 0))
            fraud_count = int(label_counts.get(1, 0))
            with st.container(horizontal=True):
                st.metric("Transactions", len(transactions), border=True)
                st.metric("Legitimate labels", legitimate_count, border=True)
                st.metric("Fraud labels", fraud_count, border=True)
        st.caption(f"Dataset: {source_name}. Preview (first 10 rows):")
        st.dataframe(transactions.head(10), hide_index=True)

    with st.expander("CSV schema and attack details"):
        st.markdown(
            "Required numeric columns: `amount`, `merchant_risk_score`, `transactions_last_hour`, "
            "`distance_from_home_km`, `account_age_days`, `failed_attempts`, `device_risk_score`, "
            "`is_international`, `is_weekend`, and `is_fraud` (0 = legitimate, 1 = fraud). "
            "An optional `transaction_id` column is retained in the exported evaluation."
        )
        st.markdown(
            "FGSM uses a one-step gradient-sign evasion; PGD iteratively projects gradient steps "
            "within the selected L-infinity budget; Random Search tries bounded black-box feature "
            "changes. Attacks can change amount, recent transaction count, distance, failed attempts, "
            "and device-risk score. Adversarial Training augments training with evasion examples; "
            "Risk Guardrails applies fixed synthetic risk rules after model scoring; None disables "
            "the defense. The holdout attack is generated separately against each scoring model."
        )

    if financial_dataset_choice != "Upload CSV":
        demo_col, stress_col = st.columns(2)
        with demo_col:
            st.download_button(
                "Download demo CSV",
                data=dataset_files["Demo transactions"].read_bytes(),
                file_name="financial_transactions_demo.csv",
                mime="text/csv",
            )
        with stress_col:
            st.download_button(
                "Download stress-test CSV",
                data=dataset_files["Stress-test transactions"].read_bytes(),
                file_name="financial_transactions_stress_test.csv",
                mime="text/csv",
            )

    if st.button("Run transaction attack and defense", type="primary", disabled=transactions is None):
        try:
            with st.spinner("Training fraud detectors and evaluating the evasion attack..."):
                experiment = run_transaction_experiment(
                    transactions,
                    epsilon=financial_epsilon,
                    attack_type=financial_attack_choice,
                    defense_type=financial_defense_choice,
                )
            metrics = experiment["metrics"]
            results = experiment["results"]

            st.subheader("Held-out evaluation")
            st.caption(
                f"Train rows: {metrics['train_rows']} · Test rows: {metrics['test_rows']} · "
                f"Fraud rows in test split: {metrics['fraud_test_rows']} · "
                f"Attack: {metrics['attack_type']} · Defense: {metrics['defense_type']} · "
                f"Perturbation budget: {metrics['epsilon']:.0%} of each feature's allowed range"
            )
            metric_columns = st.columns(4)
            metric_columns[0].metric("Baseline clean fraud recall", f"{metrics['baseline_clean_fraud_recall']:.0%}")
            metric_columns[1].metric(f"{financial_attack_choice} evasion success", f"{metrics['baseline_evasion_success_rate']:.0%}")
            metric_columns[2].metric(f"{financial_defense_choice} clean recall", f"{metrics['defended_clean_fraud_recall']:.0%}")
            metric_columns[3].metric(f"{financial_defense_choice} evasion success", f"{metrics['defended_evasion_success_rate']:.0%}")

            comparison = pd.DataFrame(
                [
                    {
                        "Model": "Baseline",
                        "Clean fraud recall": metrics["baseline_clean_fraud_recall"],
                        "After evasion attack": metrics["baseline_attacked_fraud_recall"],
                    },
                    {
                        "Model": financial_defense_choice,
                        "Clean fraud recall": metrics["defended_clean_fraud_recall"],
                        "After evasion attack": metrics["defended_attacked_fraud_recall"],
                    },
                ]
            )
            st.bar_chart(comparison.set_index("Model"))
            st.caption("Evasion success rate is the fraction of labeled fraud rows classified as legitimate after perturbation.")
            st.subheader("Held-out transaction outcomes")
            st.dataframe(results, hide_index=True)
            st.download_button(
                "Download attacked and defended results CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="financial_transaction_attack_defense_results.csv",
                mime="text/csv",
            )
        except (ValueError, KeyError) as exc:
            st.error(f"Could not run the experiment: {exc}")
        except Exception as exc:
            st.error(f"Transaction experiment failed: {exc}")
    st.stop()

if app_mode == "Real-Time Network Monitor":
    st.markdown("""
    <div class="banner">
        <h1>🛰️ Real-Time Network Threat Monitor</h1>
        <p>Live passive packet analysis with source-IP tracking, attack classification and threat evidence.</p>
    </div>
    """, unsafe_allow_html=True)

    try:
        iface_resp = api_request("GET", "/realtime/interfaces", timeout=3)
        iface_data = iface_resp.json()
        interfaces = iface_data.get("interfaces", [])
        capture_available = iface_data.get("available", False)
    except Exception:
        interfaces, capture_available = [], False

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        interface = st.selectbox("Network interface", ["Default interface"] + interfaces, key="rt_interface")
    with c2:
        try:
            status_now = api_request("GET", "/realtime/status", timeout=2).json()
            running = status_now.get("running", False)
        except Exception:
            running = False
        st.metric("Monitor", "RUNNING" if running else "STOPPED")
    with c3:
        if running:
            if st.button("Stop monitor", icon=":material/stop:", type="secondary", width="stretch"):
                api_request("POST", "/realtime/stop", timeout=3)
                st.rerun()
        else:
            if st.button("Start live detection", icon=":material/play_arrow:", type="primary", width="stretch"):
                payload = {} if interface == "Default interface" else {"interface": interface}
                try:
                    r = api_request("POST", "/realtime/start", json=payload, timeout=5)
                    if r.ok:
                        st.success("Real-time detection started.")
                    else:
                        st.error(r.json().get("message", "Could not start detector."))
                except Exception as e:
                    st.error(f"Backend unavailable: {e}")
                st.rerun()

    if not capture_available:
        st.warning("Scapy packet capture is unavailable. Install requirements.txt and Npcap on Windows, then run the backend with capture permissions.")

    @st.fragment(run_every=2)
    def live_panel():
        try:
            data = api_request("GET", "/realtime/status", timeout=3).json()
        except Exception as e:
            st.error(f"Could not read live detector status: {e}")
            return

        events = data.get("events", [])
        high = sum(1 for e in events if e.get("severity") == "HIGH")
        medium = sum(1 for e in events if e.get("severity") == "MEDIUM")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Packets captured", f"{data.get('packets_captured', 0):,}")
        m2.metric("Packets / 60s", f"{data.get('packets_last_60s', 0):,}")
        m3.metric("Source IPs", data.get("unique_source_ips", 0))
        m4.metric("Alerts", len(events))
        m5.metric("High severity", high)

        st.markdown('<div class="section-header">Live threat alerts</div>', unsafe_allow_html=True)
        if events:
            table = pd.DataFrame(events)
            cols = ["timestamp", "source_ip", "destination_ip", "attack_type", "severity", "confidence", "protocol", "destination_port", "status", "evidence"]
            table = table[[c for c in cols if c in table.columns]]
            st.dataframe(table, hide_index=True)
        else:
            st.info("No suspicious traffic detected yet. Start the monitor and wait for live traffic analysis.")

        st.markdown('<div class="section-header">Top source IPs</div>', unsafe_allow_html=True)
        top = data.get("top_sources", [])
        if top:
            st.dataframe(pd.DataFrame(top), hide_index=True)
        else:
            st.caption("No source IPs observed in the last 60 seconds.")

        left, right = st.columns(2)
        with left:
            st.markdown('<div class="section-header">Protocol distribution</div>', unsafe_allow_html=True)
            protos = data.get("protocols", {})
            if protos:
                st.bar_chart(pd.DataFrame(list(protos.items()), columns=["Protocol", "Packets"]).set_index("Protocol"))
            else:
                st.caption("Waiting for packets…")
        with right:
            st.markdown('<div class="section-header">Detection logic</div>', unsafe_allow_html=True)
            st.markdown("""
            - **SYN Flood / DoS:** high SYN rate from one source
            - **UDP Flood:** high UDP packet rate from one source
            - **ICMP Flood:** high ICMP packet rate from one source
            - **Port Scan:** one source touching many destination ports
            - **High-Rate Traffic:** abnormal packet burst from one source
            """)

    live_panel()
    st.stop()

# --- Main area ---
if uploaded_file is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Uploaded image</div>', unsafe_allow_html=True)
        image = Image.open(uploaded_file)
        with st.container(border=True):
            st.image(
                image,
                caption="Source image for adversarial analysis",
                width="stretch",
                alt="Source image uploaded for adversarial analysis",
            )

    if run_button:
        attack_endpoints = {
            "FGSM": "/attack/fgsm",
            "PGD": "/attack/pgd",
            "DeepFool": "/attack/deepfool",
            "C&W": "/attack/cw",
            "AutoAttack": "/attack/autoattack",
        }

        defense_endpoints = {
            "Input Denoising": "/defend/denoise",
            "Randomized Smoothing": "/defend/smoothing",
            "Adversarial Training": "/defend/adversarial_training",
        }

        if defense_choice == "None":
            # Just run the attack alone
            with st.spinner(f"Running {attack_choice}..."):
                uploaded_file.seek(0)
                files = {'image': uploaded_file}
                data = {'epsilon': epsilon}
                response = api_request("POST", attack_endpoints[attack_choice], files=files, data=data)
                result = response.json()

            with col2:
                st.markdown('<div class="section-header">⚔️ Attack Result</div>', unsafe_allow_html=True)
                
                st.markdown(
                    f'<div class="result-card neutral">'
                    f'<div class="card-label">Clean Prediction</div>'
                    f'<div class="card-value">{result.get("clean_prediction", "N/A")}</div>'
                    f'<div class="card-sub">Confidence: {result.get("clean_confidence", "")}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                attack_success = result.get("attack_successful", False)
                card_class = "danger" if attack_success else "success"
                st.markdown(
                    f'<div class="result-card {card_class}">'
                    f'<div class="card-label">Adversarial Prediction</div>'
                    f'<div class="card-value">{result.get("adversarial_prediction", "N/A")}</div>'
                    f'<div class="card-sub">Confidence: {result.get("adversarial_confidence", "")}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                if attack_success:
                    st.error("⚠️ Attack succeeded! Model was fooled.")
                else:
                    st.success("✅ Attack failed. Model remained correct.")

        else:
            # Run attack + defense together
            with st.spinner(f"Running {attack_choice} attack + {defense_choice} defense..."):
                uploaded_file.seek(0)
                files = {'image': uploaded_file}
                data = {'epsilon': epsilon, 'attack_type': attack_choice}
                response = api_request("POST", defense_endpoints[defense_choice], files=files, data=data)
                result = response.json()

            with col2:
                st.markdown('<div class="section-header">🛡️ Attack + Defense Result</div>', unsafe_allow_html=True)
                
                st.markdown(
                    f'<div class="result-card neutral">'
                    f'<div class="card-label">Clean Prediction</div>'
                    f'<div class="card-value">{result.get("clean_prediction", "N/A")}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                st.markdown(
                    f'<div class="result-card danger">'
                    f'<div class="card-label">Attack Prediction ({result.get("attack_used", attack_choice)})</div>'
                    f'<div class="card-value">{result.get("pgd_attack_prediction", "N/A")}</div>'
                    f'<div class="card-sub">Confidence: {result.get("pgd_attack_confidence", "")}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                defended_pred = result.get("denoised_prediction") or result.get("smoothed_prediction") or result.get("defended_model_prediction")
                defended_conf = result.get("denoised_confidence") or result.get("smoothed_vote_confidence") or result.get("defended_model_confidence")
                defense_recovered = result.get("defense_recovered", False)
                card_class = "success" if defense_recovered else "warning"
                
                st.markdown(
                    f'<div class="result-card {card_class}">'
                    f'<div class="card-label">{defense_choice} Result</div>'
                    f'<div class="card-value">{defended_pred}</div>'
                    f'<div class="card-sub">Confidence: {defended_conf}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                if defense_recovered:
                    st.success("✅ Defense recovered the correct prediction!")
                else:
                    st.warning("⚠️ Defense did not fully recover the correct prediction.")

        # --- Grad-CAM Explainability ---
        st.divider()
        st.markdown('<div class="section-header">🔍 Grad-CAM Explainability</div>', unsafe_allow_html=True)
        
        with st.spinner("Generating Grad-CAM heatmaps..."):
            try:
                uploaded_file.seek(0)
                gradcam_files = {'image': uploaded_file}
                gradcam_data = {'epsilon': epsilon}
                gradcam_resp = api_request("POST", "/explain/gradcam", files=gradcam_files, data=gradcam_data)
                gradcam_result = gradcam_resp.json()
                
                clean_cam_bytes = base64.b64decode(gradcam_result["clean_gradcam"])
                adv_cam_bytes = base64.b64decode(gradcam_result["adversarial_gradcam"])
                clean_cam_img = Image.open(io.BytesIO(clean_cam_bytes))
                adv_cam_img = Image.open(io.BytesIO(adv_cam_bytes))
                
                cam_col1, cam_col2 = st.columns(2)
                with cam_col1:
                    with st.container(border=True):
                        st.image(
                            clean_cam_img,
                            caption="Clean model attention",
                            width="stretch",
                            alt="Grad-CAM heatmap showing model attention on the clean image",
                        )
                with cam_col2:
                    with st.container(border=True):
                        st.image(
                            adv_cam_img,
                            caption="Adversarial model attention",
                            width="stretch",
                            alt="Grad-CAM heatmap showing model attention on the adversarial image",
                        )
            except Exception as e:
                st.warning(f"⚠️ Could not generate Grad-CAM heatmaps: {e}")

        # --- Raw Response ---
        st.divider()
        st.markdown('<div class="section-header">📋 Raw Response</div>', unsafe_allow_html=True)
        st.json(result)

else:
    st.markdown(
        '<div class="banner">'
        '<h1>Adversarial image workspace</h1>'
        '<p>Upload an image from the sidebar, select an attack and defense, then compare model behavior.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption("Supported formats: JPG, JPEG and PNG")