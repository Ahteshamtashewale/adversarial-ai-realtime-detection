# Portability and deployment

## Local setup

Use Python 3.11 or 3.12. Python 3.13 may work locally, but 3.11/3.12 is the recommended reproducible target.

```powershell
cd "<project-folder>"
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Start the Flask API:

```powershell
python app.py
```

In another terminal:

```powershell
streamlit run dashboard.py
```

Open http://127.0.0.1:8501.

## Deploying the backend

Deploy the repository to Render as a **Web Service**:

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 180 --workers 1`
- Runtime: Python 3.12
- Set `MONGO_URI` only if you want persistent MongoDB result storage.
- Set `MONGO_DATABASE=adversarial_ai_db`.
- Set `FLASK_DEBUG=false`.

MongoDB and local SQLite are optional for core functionality. SQLite and in-memory sessions are not persistent across ephemeral hosting restarts.

Live packet capture cannot run in normal cloud containers. The real-time network feature remains available only for a host machine with Scapy and Npcap/libpcap privileges.

## Deploying the dashboard

Deploy `dashboard.py` to Streamlit Community Cloud:

1. Push the project to GitHub.
2. Create a Streamlit app using `dashboard.py` as the entry point.
3. Set Streamlit secret `BACKEND_URL` to the public Render backend URL.

Example Streamlit secret:

```toml
BACKEND_URL = "https://your-backend.onrender.com"
```

## GitHub setup

```powershell
cd "<project-folder>"
git init
git add .
git commit -m "Prepare project for deployment"
git branch -M main
git remote add origin https://github.com/Ahteshamtashewale/<repository-name>.git
git push -u origin main
```

Do not commit `.env`, `.venv`, `auth_users.db`, model training logs, or virtual environments. The repository `.gitignore` excludes these files.
