import requests
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

base_url = os.getenv("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/")
url = base_url + "/attack/pgd"
image_path = Path(__file__).resolve().parent / "Cat_August_2010-4.jpg"

with open(image_path, 'rb') as f:
    files = {'image': f}
    data = {'epsilon': 0.03}
    response = requests.post(url, files=files, data=data)

print(response.json())