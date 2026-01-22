import requests
import time

API_URL = "http://127.0.0.1:8000"
WEBHOOK_URL = "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"  # Optional


def run_monitoring_cycle():
    mock_batch = [{
        "MedInc": 12.0, "HouseAge": 30.0, "AveRooms": 5.0, "AveBedrms": 1.0,
        "Population": 500.0, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0
    } for _ in range(50)]

    try:
        response = requests.post(f"{API_URL}/monitor/drift", json=mock_batch)
        report = response.json()

        if report.get("status") == "Warning":
            print("🚨 Drift Detected! Triggering Retrain...")
            requests.post(f"{API_URL}/model/retrain")

        else:
            print("✅ Model performing within normal parameters.")

    except Exception as e:
        print(f"Monitor error: {e}")


if __name__ == "__main__":
    while True:
        run_monitoring_cycle()
        time.sleep(60)