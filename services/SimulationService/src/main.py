import sys

from src.config.settings import load_settings, logger
from src.mqtt.mqtt_worker import SimulationMqttWorker


def main() -> None:
    settings = load_settings()
    cmd = sys.argv[1].lower().strip() if len(sys.argv) > 1 else "mqtt"
    if cmd == "mqtt":
        worker = SimulationMqttWorker(settings=settings)
        worker.run_forever()
    else:
        logger.info("Usage: python -m src.main mqtt")


if __name__ == "__main__":
    main()
