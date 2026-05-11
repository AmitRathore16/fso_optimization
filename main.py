"""
FSO Attenuation Prediction — CLI interface.

Usage examples:
    python main.py --city Mumbai
    python main.py --city Delhi --day 1
    python main.py --coords 28.6 77.2
    python main.py --export
"""
import argparse
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

from api.weather_client import WeatherClient
from models.attenuation import kruse_model, kim_model
from utils.storage import DataManager

load_dotenv()


def _print_slot(label: str, data: dict, city: str, db: DataManager):
    v = data["visibility_km"]
    att_k = kruse_model(v)
    att_m = kim_model(v)
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")
    print(f"  City       : {data.get('city', city)}")
    print(f"  Condition  : {data['condition']} ({data.get('description', '')})")
    print(f"  Visibility : {v:.2f} km")
    print(f"  Kruse Att  : {att_k:.4f} dB/km")
    print(f"  Kim Att    : {att_m:.4f} dB/km")
    print(f"  Temperature: {data['temp']}°C")
    print(f"  Humidity   : {data['humidity']}%")
    db.log_prediction(data.get("city", city), data["condition"], v, att_k, att_m,
                      data["temp"], data["humidity"])


def main():
    parser = argparse.ArgumentParser(description="FSO Attenuation Prediction CLI")
    parser.add_argument("--city", type=str)
    parser.add_argument("--coords", type=float, nargs=2, metavar=("LAT", "LON"))
    parser.add_argument("--day", type=int, default=0,
                        help="0 = today (current), 1 = tomorrow, …")
    parser.add_argument("--export", action="store_true",
                        help="Export history to CSV and exit")
    args = parser.parse_args()

    client = WeatherClient()
    db = DataManager()

    if args.export:
        path = db.export_to_csv()
        print(f"Exported to {path}" if path else "Nothing to export.")
        return

    if args.city:
        current, forecast = client.get_weather_by_city(args.city)
        city_label = args.city
    elif args.coords:
        current, forecast = client.get_weather_by_coords(*args.coords)
        city_label = f"{args.coords[0]:.2f}, {args.coords[1]:.2f}"
    else:
        parser.print_help()
        return

    if args.day == 0:
        _print_slot("Current conditions", current, city_label, db)
    else:
        target_date = (datetime.now().date() + pd.Timedelta(days=args.day))
        slots = [s for s in forecast
                 if datetime.fromtimestamp(s["timestamp"]).date() == target_date]
        if not slots:
            print(f"No forecast data for {target_date}.")
            return
        print(f"\nForecast for {target_date} — {city_label}")
        print(f"{'Time':<8}  {'Vis (km)':<10}  {'Att (dB/km)':<14}  Condition")
        print("─" * 50)
        for s in slots:
            t = datetime.fromtimestamp(s["timestamp"]).strftime("%H:%M")
            v = s["visibility_km"]
            a = kruse_model(v)
            print(f"{t:<8}  {v:<10.2f}  {a:<14.4f}  {s['condition']}")
            db.log_prediction(city_label, s["condition"], v, a, kim_model(v),
                              s["temp"], s["humidity"])

    # Quick 24-hour preview
    print("\n24-hour preview:")
    for item in forecast[:8]:
        t = datetime.fromtimestamp(item["timestamp"]).strftime("%H:%M")
        a = kruse_model(item["visibility_km"])
        print(f"  [{t}]  vis={item['visibility_km']:.2f} km  att={a:.4f} dB/km")


if __name__ == "__main__":
    main()