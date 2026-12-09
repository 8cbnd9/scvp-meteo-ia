"""
Genera automaticamente la previsione sperimentale (con IA Gemini) per San Casciano in Val di Pesa
combinando i dati numerici di Open-Meteo Ensemble (GFS, ECMWF IFS, ECMWF AIFS)
con la lettura visiva delle immagini PNG dei grafici Wetterzentrale e Meteociel.
"""

import base64
import datetime as dt
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request

LAT = 43.63
LON = 11.18
WZ_GEOID = 71915
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "previsione.json")

OPEN_METEO_URL = (
    "https://ensemble-api.open-meteo.com/v1/ensemble"
    f"?latitude={LAT}&longitude={LON}"
    "&hourly=temperature_850hPa,temperature_500hPa,temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m,wind_direction_10m"
    "&models=ecmwf_ifs025,ecmwf_aifs025,gfs025"
    "&timezone=Europe%2FRome"
    "&forecast_days=15"
)

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

MODEL_SUFFIXES = {
    "ECMWF": "ifs025_ensemble",
    "AIFS": "aifs025_ensemble",
    "GFS": "ncep_gefs025",
}


def fetch_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SanCascianoMeteo-EnsembleBot/1.0 (+https://www.sancascianovpmeteo.altervista.org)"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def get_target_run() -> tuple[int, str, str]:
    """Determina il run principale più recente (00Z o 12Z) ormai disponibile per tutti i modelli."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    if now_utc.hour >= 19:
        run_hour = 12
        run_date = now_utc.date()
    elif now_utc.hour >= 7:
        run_hour = 0
        run_date = now_utc.date()
    else:
        run_hour = 12
        run_date = (now_utc - dt.timedelta(days=1)).date()

    return run_hour, run_date.strftime("%Y-%m-%d"), run_date.strftime("%d/%m/%Y")


WEEKDAYS_IT = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
MONTHS_IT = [
    "", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
]


def format_day_label_it(day_iso: str) -> str:
    d = dt.date.fromisoformat(day_iso)
    return f"{WEEKDAYS_IT[d.weekday()]} {d.day} {MONTHS_IT[d.month]} {d.year}"


def deg_to_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    idx = round((deg % 360) / 45) % 8
    return dirs[idx]


def summarize_open_meteo(data: dict) -> dict:
    """Estrae statistiche giornaliere pulite per i 3 modelli su 15 giorni (vento solo primi 7 giorni)."""
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        raise RuntimeError("Risposta Open-Meteo priva di serie temporali.")

    day_indices: dict[str, list[int]] = {}
    for idx, ts in enumerate(times):
        day = ts[:10]
        day_indices.setdefault(day, []).append(idx)

    summary_by_day = {}
    for day_pos, (day, idxs) in enumerate(sorted(day_indices.items())):
        day_entry = {}
        for model_label, suffix in MODEL_SUFFIXES.items():
            t850_keys = [
                k for k in hourly if k.startswith("temperature_850hPa") and k.endswith(suffix)
            ]
            t500_keys = [
                k for k in hourly if k.startswith("temperature_500hPa") and k.endswith(suffix)
            ]
            t2m_keys = [
                k for k in hourly if k.startswith("temperature_2m") and k.endswith(suffix)
            ]
            pr_keys = [
                k for k in hourly if k.startswith("precipitation") and k.endswith(suffix)
            ]
            wspd_keys = [
                k for k in hourly if k.startswith("wind_speed_10m") and k.endswith(suffix)
            ]
            wgst_keys = [
                k for k in hourly if k.startswith("wind_gusts_10m") and k.endswith(suffix)
            ]
            wdir_keys = [
                k for k in hourly if k.startswith("wind_direction_10m") and k.endswith(suffix)
            ]

            model_stats = {}

            if t850_keys:
                member_means = []
                for k in t850_keys:
                    vals = [hourly[k][i] for i in idxs if hourly[k][i] is not None]
                    if vals:
                        member_means.append(statistics.mean(vals))
                if member_means:
                    model_stats["t850_mean"] = round(statistics.mean(member_means), 1)
                    model_stats["t850_min"] = round(min(member_means), 1)
                    model_stats["t850_max"] = round(max(member_means), 1)
                    model_stats["t850_spread"] = round(max(member_means) - min(member_means), 1)

            if t500_keys:
                member_mins = []
                for k in t500_keys:
                    vals = [hourly[k][i] for i in idxs if hourly[k][i] is not None]
                    if vals:
                        member_mins.append(min(vals))
                if member_mins:
                    model_stats["t500_mean_min"] = round(statistics.mean(member_mins), 1)

            if t2m_keys:
                hourly_means = []
                for i in idxs:
                    vals = [hourly[k][i] for k in t2m_keys if hourly[k][i] is not None]
                    if vals:
                        hourly_means.append(statistics.mean(vals))
                if hourly_means:
                    model_stats["t2m_min"] = round(min(hourly_means), 1)
                    model_stats["t2m_max"] = round(max(hourly_means), 1)

            if pr_keys:
                member_totals = []
                for k in pr_keys:
                    vals = [hourly[k][i] for i in idxs if hourly[k][i] is not None]
                    if vals:
                        member_totals.append(sum(vals))
                if member_totals:
                    n_mem = len(member_totals)
                    model_stats["precip_mean_mm"] = round(statistics.mean(member_totals), 1)
                    model_stats["precip_max_mm"] = round(max(member_totals), 1)
                    model_stats["prob_rain_1mm_pct"] = round(
                        100 * sum(1 for x in member_totals if x >= 1.0) / n_mem
                    )
                    model_stats["prob_rain_5mm_pct"] = round(
                        100 * sum(1 for x in member_totals if x >= 5.0) / n_mem
                    )

            # Vento al suolo solo nei primi 7 giorni (oltre è troppo incerto)
            if day_pos < 7:
                if wspd_keys:
                    hourly_wspd = []
                    for i in idxs:
                        vals = [hourly[k][i] for k in wspd_keys if hourly[k][i] is not None]
                        if vals:
                            hourly_wspd.append(statistics.mean(vals))
                    if hourly_wspd:
                        model_stats["wind_max_kmh"] = round(max(hourly_wspd))

                if wgst_keys:
                    hourly_wgst = []
                    for i in idxs:
                        vals = [hourly[k][i] for k in wgst_keys if hourly[k][i] is not None]
                        if vals:
                            hourly_wgst.append(statistics.mean(vals))
                    if hourly_wgst:
                        model_stats["wind_gust_max_kmh"] = round(max(hourly_wgst))

                if wdir_keys:
                    sin_sum = 0.0
                    cos_sum = 0.0
                    count_dir = 0
                    for i in idxs:
                        for k in wdir_keys:
                            v = hourly[k][i]
                            if v is not None:
                                rad = math.radians(v)
                                sin_sum += math.sin(rad)
                                cos_sum += math.cos(rad)
                                count_dir += 1
                    if count_dir > 0 and (sin_sum != 0.0 or cos_sum != 0.0):
                        avg_deg = (math.degrees(math.atan2(sin_sum, cos_sum)) + 360.0) % 360.0
                        model_stats["wind_dir_prev"] = deg_to_compass(avg_deg)

            day_entry[model_label] = model_stats
        summary_by_day[format_day_label_it(day)] = day_entry

    return summary_by_day


def fetch_chart_images(run_hour: int, run_iso: str) -> list[tuple[str, bytes]]:
    """Scarica in best-effort 3 grafici PNG (uno per modello: ECMWF e AIFS da Wetterzentrale, GFS da Meteociel)."""
    urls = [
        (
            "Wetterzentrale ECMWF (850 hPa, precipitazioni, climatologia 1991-2020)",
            f"https://www.wetterzentrale.de/en/ens_image.php?geoid={WZ_GEOID}&var=201&run={run_hour}&date={run_iso}&model=ecm&member=ENS",
        ),
        (
            "Wetterzentrale AIFS (850 hPa, precipitazioni, climatologia 1991-2020)",
            f"https://www.wetterzentrale.de/en/ens_image.php?geoid={WZ_GEOID}&var=201&run={run_hour}&date={run_iso}&model=aifs&member=ENS",
        ),
        (
            "Meteociel GFS (850 hPa, 500 hPa, precipitazioni)",
            f"https://modeles16.meteociel.fr/modeles/gensp/graphe_ens3.php?x=&ext=1&y=&run={run_hour}&lat={LAT}&lon={LON}&runpara=0",
        ),
    ]

    attached = []
    for name, url in urls:
        try:
            raw = fetch_bytes(url, timeout=20)
            if raw.startswith(b"\x89PNG"):
                attached.append((name, raw))
        except Exception as exc:
            print(f"[AVVISO] Immagine {name} non scaricata: {exc}")
    return attached


def _send_gemini_request(api_key: str, parts: list[dict]) -> dict:
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
        },
    }
    payload_bytes = json.dumps(payload).encode("utf-8")
    last_error = None

    for model_name in GEMINI_MODELS:
        endpoint = f"{GEMINI_BASE_URL}/{model_name}:generateContent?key={api_key}"
        for attempt in range(1, 4):
            req = urllib.request.Request(
                endpoint,
                data=payload_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=150) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", errors="replace")
                last_error = f"Errore Gemini ({model_name}) HTTP {err.code}: {detail}"
                if err.code in (429, 500, 503) and attempt < 3:
                    wait_s = 10 * attempt
                    print(f"[AVVISO] {model_name} occupato (HTTP {err.code}), nuovo tentativo tra {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                if err.code in (404, 429, 500, 503):
                    print(f"[AVVISO] Passo al modello successivo dopo errore su {model_name} (HTTP {err.code}).")
                    break
                raise RuntimeError(last_error) from err
            except (TimeoutError, urllib.error.URLError, OSError) as err:
                last_error = f"Errore rete/timeout ({model_name}): {err}"
                if attempt < 3:
                    wait_s = 10 * attempt
                    print(f"[AVVISO] {model_name} timeout/rete ({err}), nuovo tentativo tra {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                print(f"[AVVISO] Passo al modello successivo dopo timeout su {model_name}.")
                break

    raise RuntimeError(last_error or "Nessun modello Gemini disponibile.")


def call_gemini(api_key: str, run_ref: str, numeric_summary: dict, images: list[tuple[str, bytes]]) -> dict:
    prompt_text = f"""Sei un meteorologo esperto e divulgatore per un sito meteo locale di San Casciano in Val di Pesa (Toscana, colline del Chianti fiorentino, ~310 m s.l.m.).
Analizza i dati numerici Ensemble a 15 giorni (GFS, ECMWF IFS, ECMWF AIFS) e le immagini degli spaghetti allegate ({run_ref}).

Istruzioni rigorose:
- Scrivi in italiano chiaro, scorrevole, sobrio e prudente (niente allarmismi) e usa un linguaggio naturale (non citare mai nomi tecnici delle chiavi JSON come "t2m_min").
- Usa i dati numerici come riferimento preciso per temperature (850 hPa, 500 hPa, suolo 2m) e precipitazioni/probabilità.
- Scrivi date e giorni della settimana in modo fluido e naturale (MAI tra parentesi): usa spesso solo la data (es. "tra il 9 e l'11 dicembre", "dal 12 al 15 dicembre") e inserisci il giorno della settimana solo quando è utile al discorso (es. "venerdì 11 dicembre"), prendendolo sempre dalle chiavi dei dati senza mai ricalcolarlo a mente.
- Usa i dati sul vento al suolo (velocità, raffiche in km/h e direzione prevalente) ESCLUSIVAMENTE per il breve termine (giorni 1-3) e per il medio termine (giorni 4-7); NON menzionare dettagli sul vento nel lungo termine (giorni 8-15) perché oltre i 7 giorni risultano poco significativi.
- Integra riferimenti visivi concreti a ciò che l'utente può osservare nei grafici della pagina (es. apertura o chiusura della forbice a 850 hPa, curva delle precipitazioni, linea della media rispetto alla climatologia 1991-2020 su Wetterzentrale, o isoterme a 500 hPa su Meteociel).
- Evidenzia eventuali differenze significative tra GFS, ECMWF e AIFS.
- Restituisci ESCLUSIVAMENTE un oggetto JSON valido con queste chiavi:
  - "summary": sintesi generale in massimo 2-3 frasi.
  - "short_term": previsione per i giorni 1-3 (temperature, tempo atteso, eventuali piogge).
  - "medium_term": evoluzione per i giorni 4-7.
  - "long_term": tendenza probabilistica per i giorni 8-15.
  - "reliability_level": esattamente uno tra "Alta", "Media", "Bassa".
  - "reliability_text": spiegazione sintetica sull'apertura della forbice tra gli scenari e accordo tra i 3 modelli.
  - "chart_notes": 2-3 riferimenti pratici su cosa guardare nei grafici sopra per verificare visivamente questa tendenza.

Dati numerici giornalieri (Open-Meteo Ensemble):
{json.dumps(numeric_summary, ensure_ascii=False)}
"""

    parts_with_images = [{"text": prompt_text}]
    for img_name, img_bytes in images:
        parts_with_images.append({"text": f"Grafico allegato: {img_name}"})
        parts_with_images.append(
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                }
            }
        )

    try:
        return _send_gemini_request(api_key, parts_with_images)
    except RuntimeError as exc:
        if images:
            print(f"[AVVISO] Chiamata con immagini fallita ({exc}); riprovo in modalità solo dati numerici...")
            return _send_gemini_request(api_key, [{"text": prompt_text}])
        raise


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Variabile d'ambiente GEMINI_API_KEY mancante.")

    run_hour, run_iso, run_it = get_target_run()
    run_ref = f"Run {run_hour:02d}Z del {run_it}"

    print(f"Scaricamento dati Open-Meteo Ensemble per {run_ref}...")
    om_raw = json.loads(fetch_bytes(OPEN_METEO_URL, timeout=30).decode("utf-8"))
    numeric_summary = summarize_open_meteo(om_raw)

    print("Scaricamento immagini grafici (Wetterzentrale + Meteociel)...")
    images = fetch_chart_images(run_hour, run_iso)
    print(f"Immagini allegate: {len(images)} -> {[n for n, _ in images]}")

    print("Generazione analisi con Gemini...")
    ai_result = call_gemini(api_key, run_ref, numeric_summary, images)

    now_utc = dt.datetime.now(dt.timezone.utc)
    rome_tz = dt.timezone(dt.timedelta(hours=1))
    now_rome = now_utc.astimezone(rome_tz)

    output_data = {
        "location": "San Casciano in Val di Pesa",
        "run_ref": run_ref,
        "updated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "updated_at_display": now_rome.strftime("%d/%m/%Y %H:%M"),
        "images_analyzed": [name for name, _ in images],
        "forecast": ai_result,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"File salvato correttamente in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
