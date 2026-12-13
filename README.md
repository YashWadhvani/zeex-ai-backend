# Zeex AI – AI-Powered Sales Coach (Backend)

Python FastAPI backend for **Zeex AI – AI-Powered Sales Coach**. It processes recorded field-sales conversations (`.wav` and `.m4a`) between sales representatives and retailers/pharmacists using Python's **`SpeechRecognition`** library (with bundled `imageio-ffmpeg` for M4A → PCM WAV decoding) for speech-to-text transcription, passes the transcript to **Google Gemini (`google-genai` SDK)** for speaker role attribution, 14-dimension conversation intelligence, and checklist evidence classification, scores visits using **deterministic local Python logic**, generates evidence-grounded coaching recommendations, and serves supervisor performance intelligence over REST APIs for Flutter integration.

---

## Architecture

```text
app/
  main.py                      # FastAPI app factory, CORS, lifespan, global error handlers, /api/health
  api/
    dependencies.py            # FastAPI dependency factories (DI & test overrides)
    visits.py                  # POST /api/visits/analyze & GET /api/visits/{visit_id}*
    supervisor.py              # GET /api/supervisor/dashboard
  services/
    audio_service.py           # WAV/M4A extension, MIME, size & binary header validation
    gemini_client.py           # Shared google-genai SDK wrapper with 404 discovery & 503 retries
    transcription_service.py   # SpeechRecognition chunked STT + imageio-ffmpeg M4A->WAV conversion
    ai_analysis_service.py     # Gemini speaker attribution, 14-dimension intelligence & checklist classification
    checklist_service.py       # Deterministic local Python checklist scoring engine
    coaching_service.py        # Grounded AI coaching recommendation engine
    performance_service.py     # SQLite persistence & supervisor dashboard aggregation
  models/
    database.py                # SQLAlchemy 2.0 engine, sessionmaker, get_db, init_db
    entities.py                # VisitRecord & CoachingImplementationRecord ORM tables
    schemas.py                 # Pydantic v2 schemas for API envelopes & Gemini structured outputs
  core/
    config.py                  # python-dotenv + pydantic-settings configuration
    exceptions.py              # Domain exceptions mapped to clean HTTP error JSON
    prompts.py                 # Grounded prompts preventing fabricated speech/timestamps/evidence
  data/
    checklist.json             # Configurable 10-activity field-sales checklist & scoring weights
tests/
  conftest.py                  # Isolated SQLite test DB, FastAPI TestClient, synthetic WAV/M4A helpers
  test_health.py
  test_audio_validation.py
  test_checklist_service.py
  test_visits_api.py
  test_gemini_integration.py
  test_coaching_grounding.py
  test_mock_call_02_regression.py
```

---

## Prerequisites & Setup

1. **Python 3.10+** recommended.
2. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your Gemini and/or Groq API keys and STT provider:
   ```env
   LLM_PROVIDER=auto
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   GROQ_API_KEY=your_actual_groq_api_key
   GROQ_LLM_MODEL=llama-3.3-70b-versatile
   STT_PROVIDER=groq
   GROQ_STT_MODEL=whisper-large-v3
   STT_LANGUAGE=en-IN
   STT_CHUNK_SECONDS=30
   ```
   > **Notes:** `.env` is excluded via `.gitignore`. Never commit API keys. Set `STT_PROVIDER=groq` (default) to use Groq's `whisper-large-v3` (requires `GROQ_API_KEY`, max 25 MB upload), or `STT_PROVIDER=speech_recognition` to switch to Python `SpeechRecognition`. With `LLM_PROVIDER=auto`, Gemini runs first and automatically fails over to Groq on `503`/`504` capacity errors; set `LLM_PROVIDER=groq` to use Groq directly.

---

## Running the Server (Local & LAN Access for Flutter)

Start Uvicorn bound to `0.0.0.0:8000` so physical mobile devices/emulators running Flutter on the same Wi-Fi/LAN can connect:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs` (or `http://127.0.0.1:8000/docs`)
- **Health Check:** `http://localhost:8000/api/health`
- **ReDoc:** `http://localhost:8000/redoc`
- **Android Emulator URL:** `http://10.0.2.2:8000`
- **Physical Flutter Device on LAN:** `http://<YOUR_PC_LAN_IP>:8000`

> **Note for Windows browsers:** `0.0.0.0` is only the server bind address. Do **not** open `http://0.0.0.0:8000/` in Chrome/Edge (it causes `ERR_ADDRESS_INVALID`); open `http://localhost:8000/docs` or `http://127.0.0.1:8000/docs` instead.

*(If connecting from another device on Windows, ensure Windows Defender Firewall allows inbound TCP traffic on port `8000`.)*

---

## Deploying to Render

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Render Environment Variables:**
  - `STT_PROVIDER=groq` (or `speech_recognition`)
  - `GROQ_STT_MODEL=whisper-large-v3`
  - `LLM_PROVIDER=auto` (or `groq` to bypass Gemini 503s directly)
  - `GEMINI_API_KEY` and/or `GROQ_API_KEY`
  - *(Optional)* `GROQ_LLM_MODEL=llama-3.3-70b-versatile`, `STT_LANGUAGE=en-IN`, `STT_CHUNK_SECONDS=30`

---

## Deterministic Sales Checklist Policy

Configured in `app/data/checklist.json` across 10 activities:
1. Business performance (`business_performance`)
2. Current demand (`current_demand`)
3. Stock availability (`stock_availability`)
4. Competitor activity (`competitor_activity`)
5. Pricing concerns (`pricing_concerns`)
6. Product requirements (`product_requirements`)
7. Promotional schemes (`promotional_schemes`)
8. Product movement (`product_movement`)
9. Objections (`objections`)
10. Order/replenishment opportunities (`order_replenishment_opportunities`)

**Scoring Rules (computed deterministically in Python):**
- `COVERED_AND_ANSWERED`: `1.0` point
- `DISCUSSED_BUT_INCOMPLETE`: `0.5` points
- `MISSED`: `0.0` points
- `NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE`: excluded from denominator

$$\text{Visit Score} = \frac{\text{Earned Points}}{\text{Applicable Checklist Points}} \times 100$$

---

## API Reference (Flutter Integration)

All endpoints return a consistent JSON envelope:
- **Success:** `{ "success": true, "message": "...", "data": { ... } }`
- **Error:** `{ "success": false, "error": { "code": "...", "message": "...", "details": ... } }`

### 1. `GET /api/health`
Check service status, database connectivity, and Gemini configuration.

**Example Response (`200 OK`):**
```json
{
  "success": true,
  "message": "Service is running.",
  "data": {
    "status": "healthy",
    "app_name": "Zeex AI - AI-Powered Sales Coach API",
    "version": "1.0.0",
    "stt_provider": "groq",
    "stt_engine": "groq-whisper",
    "stt_model": "whisper-large-v3",
    "stt_language": "en-IN",
    "llm_provider": "auto",
    "gemini_configured": true,
    "gemini_model": "gemini-2.5-flash",
    "groq_configured": true,
    "groq_llm_model": "llama-3.3-70b-versatile",
    "database_status": "connected",
    "timestamp_utc": "2026-12-12T08:45:00Z"
  }
}
```

---

### 2. `POST /api/visits/analyze`
Upload a `.wav` or `.m4a` recording (`multipart/form-data`) for transcription, intelligence extraction, deterministic checklist scoring, coaching generation, and SQLite persistence. Uploaded audio is processed transiently and **not stored permanently**.

**Form Fields (`multipart/form-data`):**
- `audio` *(file, required)*: `.wav` or `.m4a` file (max 50 MB by default).
- `representative_name` *(string, optional)*: default `"Field Representative"`.
- `retailer_name` *(string, optional)*: e.g. `"Sunrise Pharmacy"`.
- `retailer_type` *(string, optional)*: default `"Pharmacy / Retailer"`.
- `visit_date` *(string, optional)*: `YYYY-MM-DD`, defaults to today.

**Example `curl` Request:**
```bash
curl -X POST "http://localhost:8000/api/visits/analyze" \
  -F "audio=@sample_visit.wav;type=audio/wav" \
  -F "representative_name=Karan Mehta" \
  -F "retailer_name=Sunrise Pharmacy" \
  -F "retailer_type=Retail Pharmacy" \
  -F "visit_date=2026-12-12"
```

**Example Response (`201 Created`):**
```json
{
  "success": true,
  "message": "Visit audio analyzed successfully.",
  "data": {
    "visit": {
      "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
      "representative_name": "Karan Mehta",
      "retailer_name": "Sunrise Pharmacy",
      "retailer_type": "Retail Pharmacy",
      "visit_date": "2026-12-12",
      "audio_filename": "sample_visit.wav",
      "audio_format": "wav",
      "audio_size_bytes": 16044,
      "detected_language": "English",
      "is_simulated": false,
      "created_at": "2026-12-12T08:46:12.123456Z"
    },
    "transcript": {
      "primary_language": "English",
      "secondary_languages": ["Hindi"],
      "speaker_identification_feasible": true,
      "timestamps_preserved": true,
      "segments": [
        {
          "speaker": "representative",
          "speaker_confidence_note": "Greeting and asking about store sales",
          "start_timestamp": "00:02",
          "end_timestamp": "00:08",
          "text": "Good morning! How has overall counter business been this week?"
        },
        {
          "speaker": "retailer",
          "speaker_confidence_note": "Describing shelf demand and stockout",
          "start_timestamp": "00:09",
          "end_timestamp": "00:18",
          "text": "Demand for syrup packs is up, but we are out of stock on the 100ml bottle."
        }
      ],
      "full_transcript": "[00:02] Representative: Good morning! How has overall counter business been this week?\n[00:09] Retailer: Demand for syrup packs is up, but we are out of stock on the 100ml bottle.",
      "transcription_notes": null,
      "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
      "audio_filename": "sample_visit.wav",
      "audio_format": "wav"
    },
    "conversation_intelligence": {
      "questions_asked": [
        {
          "question": "How has overall counter business been this week?",
          "timestamp": "00:02",
          "retailer_response": "Demand for syrup packs is up, out of stock on 100ml bottle.",
          "information_type": "explicitly_stated"
        }
      ],
      "retailer_responses": [
        {
          "summary": "Syrup pack demand is up; 100ml bottle is out of stock.",
          "information_type": "explicitly_stated",
          "evidence": "[00:09] we are out of stock on the 100ml bottle.",
          "confidence_note": null
        }
      ],
      "business_performance": [],
      "current_demand": [],
      "stock_availability": [],
      "competitor_activity": [],
      "pricing_concerns": [],
      "product_requirements": [],
      "promotional_schemes": [],
      "product_movement": [],
      "retailer_objections": [],
      "commitments": [],
      "order_replenishment_opportunities": [
        {
          "summary": "Immediate replenishment opportunity for 100ml syrup packs.",
          "information_type": "inferred",
          "evidence": "[00:09] Demand for syrup packs is up, but we are out of stock on the 100ml bottle.",
          "confidence_note": "Inferred from reported stockout during rising demand."
        }
      ],
      "follow_up_requirements": []
    },
    "checklist": {
      "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
      "checklist_version": "1.0.0",
      "summary": {
        "visit_score": 45.0,
        "earned_points": 4.5,
        "applicable_points": 10.0,
        "total_activities": 10,
        "covered_count": 4,
        "incomplete_count": 1,
        "missed_count": 5,
        "not_applicable_count": 0,
        "scoring_formula": "Visit Score = (Earned Points / Applicable Checklist Points) * 100"
      },
      "items": [],
      "gaps": []
    },
    "coaching": {
      "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
      "coaching_summary": "Good opening discovery on demand and stockout, but missed closing an order and presenting schemes.",
      "total_recommendations": 2,
      "high_priority_count": 1,
      "medium_priority_count": 1,
      "low_priority_count": 0,
      "recommendations": [
        {
          "recommendation_id": "rec-1-a1b2c3d4",
          "priority": "HIGH",
          "activity_id": "order_replenishment_opportunities",
          "identified_gap": "Failed to convert reported 100ml stockout into a replenishment order.",
          "evidence": "[00:09] we are out of stock on the 100ml bottle.",
          "recommended_action": "Propose a specific restock quantity immediately when a stockout is reported.",
          "reason": "Prevents lost shelf sales to competitors.",
          "suggested_question": "Since the 100ml bottle is out of stock, should I book 2 dozen units for tomorrow's dispatch?",
          "implementation_status": "PENDING",
          "is_simulated": false
        }
      ]
    }
  }
}
```

**Error Example (`400 Bad Request` for empty/corrupted audio):**
```json
{
  "success": false,
  "error": {
    "code": "CORRUPTED_AUDIO_FILE",
    "message": "Invalid or corrupted WAV file: missing RIFF/WAVE signature.",
    "details": null
  }
}
```

---

### 3. `GET /api/visits`
Returns all persisted visits ordered newest-first for the Flutter **Recent Visits** feed.

**Query Parameters:**
- `limit` *(int, default `20`, max `100`)*
- `offset` *(int, default `0`)*
- `representative_name` *(string, optional)* — case-insensitive substring filter

**Example Response (`200 OK`):**
```json
{
  "success": true,
  "message": "Visits retrieved.",
  "data": {
    "total_count": 1,
    "limit": 20,
    "offset": 0,
    "visits": [
      {
        "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
        "representative_name": "Karan Mehta",
        "retailer_name": "Sunrise Pharmacy",
        "retailer_type": "Retail Pharmacy",
        "visit_date": "2026-12-12",
        "audio_filename": "sample_visit.wav",
        "audio_format": "wav",
        "audio_duration_seconds": 83.09,
        "detected_language": "English",
        "visit_score": 55.56,
        "earned_points": 5.0,
        "applicable_points": 9.0,
        "covered_count": 5,
        "incomplete_count": 0,
        "missed_count": 4,
        "not_applicable_count": 1,
        "total_recommendations": 4,
        "high_priority_count": 2,
        "needs_human_review": true,
        "is_simulated": false,
        "created_at": "2026-12-12T08:46:12.123456Z"
      }
    ]
  }
}
```

### 4. `GET /api/visits/{visit_id}`
Returns the complete persisted `VisitAnalysisData` payload for `visit_id` (`404` if not found).

### 5. `GET /api/visits/{visit_id}/transcript`
Returns `TranscriptData` (`primary_language`, `secondary_languages`, `segments`, `full_transcript`, `transcription_notes`).

### 6. `GET /api/visits/{visit_id}/checklist`
Returns `ChecklistEvaluationData` (`summary`, all 10 `items`, and `gaps`).

### 7. `GET /api/visits/{visit_id}/coaching`
Returns `CoachingData` (`coaching_summary`, priority counts, and `recommendations` with `implementation_status`).

### 8. `GET /api/supervisor/dashboard`
Query parameter: `include_simulated` (`bool`, default `true`).

Aggregates representative visit scores, repeated missed checklist activities, coaching recommendations, and implementation statuses. Simulated POC records are explicitly labeled with `"is_simulated": true` and explained in `simulation_notice`.

**Example Response (`200 OK`):**
```json
{
  "success": true,
  "message": "Supervisor dashboard retrieved.",
  "data": {
    "generated_at_utc": "2026-12-12T08:50:00Z",
    "total_visits": 4,
    "live_visit_count": 1,
    "simulated_visit_count": 3,
    "overall_average_score": 66.25,
    "simulation_notice": "Includes clearly labeled simulated POC records (is_simulated=true) for supervisor dashboard demonstration alongside any live analyzed visits.",
    "top_repeated_missed_activities": [
      {
        "activity_id": "competitor_activity",
        "activity_name": "Competitor activity",
        "missed_count": 3,
        "incomplete_count": 1,
        "total_gap_occurrences": 4,
        "affected_representatives": [
          "Aarav Sharma (Simulated POC)",
          "Karan Mehta",
          "Priya Nair (Simulated POC)"
        ]
      }
    ],
    "implementation_overview": {
      "pending": 3,
      "in_progress": 1,
      "implemented": 1,
      "dismissed": 0
    },
    "representatives": [
      {
        "representative_name": "Karan Mehta",
        "total_visits": 1,
        "live_visits": 1,
        "simulated_visits": 0,
        "average_visit_score": 45.0,
        "latest_visit_score": 45.0,
        "visit_scores": [
          {
            "visit_id": "9f6b4b3a-7b3d-4c88-8b2f-2d7c49a7f101",
            "visit_date": "2026-12-12",
            "retailer_name": "Sunrise Pharmacy",
            "visit_score": 45.0,
            "missed_activities": [
              "Competitor activity",
              "Pricing concerns",
              "Promotional schemes",
              "Product movement",
              "Objections"
            ],
            "is_simulated": false
          }
        ],
        "repeated_missed_activities": [],
        "coaching_recommendations": [],
        "implementation_summary": {
          "pending": 2,
          "in_progress": 0,
          "implemented": 0,
          "dismissed": 0
        },
        "contains_simulated_data": false
      }
    ]
  }
}
```

---

## Running Tests

Run the full unit and API test suite:
```bash
pytest -v
```

To also run the optional live Gemini API smoke test (requires a valid `GEMINI_API_KEY` in your environment):
```powershell
$env:RUN_LIVE_GEMINI_TESTS="true"
pytest -v
```
