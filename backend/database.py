import sqlite3
import json
import re
import time
from typing import List, Dict, Any, Optional
from PIL import Image
from .config import DB_PATH, OUTPUTS_DIR

DEFAULT_PRESETS = [
    {
        "name": "Photorealistic Portrait (Natural Light)",
        "category": "Photography",
        "config": {
            "prompt": "A sharp, natural light close-up portrait photograph of a woman with freckles, subtle warm sunlight catching her eyes, shallow depth of field, 85mm f/1.4 lens, 8k resolution, authentic skin texture",
            "negative_prompt": "blurry, smooth plastic skin, cartoon, oversaturated, deformed",
            "width": 896,
            "height": 1184,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
    {
        "name": "Transparent Sticker / RGBA Asset",
        "category": "Illustration",
        "config": {
            "prompt": "A cute holographic cyberpunk cat with neon goggles, die-cut glossy sticker style, clean vibrant colors, isolated on transparent background",
            "negative_prompt": "background scenery, shadow, noise, dark background",
            "width": 1024,
            "height": 1024,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
    {
        "name": "Typography & Infographic Poster",
        "category": "Graphic Design",
        "config": {
            "prompt": "A vertically oriented educational poster designed like hand-drawn notes with bold navy borders, vibrant headers, clean white background, clear diagram labels reading 'SOLAR POWER HARVESTING' in crisp legible typography",
            "negative_prompt": "gibberish text, blurry text, illegible font, noisy artifacts",
            "width": 896,
            "height": 1184,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
    {
        "name": "Multi-Reference Character + Outfit Fusion",
        "category": "Image Edit",
        "config": {
            "prompt": "Keep the facial identity, expression, and hairstyle of the person in Picture 1, but dress them in the detailed futuristic jacket from Picture 2, placed in a moody rainy cyberpunk street",
            "negative_prompt": "distorted face, changed facial features, low quality",
            "width": 1024,
            "height": 1024,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
    {
        "name": "Sketch to Photorealistic Render",
        "category": "Image Edit",
        "config": {
            "prompt": "Create a photorealistic cinematic photograph of the subject from the input sketch in Picture 1, with realistic materials, physical lighting, reflection highlights, and fine realistic textures",
            "negative_prompt": "sketch lines, drawing, incomplete, low resolution",
            "width": 1024,
            "height": 1024,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
    {
        "name": "Object Edit & Scene Relighting",
        "category": "Image Edit",
        "config": {
            "prompt": "Modify the object in Picture 1 to have an iridescent chrome finish, bathed in warm golden hour sunset light with long shadows across the floor",
            "negative_prompt": "ugly, washed out, low contrast, artifacting",
            "width": 1024,
            "height": 1024,
            "cfg_scale": 1.0,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "discrete",
        }
    },
]


def get_db():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _sanitize_params_dict(params: Any) -> Dict[str, Any]:
    """Strips multi-megabyte base64 image payloads from params before storing or returning."""
    if not isinstance(params, dict):
        return {}
    clean = dict(params)
    if clean.get("ref_images"):
        clean["ref_images_count"] = len(clean["ref_images"]) if isinstance(clean["ref_images"], list) else 1
        clean.pop("ref_images", None)
    if clean.get("init_image"):
        clean["has_init_image"] = True
        clean.pop("init_image", None)
    if clean.get("mask_image"):
        clean["has_mask_image"] = True
        clean.pop("mask_image", None)
    return clean


def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS generations (
        id TEXT PRIMARY KEY,
        created_at INTEGER,
        mode TEXT,
        prompt TEXT,
        negative_prompt TEXT,
        width INTEGER,
        height INTEGER,
        steps INTEGER,
        cfg_scale REAL,
        seed INTEGER,
        sampler TEXT,
        scheduler TEXT,
        loras_json TEXT,
        params_json TEXT,
        image_filenames_json TEXT,
        elapsed_seconds REAL,
        favorite INTEGER DEFAULT 0
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS presets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE,
        category TEXT,
        config_json TEXT
    )
    """)

    # Indices for sub-millisecond archive queries
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_generations_fav ON generations(favorite, created_at DESC)")
    conn.commit()

    # Auto-clean any legacy rows where params_json bloated with raw base64 ref_images / init_image
    cursor.execute("SELECT id, params_json FROM generations WHERE LENGTH(params_json) > 10000")
    bloated_rows = cursor.fetchall()
    if bloated_rows:
        for r in bloated_rows:
            try:
                raw_p = json.loads(r["params_json"])
                clean_p = _sanitize_params_dict(raw_p)
                cursor.execute(
                    "UPDATE generations SET params_json = ? WHERE id = ?",
                    (json.dumps(clean_p), r["id"]),
                )
            except Exception:
                pass
        conn.commit()
        try:
            conn.isolation_level = None
            cursor.execute("VACUUM")
        except Exception:
            pass

    # Backfill actual seeds for any existing archive rows where seed was stored as -1
    cursor.execute("SELECT id, image_filenames_json FROM generations WHERE seed IS NULL OR seed < 0")
    neg_seed_rows = cursor.fetchall()
    if neg_seed_rows:
        for r in neg_seed_rows:
            try:
                fns = json.loads(r["image_filenames_json"] or "[]")
                if fns:
                    img_path = OUTPUTS_DIR / fns[0]
                    if img_path.is_file():
                        with Image.open(img_path) as im:
                            params_str = (im.info or {}).get("parameters", "")
                            m = re.search(r"Seed:\s*(\d+)", params_str)
                            if m:
                                real_seed = int(m.group(1))
                                cursor.execute(
                                    "UPDATE generations SET seed = ? WHERE id = ?",
                                    (real_seed, r["id"]),
                                )
            except Exception:
                pass
        conn.commit()

    # Seed default presets if none exist
    cursor.execute("SELECT COUNT(*) FROM presets")
    if cursor.fetchone()[0] == 0:
        for p in DEFAULT_PRESETS:
            cursor.execute(
                "INSERT OR IGNORE INTO presets (name, category, config_json) VALUES (?, ?, ?)",
                (p["name"], p["category"], json.dumps(p["config"]))
            )
        conn.commit()
    conn.close()


def add_generation(record: Dict[str, Any]):
    conn = get_db()
    cursor = conn.cursor()
    clean_params = _sanitize_params_dict(record.get("params", {}))
    cursor.execute("""
    INSERT OR REPLACE INTO generations (
        id, created_at, mode, prompt, negative_prompt, width, height, steps,
        cfg_scale, seed, sampler, scheduler, loras_json, params_json,
        image_filenames_json, elapsed_seconds, favorite
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["id"],
        record.get("created_at", int(time.time())),
        record.get("mode", "t2i"),
        record.get("prompt", ""),
        record.get("negative_prompt", ""),
        record.get("width", 1024),
        record.get("height", 1024),
        record.get("steps", 8),
        record.get("cfg_scale", 1.0),
        record.get("seed", -1),
        record.get("sampler", "euler"),
        record.get("scheduler", "discrete"),
        json.dumps(record.get("loras", [])),
        json.dumps(clean_params),
        json.dumps(record.get("image_filenames", [])),
        record.get("elapsed_seconds", 0.0),
        record.get("favorite", 0),
    ))
    conn.commit()
    conn.close()


def get_generations(limit: int = 50, offset: int = 0, favorites_only: bool = False, mode: Optional[str] = None):
    conn = get_db()
    cursor = conn.cursor()
    query = """
        SELECT id, created_at, mode, prompt, negative_prompt, width, height, steps,
               cfg_scale, seed, sampler, scheduler, loras_json, image_filenames_json,
               elapsed_seconds, favorite
        FROM generations
        WHERE 1=1
    """
    params = []
    if favorites_only:
        query += " AND favorite = 1"
    if mode:
        query += " AND mode = ?"
        params.append(mode)
    query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    cursor.execute(query, params)
    rows = cursor.fetchall()
    results = []
    for row in rows:
        d = dict(row)
        d["loras"] = json.loads(d.pop("loras_json", None) or "[]")
        d["image_filenames"] = json.loads(d.pop("image_filenames_json", None) or "[]")
        results.append(d)
    conn.close()
    return results


def toggle_favorite(gen_id: str) -> bool:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT favorite FROM generations WHERE id = ?", (gen_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return False
    new_fav = 0 if row["favorite"] else 1
    cursor.execute("UPDATE generations SET favorite = ? WHERE id = ?", (new_fav, gen_id))
    conn.commit()
    conn.close()
    return bool(new_fav)


def delete_generation(gen_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM generations WHERE id = ?", (gen_id,))
    conn.commit()
    conn.close()


def get_presets():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM presets ORDER BY category, name")
    rows = cursor.fetchall()
    results = []
    for r in rows:
        d = dict(r)
        d["config"] = json.loads(d["config_json"]) if d.get("config_json") else {}
        results.append(d)
    conn.close()
    return results


def save_preset(name: str, category: str, config: Dict[str, Any]):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO presets (name, category, config_json) VALUES (?, ?, ?)",
        (name, category, json.dumps(config))
    )
    conn.commit()
    conn.close()


def delete_preset(preset_id: int):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
    conn.commit()
    conn.close()
