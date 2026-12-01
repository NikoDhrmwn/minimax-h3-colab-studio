import asyncio
import time
import httpx
import uvicorn
import threading
from backend.main import app
from backend.engine_manager import engine

def start_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

async def run_test():
    # Start uvicorn in a daemon thread
    t = threading.Thread(target=start_server, daemon=True)
    t.start()
    time.sleep(3.0)

    async with httpx.AsyncClient(timeout=120.0) as client:
        print("[1] Querying /api/system/status...")
        res = await client.get("http://127.0.0.1:8000/api/system/status")
        print("Status code:", res.status_code)
        data = res.json()
        print("Engine State:", data.get("engine", {}).get("state"))
        print("GPU VRAM:", data.get("hardware", {}).get("gpu", {}).get("vram_used_mb"), "MB")

        print("\n[2] Querying /api/system/network-info...")
        net_res = await client.get("http://127.0.0.1:8000/api/system/network-info")
        net_data = net_res.json()
        print("LAN URL for Phone:", net_data.get("lan_url"))
        print("QR Code generated:", bool(net_data.get("qr_base64")))

        print("\n[3] Submitting generation test job...")
        gen_payload = {
            "prompt": "A magical glowing crystal ball on an ancient wooden table, fantasy style, 8k",
            "negative_prompt": "",
            "mode": "t2i",
            "width": 512,
            "height": 512,
            "seed": 12345,
            "use_turbo_sigmas": True,
            "sample_params": {
                "scheduler": "discrete",
                "sample_method": "euler",
                "sample_steps": 8,
                "guidance": {
                    "txt_cfg": 1.0,
                    "distilled_guidance": 3.5
                }
            },
            "loras": [],
            "vae_tiling_params": {
                "enabled": False,
                "tile_size_w": 256,
                "tile_size_h": 256,
                "target_overlap": 0.5
            },
            "hires": {
                "enabled": False,
                "scale": 2.0,
                "denoising_strength": 0.5
            },
            "preview": "none",
            "preview_interval": 1
        }
        gen_res = await client.post("http://127.0.0.1:8000/api/generate", json=gen_payload)
        print("Generate HTTP code:", gen_res.status_code)
        job_data = gen_res.json()
        job_id = job_data.get("id")
        print("Job ID:", job_id)

        print("\n[4] Polling job status...")
        start_time = time.time()
        completed = False
        while time.time() - start_time < 90:
            poll_res = await client.get(f"http://127.0.0.1:8000/api/jobs/{job_id}")
            if poll_res.status_code == 200:
                poll_data = poll_res.json()
                status = poll_data.get("status")
                progress = poll_data.get("progress", {})
                print(f"Status: {status} | Stage: {progress.get('stage')} | Step: {progress.get('completed')}/{progress.get('total')}")
                if status == "completed":
                    print("\n[SUCCESS] Job completed!")
                    print("Generated Image URLs:", poll_data.get("image_urls"))
                    completed = True
                    break
                elif status in ["failed", "cancelled"]:
                    print("[FAILED] Job failed or cancelled:", poll_data.get("error"))
                    break
            await asyncio.sleep(2.0)

        assert completed, "Job did not complete within timeout!"

        print("\n[5] Querying /api/history...")
        hist_res = await client.get("http://127.0.0.1:8000/api/history?limit=5")
        hist_data = hist_res.json()
        print("History entries recorded:", len(hist_data.get("history", [])))
        if hist_data.get("history"):
            entry = hist_data["history"][0]
            print("Latest History Prompt:", entry.get("prompt"))
            print("Latest History Image Filenames:", entry.get("image_filenames"))

    print("\nALL VERIFICATION CHECKS PASSED PERFECTLY!")

if __name__ == "__main__":
    asyncio.run(run_test())
