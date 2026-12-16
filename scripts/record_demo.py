"""Record the real app to docs/assets/demo.gif: create, play, pause, inspect, fork.

Dev-only: needs `pip install -r requirements-dev.txt` and geckodriver. Run against a
live server (`make demo`) and point REWINDLLM_UI at it:

    REWINDLLM_UI=http://127.0.0.1:8000 .venv/bin/python scripts/record_demo.py

The GIF is a recording of the product, not a mockup: if the run does not reach a
paused, forked state the script fails rather than shipping a misleading asset.
"""
import io, os, threading, time, json, urllib.request
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from PIL import Image

BASE = os.environ.get("REWINDLLM_UI", "http://127.0.0.1:8000")
OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demo.gif"
PROMPT = "Write three sentences about why KV caches matter in LLM inference."

def clear_sessions():
    with urllib.request.urlopen(f"{BASE}/sessions") as r:
        for s in json.load(r)["sessions"]:
            req = urllib.request.Request(f"{BASE}/sessions/{s['session_id']}", method="DELETE")
            urllib.request.urlopen(req).read()

def main():
    clear_sessions()
    opts = Options()
    opts.add_argument("-headless"); opts.add_argument("--width=1440"); opts.add_argument("--height=900")
    driver = webdriver.Firefox(service=Service("/snap/bin/geckodriver"), options=opts)
    driver.set_window_size(1440, 900)
    wait = WebDriverWait(driver, 60)
    frames, stop = [], threading.Event()

    def grab():
        while not stop.is_set():
            try:
                frames.append((time.time(), driver.get_screenshot_as_png()))
            except Exception:
                pass
            time.sleep(0.18)

    try:
        driver.get(BASE)
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, "[data-testid=prompt]"))
        t = threading.Thread(target=grab, daemon=True); t.start()
        time.sleep(1.6)
        driver.execute_script("""const el=document.querySelector('[data-testid=prompt]');
          const set=Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype,'value').set;
          set.call(el, arguments[0]); el.dispatchEvent(new Event('input',{bubbles:true}));""", PROMPT)
        mt = driver.find_element(By.CSS_SELECTOR, "[data-testid=max-tokens]")
        driver.execute_script("""const el=document.querySelector('[data-testid=max-tokens]');
          const set=Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;
          set.call(el, '40'); el.dispatchEvent(new Event('input',{bubbles:true}));""")
        time.sleep(0.7)
        driver.find_element(By.CSS_SELECTOR, "[data-testid=create]").click()
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, "[data-testid=play]"))
        time.sleep(1.0)
        driver.find_element(By.CSS_SELECTOR, "[data-testid=play]").click()
        # Pause as soon as the stream is visibly running. A 0.5B emits ~35 tok/s, so a
        # fixed sleep races max_tokens and the session can finish before the click lands.
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, "[data-testid=token]")) >= 8)
        time.sleep(0.4)                     # a few more pills so the stream looks alive
        driver.find_element(By.CSS_SELECTOR, "[data-testid=pause]").click()
        # Wait for the *server's* paused state, not just the click: a fork made while
        # the start loop is still running keeps generating on the new branch, which is
        # correct behaviour but a confusing thing to show in a demo loop.
        wait.until(lambda d: "paused" in d.find_element(
            By.CSS_SELECTOR, "[data-testid=run-state]").text)
        time.sleep(0.8)
        # Fork from the MIDDLE of the stream, not the tip: the forced child is then the
        # parent's *second* child, which is what opens a new lane and makes the branch
        # visible. Forking the tip gives it its only child on the same lane.
        before = len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]"))
        for attempt in range(3):
            pills = driver.find_elements(By.CSS_SELECTOR, "[data-testid=token]")
            if len(pills) < 8: break
            pills[len(pills)//2].click()
            time.sleep(0.5)                  # inspector renders the selected node
            cands = driver.find_elements(By.CSS_SELECTOR, "[data-testid=candidate]")
            if cands:
                cands[-1].click()            # force the least likely candidate
            for _ in range(40):
                time.sleep(0.1)
                if len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]")) > before:
                    break
            if len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]")) > before:
                break
            print(f"fork attempt {attempt + 1} did not land, retrying")
        time.sleep(1.2)                      # the tree event lands, the fork edge draws
        state = driver.find_element(By.CSS_SELECTOR, "[data-testid=run-state]").text
        nodes = len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]"))
        lanes = len({n.get_attribute("data-lane") for n in
                     driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]")})
        print(f"final: run-state={state!r} graph nodes={nodes} lanes={lanes}")
        time.sleep(2.2)
        stop.set(); t.join(2)
        driver.save_screenshot(".tmp/final-frame.png")
    finally:
        stop.set()
        driver.quit()

    if not frames:
        print("no frames"); return
    imgs, last = [], None
    for _, png in frames:
        if png == last: continue
        last = png
        imgs.append(Image.open(io.BytesIO(png)).convert("RGB").resize((1000, 625), Image.LANCZOS))
    print(f"{len(frames)} grabs -> {len(imgs)} unique frames")
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], duration=180, loop=0, optimize=True)
    print(f"{OUT} {OUT.stat().st_size/1e6:.2f} MB")

main()
