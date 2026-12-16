"""Gate 4 — a real browser drives the real app: pause mid-stream, force a
low-probability token, and confirm a second branch renders.

Run against a live server (`make demo` in another shell):

    REWINDLLM_UI=http://127.0.0.1:8000 .venv/bin/python scripts/e2e_gate4.py

Dev-only (selenium + geckodriver). Screenshots land in docs/assets/ and are the
ones the README uses. Exits non-zero if the fork does not render.
"""
import os
import sys
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

BASE = os.environ.get("REWINDLLM_UI", "http://127.0.0.1:8000")
SHOTS = Path(__file__).resolve().parent.parent / "docs" / "assets"
PROMPT = "Write three sentences about why KV caches matter in LLM inference."


def shot(driver, name):
    SHOTS.mkdir(parents=True, exist_ok=True)
    path = SHOTS / name
    driver.save_screenshot(str(path))
    print(f"screenshot {path} ({path.stat().st_size} B)")


def clear_sessions():
    """A closed tab leaves its session alive, and the server allows one at a time."""
    import json, urllib.request
    with urllib.request.urlopen(f"{BASE}/sessions") as r:
        sessions = json.load(r)["sessions"]
    for s in sessions:
        req = urllib.request.Request(f"{BASE}/sessions/{s['session_id']}", method="DELETE")
        with urllib.request.urlopen(req) as r:
            print(f"deleted stale session {s['session_id']} -> {r.status}")


def main() -> int:
    clear_sessions()
    opts = Options()
    opts.add_argument("-headless")
    opts.add_argument("--width=1440")
    opts.add_argument("--height=900")
    driver = webdriver.Firefox(service=Service(os.environ.get("GECKODRIVER", "geckodriver")), options=opts)
    wait = WebDriverWait(driver, 30)
    try:
        driver.get(BASE)
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, "[data-testid=prompt]"))
        box = driver.find_element(By.CSS_SELECTOR, "[data-testid=prompt]")
        driver.execute_script(
            """const el = document.querySelector('[data-testid=prompt]');
               const set = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
               set.call(el, arguments[0]);
               el.dispatchEvent(new Event('input', { bubbles: true }));""", PROMPT)
        shot(driver, "01-new-session.png")

        mt = driver.find_element(By.CSS_SELECTOR, "[data-testid=max-tokens]")
        driver.execute_script(
            """const el = document.querySelector('[data-testid=max-tokens]');
               const set = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
               set.call(el, '120');
               el.dispatchEvent(new Event('input', { bubbles: true }));""")
        driver.find_element(By.CSS_SELECTOR, "[data-testid=create]").click()
        try:
            wait.until(lambda d: d.find_element(By.CSS_SELECTOR, "[data-testid=play]"))
        except Exception:
            print("BODY:", driver.find_element(By.TAG_NAME, "body").text[:600])
            raise
        wait.until(lambda d: not d.find_element(By.CSS_SELECTOR, "[data-testid=play]").get_attribute("disabled"))

        fast = WebDriverWait(driver, 30, poll_frequency=0.02)
        t0 = time.time()
        driver.find_element(By.CSS_SELECTOR, "[data-testid=play]").click()
        try:
            fast.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, "[data-testid=token]")) >= 2)
        except Exception:
            print("after play: run-state=", driver.find_element(By.CSS_SELECTOR, "[data-testid=run-state]").text)
            print("after play: body=", driver.find_element(By.TAG_NAME, "body").text[:300].replace("\n", " | "))
            raise
        t1 = time.time()
        print(f"2 pills at +{t1 - t0:.2f}s, count={len(driver.find_elements(By.CSS_SELECTOR, '[data-testid=token]'))}")
        driver.find_element(By.CSS_SELECTOR, "[data-testid=pause]").click()
        t2 = time.time()
        print(f"pause clicked at +{t2 - t0:.2f}s")
        time.sleep(2.0)
        print("run-state now:", driver.find_element(By.CSS_SELECTOR, "[data-testid=run-state]").text)
        try:
            wait.until(lambda d: "paused" in d.find_element(By.CSS_SELECTOR, "[data-testid=run-state]").text)
        except Exception:
            print("BODY:", driver.find_element(By.TAG_NAME, "body").text[-400:])
            raise
        n_tokens = len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=token]"))
        print(f"paused with {n_tokens} token pills")
        shot(driver, "02-paused-stream.png")

        pills = driver.find_elements(By.CSS_SELECTOR, "[data-testid=token]")
        pills[max(0, len(pills) // 2)].click()
        cands = wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, "[data-testid=candidate]"))
        print(f"inspector shows {len(cands)} candidates")
        shot(driver, "03-logit-inspector.png")

        # Force the lowest-probability candidate: the branch the model almost refused.
        target = cands[-1]
        label = target.text.replace("\n", " ")[:80]
        before = len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]"))
        target.click()
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]")) > before)
        time.sleep(1.0)
        after = len(driver.find_elements(By.CSS_SELECTOR, "[data-testid=gnode]"))
        print(f"graph nodes {before} -> {after} after forcing: {label}")
        shot(driver, "04-forked-branch.png")

        branches = len({n.get_attribute("data-branch") for n in driver.find_elements(
            By.CSS_SELECTOR, "[data-testid=token]")})
        print(f"distinct branch attributes among token pills: {branches}")
        print("GATE4 PASS" if after > before else "GATE4 FAIL")
        return 0 if after > before else 1
    finally:
        driver.quit()


if __name__ == "__main__":
    sys.exit(main())
