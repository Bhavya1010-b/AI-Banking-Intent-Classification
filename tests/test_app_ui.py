"""Playwright UI tests for app.py: rendering and the redact -> classify interaction.

Requires: pip install -r requirements-dev.txt && playwright install chromium
"""

import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

APP_PORT = 7862
BASE_URL = f"http://127.0.0.1:{APP_PORT}/"
REPO_ROOT = Path(__file__).parent.parent

QUERY_PLACEHOLDER = "e.g. My card 4111 1111 1111 1111 was declined, can you help?"
REDACTED_PLACEHOLDER = "Redacted text will appear here after you classify a query."


def _wait_until_up(url: str, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if urllib.request.urlopen(url, timeout=2).status == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"app.py did not start within {timeout_s}s")


@pytest.fixture(scope="module")
def app_server():
    proc = subprocess.Popen(
        ["python", "app.py"],
        cwd=REPO_ROOT,
        env={**os.environ, "GRADIO_SERVER_PORT": str(APP_PORT)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_until_up(BASE_URL)
        yield BASE_URL
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, app_server):
    pg = browser.new_page(viewport={"width": 1000, "height": 1000})
    pg.goto(app_server, wait_until="networkidle", timeout=30000)
    yield pg
    pg.close()


def test_header_and_trust_chips_render(page):
    assert page.locator(".header-banner h1").inner_text() == "Customer Query Intent Classifier"
    assert page.locator(".trust-chip").count() == 3


def test_classify_redacts_pii_and_shows_prediction(page):
    page.get_by_placeholder(QUERY_PLACEHOLDER).fill(
        "My card 4111 1111 1111 1111 was declined, CVV is 123. Email me at jane@example.com"
    )
    page.get_by_role("button", name=re.compile("Classify query")).click()
    page.wait_for_selector(".confidence-set", timeout=15000)

    redacted = page.get_by_placeholder(REDACTED_PLACEHOLDER).input_value()
    assert "4111 1111 1111 1111" not in redacted
    assert "jane@example.com" not in redacted
    assert "[CREDIT CARD REDACTED]" in redacted
    assert "[CVV REDACTED]" in redacted

    assert "declined_card_payment" in page.locator(".contain").inner_text()


def test_empty_query_does_not_error(page):
    page.get_by_role("button", name=re.compile("Classify query")).click()
    page.wait_for_timeout(1000)
    assert page.locator(".header-banner").is_visible()


def test_dark_mode_security_note_has_readable_contrast(app_server, browser):
    pg = browser.new_page(viewport={"width": 1000, "height": 1000})
    pg.goto(app_server + "?__theme=dark", wait_until="networkidle", timeout=30000)

    note_text = pg.locator(".security-note span").first
    color = pg.evaluate("el => getComputedStyle(el).color", note_text.element_handle())
    background = pg.evaluate(
        "el => getComputedStyle(el).backgroundColor", pg.locator(".security-note").element_handle()
    )

    # Light-mode near-white text (used by Gradio's default dark-mode body color) on a
    # light-green background is the exact bug this test guards against.
    assert color != "rgb(241, 245, 249)"
    assert background == "rgb(5, 46, 31)"
    pg.close()
