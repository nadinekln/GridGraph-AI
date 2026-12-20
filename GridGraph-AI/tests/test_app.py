"""Dashboard integration test using Streamlit's AppTest (works with or without pipeline outputs)."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
PAGES = ["app/Home.py", "app/pages/1_Grid_Explorer.py", "app/pages/2_Knowledge_Graph_Explorer.py", "app/pages/3_AI_Prediction.py", "app/pages/4_Explainability.py", "app/pages/5_Model_Evaluation.py"]

@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, at.exception
