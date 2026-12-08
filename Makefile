# Convenience targets (Windows users: just run `python run_all.py`).
PY ?= python

.PHONY: all pipeline notebooks test app web serve-web

all:
	$(PY) run_all.py

pipeline:
	$(PY) run_all.py --skip-notebooks

notebooks:
	$(PY) run_all.py --only-notebooks

test:
	$(PY) -m pytest -q

app:
	streamlit run app/streamlit_app.py

web:
	$(PY) scripts/export_web_data.py

serve-web:
	$(PY) -m http.server 8000 --directory web
