PYTHON = python

.PHONY: install data train eval dashboard test lint all clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m src.pipeline data

train:
	$(PYTHON) -m src.pipeline train

eval:
	$(PYTHON) -m src.pipeline eval

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests dashboard
	$(PYTHON) -m black --check src tests dashboard

all: test data train eval

clean:
	$(PYTHON) -m pytest --cache-clear